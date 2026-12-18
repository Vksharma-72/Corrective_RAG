"""Per-document retrieval evaluation for the Corrective RAG graph."""

from __future__ import annotations

import json
import logging
import re
from typing import Any

from .config import Settings
from .llm import credentials_maybe_available, generate_text, parse_json_response
from .schemas import DocEvaluation, EvalResult, RetrievalResult, RetrievedDoc, Verdict

logger = logging.getLogger(__name__)

# CLIP cosine similarities are anisotropic and differ by modality pair. These
# defaults are the local fallback (e.g. no LLM judge or image-only docs).
_TEXT_THRESHOLDS = (0.72, 0.64)         # (correct, ambiguous) text -> text
_TEXT_FUSED_THRESHOLDS = (0.55, 0.47)   # (correct, ambiguous) text+image query -> text doc
_CROSS_MODAL_THRESHOLDS = (0.27, 0.22)   # text <-> image
_IMAGE_TO_IMAGE_THRESHOLDS = (0.94, 0.90)  # image -> image
_IMAGE_FUSED_THRESHOLDS = (0.58, 0.50)  # text+image fused query -> image doc

_EVAL_SYSTEM_PROMPT = (
    "You are the retrieval evaluator in a Corrective RAG (CRAG) pipeline. "
    "For EACH candidate document, judge whether it provides useful, trustworthy information "
    "for answering the user's query.\n"
    "Use exactly one verdict per document:\n"
    '- "correct": directly relevant, contains the answer or strong supporting evidence.\n'
    '- "ambiguous": partially related or may help, but is incomplete/uncertain.\n'
    '- "incorrect": irrelevant, off-topic, or misleading.\n'
    "Judge only from the supplied query and document text. Do not use outside knowledge to fill gaps.\n"
    "Return ONLY valid JSON in this shape: "
    '{"evaluations":[{"doc_id":"...","verdict":"correct|ambiguous|incorrect","reason":"short reason"}]}'
)


def _thresholds_for_doc(
    document: RetrievedDoc,
    *,
    has_text_query: bool,
    has_image_query: bool,
) -> tuple[float, float, str]:
    if document.kind == "image":
        if has_image_query and not has_text_query:
            return (*_IMAGE_TO_IMAGE_THRESHOLDS, "image->image CLIP cosine")
        if has_image_query and has_text_query:
            return (*_IMAGE_FUSED_THRESHOLDS, "fused text+image query -> image CLIP cosine")
        return (*_CROSS_MODAL_THRESHOLDS, "text<->image CLIP cosine")
    # Text or PDF document.
    if has_image_query and has_text_query:
        return (*_TEXT_FUSED_THRESHOLDS, "fused text+image query -> text CLIP cosine")
    if has_image_query and not has_text_query:
        return (*_CROSS_MODAL_THRESHOLDS, "image query <-> text CLIP cosine")
    return (*_TEXT_THRESHOLDS, "text->text CLIP cosine")


def local_verdict(
    document: RetrievedDoc,
    *,
    score: float,
    has_text_query: bool,
    has_image_query: bool,
) -> tuple[Verdict, str]:
    correct_t, ambiguous_t, mode = _thresholds_for_doc(
        document,
        has_text_query=has_text_query,
        has_image_query=has_image_query,
    )
    if score >= correct_t:
        return "correct", f"{mode} {score:.3f} >= {correct_t:.2f}"
    if score >= ambiguous_t:
        return "ambiguous", f"{mode} {score:.3f} in [{ambiguous_t:.2f}, {correct_t:.2f})"
    return "incorrect", f"{mode} {score:.3f} < {ambiguous_t:.2f}"


def _summarize(
    evaluations: list[DocEvaluation],
    retrieval: RetrievalResult,
    judge: str,
    note: str = "",
) -> EvalResult:
    correct = sum(1 for item in evaluations if item.verdict == "correct")
    ambiguous = sum(1 for item in evaluations if item.verdict == "ambiguous")
    incorrect = sum(1 for item in evaluations if item.verdict == "incorrect")
    sufficient = correct > 0
    decision = (
        "sufficient local evidence -> refine directly"
        if sufficient
        else "insufficient local evidence -> rewrite query and search the web"
    )
    summary = f"{correct} correct, {ambiguous} ambiguous, {incorrect} incorrect; {decision}."
    if note:
        summary = f"{summary} {note}"
    return EvalResult(
        query_text=retrieval.query_text,
        has_image=retrieval.has_image,
        documents=evaluations,
        judge=judge,
        sufficient=sufficient,
        summary=summary,
    )


def _llm_candidate_documents(retrieval: RetrievalResult) -> list[RetrievedDoc]:
    candidates: list[RetrievedDoc] = []
    for document in retrieval.documents:
        if not document.text.strip():
            continue
        if document.kind == "image" and not document.metadata.get("caption"):
            # Uncaptioned images have no text to send to the LLM judge.
            continue
        candidates.append(document)
    return candidates


def _build_eval_prompt(retrieval: RetrievalResult, candidates: list[RetrievedDoc], max_chars: int) -> str:
    docs_payload = []
    for document in candidates:
        docs_payload.append(
            {
                "doc_id": document.id,
                "source": document.source,
                "kind": document.kind,
                "clip_similarity": round(float(document.score), 4),
                "text": document.text[:max_chars],
            }
        )
    payload = {
        "query": retrieval.query_text,
        "query_has_image": retrieval.has_image,
        "documents": docs_payload,
    }
    return json.dumps(payload, ensure_ascii=False, indent=2)


def _merge_llm_evaluations(
    response_text: str,
    evaluations: list[DocEvaluation],
    candidates: list[RetrievedDoc],
) -> int:
    parsed = parse_json_response(response_text)
    raw_items: Any = parsed.get("evaluations", []) if isinstance(parsed, dict) else parsed
    if not isinstance(raw_items, list):
        raise ValueError("Evaluator JSON did not contain an 'evaluations' list")

    allowed_ids = {doc.id for doc in candidates}
    by_id = {item.doc_id: item for item in evaluations}
    updated = 0
    for raw in raw_items:
        if not isinstance(raw, dict):
            continue
        doc_id = str(raw.get("doc_id") or "")
        verdict = str(raw.get("verdict") or "").strip().lower()
        if doc_id not in allowed_ids or verdict not in {"correct", "ambiguous", "incorrect"}:
            continue
        existing = by_id[doc_id]
        reason = re.sub(r"\s+", " ", str(raw.get("reason") or existing.reason)).strip()[:300]
        by_id[doc_id] = existing.model_copy(
            update={"verdict": verdict, "reason": f"llm judge: {reason}"}
        )
        updated += 1

    evaluations[:] = [by_id[item.doc_id] for item in evaluations]
    return updated


async def evaluate_documents(retrieval: RetrievalResult, settings: Settings) -> EvalResult:
    """Evaluate every retrieved document and decide whether local evidence is sufficient."""
    has_text_query = bool(retrieval.query_text.strip())
    has_image_query = bool(retrieval.has_image)

    evaluations: list[DocEvaluation] = []
    for document in retrieval.documents:
        verdict, reason = local_verdict(
            document,
            score=float(document.score),
            has_text_query=has_text_query,
            has_image_query=has_image_query,
        )
        evaluations.append(DocEvaluation(doc_id=document.id, verdict=verdict, reason=reason))

    if not retrieval.documents:
        note = retrieval.warning or "No local documents were retrieved."
        return _summarize(evaluations, retrieval, "local", note)

    if not has_text_query:
        # There is no text query for an LLM judge; CLIP compares the image
        # query directly against both text and image documents.
        note = "Image-only query evaluated with modality-aware CLIP similarity."
        return _summarize(evaluations, retrieval, "local", note)

    mode = settings.eval_mode
    if mode not in {"auto", "llm", "local"}:
        logger.warning("Unknown CRAG_EVAL_MODE=%r; falling back to 'auto'", mode)
        mode = "auto"

    judge = "local"
    note = ""
    should_try_llm = mode == "llm" or (
        mode == "auto" and credentials_maybe_available(settings.eval_model)
    )

    if should_try_llm:
        candidates = _llm_candidate_documents(retrieval)
        if candidates:
            try:
                response_text = await generate_text(
                    _build_eval_prompt(retrieval, candidates, settings.judge_max_chars),
                    system_instruction=_EVAL_SYSTEM_PROMPT,
                    settings=settings,
                    model_spec=settings.eval_model,
                    json_mode=True,
                    temperature=0.0,
                )
                updated = _merge_llm_evaluations(response_text, evaluations, candidates)
                if updated > 0:
                    judge = "llm+clip"
                    note = (
                        f"LLM judge evaluated {updated} text document(s); "
                        "CLIP fallback was used for uncaptioned images and any missing verdicts."
                    )
                else:
                    note = "LLM judge returned no usable verdicts; used local CLIP thresholds."
            except Exception as exc:  # noqa: BLE001
                logger.warning("LLM retrieval evaluator failed; using local CLIP thresholds: %s", exc)
                note = f"LLM judge unavailable ({type(exc).__name__}); used local CLIP thresholds."
        else:
            note = "Only uncaptioned image documents were retrieved; evaluated with CLIP similarity."

    return _summarize(evaluations, retrieval, judge, note)
