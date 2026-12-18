"""Workflow node implementations: retrieve, eval_each_doc, web_search, refine."""

from __future__ import annotations

import asyncio
import base64
import io
import logging
import mimetypes
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlparse

import numpy as np
from google.adk.agents.context import Context
from google.adk.events.event import Event
from google.genai import types
from PIL import Image

from .config import Settings, get_settings
from .embeddings import get_embedder
from .evaluator import evaluate_documents
from .schemas import (
    EvalResult,
    RetrievalResult,
    RetrievedDoc,
    RewrittenQuery,
    WebSearchResult,
)
from .vectorstore import get_vector_store
from .web_search import search_web

logger = logging.getLogger(__name__)

_STATE_RETRIEVAL = "temp:crag_retrieval"
_STATE_EVAL = "temp:crag_eval_result"
_STATE_QUERY_IMAGES = "temp:crag_query_images"


# ---------------------------------------------------------------------------
# Content helpers
# ---------------------------------------------------------------------------


def _coerce_bytes(value: Any) -> bytes | None:
    if value is None:
        return None
    if isinstance(value, bytes):
        return value
    if isinstance(value, bytearray):
        return bytes(value)
    if isinstance(value, str):
        try:
            return base64.b64decode(value)
        except Exception:  # noqa: BLE001
            return None
    return None


def _content_parts(content: Any) -> list[types.Part]:
    if isinstance(content, types.Content):
        return list(content.parts or [])
    if isinstance(content, str):
        return [types.Part(text=content)]
    if isinstance(content, dict):
        try:
            return list(types.Content.model_validate(content).parts or [])
        except Exception:  # noqa: BLE001
            return []
    return []


def _image_payloads_from_content(content: Any) -> list[dict[str, str]]:
    """Extract images from a content object as JSON-safe base64 payloads."""
    payloads: list[dict[str, str]] = []
    for part in _content_parts(content):
        inline = getattr(part, "inline_data", None)
        if inline is not None and (inline.mime_type or "").startswith("image/"):
            raw = _coerce_bytes(inline.data)
            if raw:
                payloads.append(
                    {
                        "mime_type": inline.mime_type,
                        "data": base64.b64encode(raw).decode("ascii"),
                    }
                )
            continue

        file_data = getattr(part, "file_data", None)
        uri = getattr(file_data, "file_uri", None) if file_data else None
        if uri:
            path: Path | None = None
            if uri.startswith("file://"):
                path = Path(unquote(urlparse(uri).path))
            elif Path(uri).expanduser().is_file():
                path = Path(uri).expanduser()
            if path is not None and path.is_file():
                try:
                    raw = path.read_bytes()
                except OSError as exc:
                    logger.warning("Could not read image file %s: %s", path, exc)
                    continue
                mime_type = (
                    getattr(file_data, "mime_type", None)
                    or mimetypes.guess_type(path.name)[0]
                    or "image/png"
                )
                if raw and mime_type.startswith("image/"):
                    payloads.append(
                        {
                            "mime_type": mime_type,
                            "data": base64.b64encode(raw).decode("ascii"),
                        }
                    )
    return payloads


def _payload_to_part(payload: Any) -> types.Part | None:
    if not isinstance(payload, dict):
        return None
    mime_type = str(payload.get("mime_type") or "")
    if not mime_type.startswith("image/"):
        return None
    raw = _coerce_bytes(payload.get("data"))
    if not raw:
        return None
    try:
        return types.Part.from_bytes(data=raw, mime_type=mime_type)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not rebuild image part (%s): %s", mime_type, exc)
        return None


def _parts_from_payloads(payloads: list[Any]) -> list[types.Part]:
    parts: list[types.Part] = []
    for payload in payloads:
        part = _payload_to_part(payload)
        if part is not None:
            parts.append(part)
    return parts


def _decode_images_from_payloads(payloads: list[dict[str, str]]) -> list[Image.Image]:
    images: list[Image.Image] = []
    for payload in payloads:
        raw = _coerce_bytes(payload.get("data"))
        if not raw:
            continue
        try:
            with Image.open(io.BytesIO(raw)) as image:
                images.append(image.convert("RGB"))
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not decode inline image (%s): %s", payload.get("mime_type"), exc)
    return images


def _extract_query(content: Any) -> tuple[str, list[Image.Image], list[dict[str, str]]]:
    texts: list[str] = []
    for part in _content_parts(content):
        if part.text and not getattr(part, "thought", False):
            texts.append(part.text)
    text = "\n".join(t.strip() for t in texts if t and t.strip()).strip()
    payloads = _image_payloads_from_content(content)
    images = _decode_images_from_payloads(payloads)
    return text, images, payloads


def _original_user_image_parts(ctx: Context) -> list[types.Part]:
    """Return image parts captured from the user message by ``retrieve``."""
    stored = ctx.state.get(_STATE_QUERY_IMAGES)
    return _parts_from_payloads(stored) if isinstance(stored, list) else []


# ---------------------------------------------------------------------------
# Node: retrieve
# ---------------------------------------------------------------------------


async def retrieve(ctx: Context, node_input: types.Content) -> RetrievalResult:
    """Embed the user's text/image query with CLIP and search the local FAISS index."""
    settings = get_settings()
    query_text, images, image_payloads = _extract_query(node_input)
    # Persist the original query images for refine and rewrite_query callbacks.
    ctx.state[_STATE_QUERY_IMAGES] = image_payloads

    if not query_text and not images:
        result = RetrievalResult(
            warning="The user message contained neither text nor a readable image."
        )
        ctx.state[_STATE_RETRIEVAL] = result.model_dump()
        return result

    docs: list[RetrievedDoc] = []
    warning: str | None = None
    try:
        embedder = get_embedder(settings)
        vectors: list[np.ndarray] = []
        weights: list[float] = []

        if query_text:
            text_vec = (await asyncio.to_thread(embedder.embed_texts, [query_text]))[0]
            vectors.append(text_vec)
            weights.append(settings.query_text_weight)
        if images:
            image_vecs = await asyncio.to_thread(embedder.embed_images, images)
            image_vec = np.mean(image_vecs, axis=0)
            norm = float(np.linalg.norm(image_vec))
            if norm > 0:
                image_vec = image_vec / norm
            # If the query is image-only, give the image full weight.
            weights.append(1.0 if not query_text else (1.0 - settings.query_text_weight))
            vectors.append(image_vec.astype(np.float32))

        total_weight = sum(weights) or 1.0
        query_vector = np.zeros_like(vectors[0], dtype=np.float32)
        for vector, weight in zip(vectors, weights, strict=True):
            query_vector += vector * (weight / total_weight)
        norm = float(np.linalg.norm(query_vector))
        if norm > 0:
            query_vector = query_vector / norm

        store = get_vector_store(settings)
        docs = await asyncio.to_thread(
            store.search,
            query_vector,
            settings.top_k,
            settings.min_retrieval_score,
        )
    except Exception as exc:  # noqa: BLE001
        logger.warning("Local retrieval failed; continuing to web-search branch: %s", exc)
        docs = []
        warning = f"Local retrieval unavailable: {type(exc).__name__}: {exc}"

    result = RetrievalResult(
        query_text=query_text,
        has_image=bool(images),
        documents=docs,
        warning=warning,
    )
    ctx.state[_STATE_RETRIEVAL] = result.model_dump()
    return result


# ---------------------------------------------------------------------------
# Node: eval_each_doc
# ---------------------------------------------------------------------------


async def eval_each_doc(ctx: Context, node_input: RetrievalResult):
    """Judge every retrieved document and route to ``refine`` or ``rewrite_query``."""
    settings = get_settings()
    evaluation = await evaluate_documents(node_input, settings)
    payload = evaluation.model_dump()
    ctx.state[_STATE_EVAL] = payload
    route = "sufficient" if evaluation.sufficient else "insufficient"
    return Event(output=payload, route=route)


# ---------------------------------------------------------------------------
# Node: web_search
# ---------------------------------------------------------------------------


async def web_search(ctx: Context, node_input: RewrittenQuery) -> WebSearchResult:
    """Search the web using the rewritten queries (best-effort, never raises)."""
    settings = get_settings()
    try:
        result = await asyncio.to_thread(search_web, node_input, settings)
    except Exception as exc:  # noqa: BLE001
        logger.warning("Web search node failed: %s", exc)
        result = WebSearchResult(
            queries=list(node_input.search_queries or []),
            results=[],
            provider=settings.web_search_provider,
            errors=[f"Web search failed: {type(exc).__name__}: {str(exc)[:240]}"],
        )
    return result


# ---------------------------------------------------------------------------
# Node: refine
# ---------------------------------------------------------------------------


def _load_document_image_parts(
    documents: list[RetrievedDoc], settings: Settings
) -> list[types.Part]:
    parts: list[types.Part] = []
    seen_paths: set[str] = set()
    for document in documents:
        if document.kind != "image" or not document.source_path:
            continue
        if len(parts) >= settings.max_images:
            break
        resolved = str(Path(document.source_path).expanduser())
        if resolved in seen_paths:
            continue
        path = Path(resolved)
        if not path.is_file():
            logger.warning("Retrieved image is missing on disk: %s", path)
            continue
        try:
            size = path.stat().st_size
        except OSError:
            continue
        if size > settings.max_image_bytes:
            logger.warning(
                "Skipping retrieved image larger than %s bytes: %s",
                settings.max_image_bytes,
                path,
            )
            continue
        mime_type = mimetypes.guess_type(path.name)[0] or "image/png"
        if not mime_type.startswith("image/"):
            continue
        try:
            data = path.read_bytes()
        except OSError as exc:
            logger.warning("Could not read retrieved image %s: %s", path, exc)
            continue
        seen_paths.add(resolved)
        parts.append(types.Part.from_bytes(data=data, mime_type=mime_type))
    return parts


def _sanitize_label(value: str, fallback: str) -> str:
    cleaned = " ".join(str(value or "").split())
    return cleaned[:160] if cleaned else fallback


def refine(ctx: Context, node_input: EvalResult | WebSearchResult):
    """Refine internal/web evidence into text + images for the ``generate`` node.

    Returns an ADK ``Event`` whose ``output`` is a multimodal ``types.Content``
    (text evidence plus the original query image and retrieved local images).
    """
    settings = get_settings()

    retrieval_data = ctx.state.get(_STATE_RETRIEVAL)
    retrieval = RetrievalResult.model_validate(retrieval_data) if retrieval_data else RetrievalResult()

    evaluation_data = ctx.state.get(_STATE_EVAL)
    evaluation = EvalResult.model_validate(evaluation_data) if evaluation_data else None

    via_web = isinstance(node_input, WebSearchResult)
    web_result = node_input if via_web else WebSearchResult()
    web_results = list(web_result.results)

    verdicts = {item.doc_id: item.verdict for item in (evaluation.documents if evaluation else [])}
    # CRAG refinement drops "incorrect" docs and keeps correct/ambiguous ones.
    selected_local = [
        document
        for document in retrieval.documents
        if verdicts.get(document.id, "correct") != "incorrect"
    ]

    header_lines = [
        "Refined evidence for a Corrective RAG answer.",
        f"Original user query: {retrieval.query_text or '(image-only query; see the attached original image)'}",
        f"Retrieval route: {'web_search fallback' if via_web else 'local retrieval sufficient'}",
        f"Evaluator summary: {evaluation.summary if evaluation else 'not available'}",
    ]
    if web_result.queries:
        header_lines.append(f"Web search queries: {json_join(web_result.queries)}")
    if web_result.errors:
        header_lines.append(f"Web search issues: {json_join(web_result.errors[:3])}")
    header_lines.append(
        "The original user image (if any) is attached first, followed by any images retrieved "
        "from the local FAISS index. Use them together with the text evidence below."
    )
    header_lines.append("Evidence:")

    footer = (
        "\nAnswer the user's original query using only this evidence and the attached images. "
        "Cite each source with its label like [S1]. If the evidence is missing, contradictory, "
        "or insufficient, state that clearly instead of guessing."
    )
    evidence_budget = max(800, settings.max_context_chars - len("\n".join(header_lines)) - len(footer) - 64)

    evidence_lines: list[str] = []
    used_chars = 0
    label_counter = 0
    emitted_labels = 0

    def add_block(body: str) -> bool:
        nonlocal used_chars, label_counter, emitted_labels
        remaining = evidence_budget - used_chars
        if remaining < 80:
            return False
        label_counter += 1
        label = f"S{label_counter}"
        trimmed = body.strip()
        if len(trimmed) + 8 > remaining:
            trimmed = trimmed[: max(0, remaining - 12)].rstrip() + " ..."
        block = f"[{label}] {trimmed}"
        evidence_lines.append(block)
        used_chars += len(block) + 2
        emitted_labels += 1
        return True

    if not selected_local and not web_results:
        evidence_lines.append(
            "(No usable local or web evidence was found. Local retrieval may be empty and web search may have failed.)"
        )
    else:
        for document in selected_local:
            verdict = verdicts.get(document.id, "unjudged")
            source_label = _sanitize_label(document.source, document.id)
            if document.kind == "image":
                caption = document.text.strip()
                if caption.lower().startswith("image:"):
                    caption = ""
                body = (
                    f"Local image (source={source_label}, type=image, "
                    f"similarity={document.score:.3f}, verdict={verdict})."
                )
                if caption:
                    body += f" Caption/sidecar: {caption[:400]}"
                body += " The image file is attached separately."
            else:
                body = (
                    f"Local {document.kind} document (source={source_label}, "
                    f"similarity={document.score:.3f}, verdict={verdict}):\n"
                    f"{document.text.strip()[:1200]}"
                )
            if not add_block(body):
                break

        for result in web_results:
            title = _sanitize_label(result.title, result.url or "web result")
            provider = _sanitize_label(result.provider, "web")
            body = (
                f"Web result ({provider}, title={title}):\n"
                f"URL: {result.url}\n"
                f"Snippet: {result.snippet.strip()[:1200]}"
            )
            if not add_block(body):
                break

    text = "\n".join(header_lines) + "\n" + "\n\n".join(evidence_lines) + footer

    parts: list[types.Part] = [types.Part(text=text)]
    parts.extend(_original_user_image_parts(ctx))
    parts.extend(_load_document_image_parts(selected_local, settings))

    logger.info(
        "Refined context: route=%s local_docs=%s web_results=%s labels=%s images=%s",
        "web" if via_web else "direct",
        len(selected_local),
        len(web_results),
        emitted_labels,
        len(parts) - 1,
    )
    return Event(output=types.Content(role="user", parts=parts))


def json_join(values: list[str]) -> str:
    return "; ".join(str(value) for value in values if value)


# ---------------------------------------------------------------------------
# Callback: let rewrite_query see an image-only / image+text user query
# ---------------------------------------------------------------------------


async def attach_original_image_for_rewrite(callback_context: Context, llm_request: Any) -> None:
    """Attach the user's original image (if any) to the rewrite_query model call."""
    image_parts = _original_user_image_parts(callback_context)
    if not image_parts:
        return

    contents = getattr(llm_request, "contents", None) or []
    for index in range(len(contents) - 1, -1, -1):
        content = contents[index]
        if getattr(content, "role", None) != "user":
            continue
        existing_parts = list(content.parts or [])
        # The callback runs before each model call; avoid attaching duplicates on retries.
        if any(part.inline_data is not None for part in existing_parts):
            return
        contents[index] = content.model_copy(update={"parts": existing_parts + image_parts})
        return
