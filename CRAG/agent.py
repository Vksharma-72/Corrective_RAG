"""Corrective RAG (CRAG) multimodal workflow built with Google ADK.

Graph (matching ``CRAG_nodes.png``):

    __start__ -> retrieve -> eval_each_doc
    eval_each_doc --(sufficient)--> refine -> generate -> __end__
    eval_each_doc --(insufficient)--> rewrite_query -> web_search -> refine -> generate -> __end__
"""

from __future__ import annotations

from typing import Any

from google.adk.agents import LlmAgent
from google.adk.apps import App
from google.adk.workflow import START, Workflow
from google.genai import types

from .config import get_settings
from .llm import build_model
from .nodes import (
    attach_original_image_for_rewrite,
    eval_each_doc,
    refine,
    retrieve,
    web_search,
)
from .schemas import RewrittenQuery

REWRITE_INSTRUCTION = """You are the query rewriter in a Corrective RAG pipeline.

The input JSON describes the user's original query and the local document evaluations.
All local documents were judged insufficient (no "correct" evidence), so the pipeline
needs to search the web for the missing information.

If an image from the user is attached to this request, inspect it and include the relevant
visual details (objects, text, scene, attributes) in your rewritten query.

Produce:
- original_query: the user's original question or a concise description of it;
- rewritten_query: one clear, standalone web search query;
- search_queries: 1-3 concise standalone queries that maximize the chance of finding the missing facts;
- rationale: one short sentence explaining the queries.

Preserve important names, numbers, dates, constraints, and visual details from the user's query.
Do not answer the user's question. Return only the structured response."""

GENERATE_INSTRUCTION = """You are the answer generator in a Corrective RAG (CRAG) pipeline.

The user message contains refined evidence gathered by the pipeline, followed by zero or more images:
1. the user's original image (if the question included one);
2. images retrieved from the local multimodal FAISS knowledge base.

Answer the user's original question accurately and concisely using ONLY the supplied text evidence
and attached images.
- Cite supporting sources with their labels exactly as given, for example [S1] or [S2].
- When an image is attached, rely on what you actually see in it as well as any caption/source text.
- If the evidence is insufficient, contradictory, or the web search failed, say so explicitly and
  give only the best-supported partial answer. Never invent facts, URLs, or citations.
- Match the user's language when possible."""


def build_crag_workflow(model: Any | None = None) -> Workflow:
    """Build the CRAG graph. ``model`` may be an ADK model string or a ``BaseLlm`` instance."""
    settings = get_settings()
    if model is None or isinstance(model, str):
        model_spec: Any = build_model(model or settings.model)
    else:
        model_spec = model

    rewrite_query_agent = LlmAgent(
        name="rewrite_query",
        model=model_spec,
        description="Rewrites an insufficient query into standalone web search queries.",
        instruction=REWRITE_INSTRUCTION,
        output_schema=RewrittenQuery,
        before_model_callback=attach_original_image_for_rewrite,
        generate_content_config=types.GenerateContentConfig(
            temperature=0.0,
            http_options=types.HttpOptions(timeout=settings.llm_timeout_ms),
        ),
    )

    generate_agent = LlmAgent(
        name="generate",
        model=model_spec,
        description="Generates the final grounded answer from refined evidence and images.",
        instruction=GENERATE_INSTRUCTION,
        generate_content_config=types.GenerateContentConfig(
            http_options=types.HttpOptions(timeout=settings.llm_timeout_ms),
        ),
    )

    return Workflow(
        name="CRAG",
        description=(
            "Multimodal Corrective RAG: CLIP + FAISS local retrieval, per-document relevance "
            "evaluation, conditional query rewrite and web search, evidence refinement, and grounded generation."
        ),
        edges=[
            (START, retrieve),
            (retrieve, eval_each_doc),
            (
                eval_each_doc,
                {
                    "sufficient": refine,
                    "insufficient": rewrite_query_agent,
                },
            ),
            (rewrite_query_agent, web_search),
            (web_search, refine),
            (refine, generate_agent),
        ],
    )


root_agent = build_crag_workflow()
app = App(name="CRAG", root_agent=root_agent)
