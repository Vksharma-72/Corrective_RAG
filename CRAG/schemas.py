"""Pydantic schemas exchanged between workflow nodes."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field

Verdict = Literal["correct", "ambiguous", "incorrect"]


class RetrievedDoc(BaseModel):
    """A single item stored in / returned from the local FAISS index."""

    id: str
    kind: Literal["text", "pdf", "image"] = "text"
    text: str = ""
    source: str = ""
    source_path: str | None = None
    score: float = 0.0
    metadata: dict[str, Any] = Field(default_factory=dict)


class RetrievalResult(BaseModel):
    """Output of the ``retrieve`` node."""

    query_text: str = ""
    has_image: bool = False
    documents: list[RetrievedDoc] = Field(default_factory=list)
    warning: str | None = None


class DocEvaluation(BaseModel):
    """Evaluator verdict for one retrieved document."""

    doc_id: str
    verdict: Verdict
    reason: str = ""


class EvalResult(BaseModel):
    """Output of the ``eval_each_doc`` node."""

    query_text: str = ""
    has_image: bool = False
    documents: list[DocEvaluation] = Field(default_factory=list)
    judge: str = "local"
    sufficient: bool = False
    summary: str = ""


class RewrittenQuery(BaseModel):
    """Structured output of the ``rewrite_query`` LLM node."""

    original_query: str = Field(default="", description="The original user query or a short description of it.")
    rewritten_query: str = Field(default="", description="One standalone web search query.")
    search_queries: list[str] = Field(
        default_factory=list,
        description="One to three concise standalone web search queries.",
    )
    rationale: str = Field(default="", description="Why these queries should fill the missing information.")


class WebResult(BaseModel):
    """A single web search hit."""

    title: str = ""
    url: str = ""
    snippet: str = ""
    provider: str = ""


class WebSearchResult(BaseModel):
    """Output of the ``web_search`` node."""

    queries: list[str] = Field(default_factory=list)
    results: list[WebResult] = Field(default_factory=list)
    provider: str = ""
    errors: list[str] = Field(default_factory=list)
