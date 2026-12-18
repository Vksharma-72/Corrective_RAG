"""No-key-friendly web search providers used by the ``web_search`` node.

Provider order in ``auto`` mode:
  1. Tavily (if ``TAVILY_API_KEY`` is set) - most reliable for CRAG.
  2. DuckDuckGo via the ``ddgs`` package.
  3. Wikipedia API (always available without a key; useful fallback for factoid queries).
"""

from __future__ import annotations

import logging
import re
from typing import Any
from urllib.parse import quote

import requests

from .config import Settings, get_settings
from .schemas import RewrittenQuery, WebResult, WebSearchResult

logger = logging.getLogger(__name__)

_USER_AGENT = "CorrectiveRAG-ADK/0.1 (local research agent)"
_HTML_TAG_RE = re.compile(r"<[^>]+>")


def _clean(text: Any, limit: int = 1500) -> str:
    value = _HTML_TAG_RE.sub(" ", str(text or ""))
    value = re.sub(r"\s+", " ", value).strip()
    return value[:limit]


def _dedupe_queries(rewritten: RewrittenQuery, max_queries: int) -> list[str]:
    raw = [q.strip() for q in (rewritten.search_queries or []) if q and q.strip()]
    if not raw:
        for candidate in (rewritten.rewritten_query, rewritten.original_query):
            candidate = (candidate or "").strip()
            if candidate:
                raw.append(candidate)
                break

    queries: list[str] = []
    seen: set[str] = set()
    for query in raw:
        key = re.sub(r"\s+", " ", query).strip().lower()
        if key and key not in seen:
            seen.add(key)
            queries.append(re.sub(r"\s+", " ", query).strip())
        if len(queries) >= max_queries:
            break
    return queries


def _tavily_search(query: str, max_results: int, settings: Settings) -> list[WebResult]:
    if not settings.tavily_api_key:
        raise RuntimeError("TAVILY_API_KEY is not set")
    response = requests.post(
        "https://api.tavily.com/search",
        json={
            "api_key": settings.tavily_api_key,
            "query": query,
            "max_results": max_results,
            "search_depth": "basic",
            "include_answer": False,
        },
        timeout=settings.request_timeout,
        headers={"User-Agent": _USER_AGENT},
    )
    if response.status_code >= 400:
        raise RuntimeError(f"Tavily HTTP {response.status_code}: {response.text[:200]}")
    payload = response.json()
    results: list[WebResult] = []
    for item in payload.get("results", []) or []:
        url = str(item.get("url") or "").strip()
        title = _clean(item.get("title"), 300)
        if not url and not title:
            continue
        results.append(
            WebResult(
                title=title or url,
                url=url,
                snippet=_clean(item.get("content") or item.get("snippet")),
                provider="tavily",
            )
        )
    return results[:max_results]


def _ddgs_search(query: str, max_results: int, settings: Settings) -> list[WebResult]:
    from ddgs import DDGS

    try:
        with DDGS(timeout=int(settings.request_timeout)) as client:
            raw_results = client.text(query, max_results=max_results)
    except Exception as exc:  # noqa: BLE001
        message = str(exc)
        if "no results" in message.lower():
            return []
        raise RuntimeError(f"DuckDuckGo search failed: {exc}") from exc

    results: list[WebResult] = []
    for item in raw_results or []:
        if not isinstance(item, dict):
            continue
        url = str(item.get("href") or item.get("url") or item.get("link") or "").strip()
        title = _clean(item.get("title"), 300)
        snippet = _clean(item.get("body") or item.get("snippet") or item.get("description"))
        if not url and not title:
            continue
        results.append(
            WebResult(title=title or url, url=url, snippet=snippet, provider="duckduckgo")
        )
    return results[:max_results]


def _wikipedia_search(query: str, max_results: int, settings: Settings) -> list[WebResult]:
    endpoint = f"https://{settings.wiki_language}.wikipedia.org/w/api.php"
    response = requests.get(
        endpoint,
        params={
            "action": "query",
            "generator": "search",
            "gsrsearch": query,
            "gsrlimit": max_results,
            "prop": "extracts|info",
            "exintro": 1,
            "explaintext": 1,
            "inprop": "url",
            "format": "json",
            "utf8": 1,
        },
        timeout=settings.request_timeout,
        headers={"User-Agent": _USER_AGENT},
    )
    if response.status_code >= 400:
        raise RuntimeError(f"Wikipedia HTTP {response.status_code}")
    payload = response.json()
    pages = (payload.get("query") or {}).get("pages") or {}
    ordered = sorted(
        pages.values(),
        key=lambda page: int(page.get("index", 10**9)),
    )
    results: list[WebResult] = []
    for page in ordered:
        title = _clean(page.get("title"), 300)
        if not title:
            continue
        url = str(page.get("fullurl") or "").strip()
        if not url:
            url = f"https://{settings.wiki_language}.wikipedia.org/wiki/{quote(title.replace(' ', '_'))}"
        snippet = _clean(page.get("extract"), 1200)
        if not snippet:
            continue
        results.append(
            WebResult(title=title, url=url, snippet=snippet, provider="wikipedia")
        )
    return results[:max_results]


def _providers_for(settings: Settings) -> list[str]:
    provider = settings.web_search_provider
    if provider == "auto":
        providers: list[str] = []
        if settings.tavily_api_key:
            providers.append("tavily")
        providers.extend(["ddgs", "wikipedia"])
        return providers
    mapping = {
        "tavily": ["tavily"],
        "ddgs": ["ddgs"],
        "wikipedia": ["wikipedia"],
        "none": [],
    }
    if provider not in mapping:
        raise ValueError(
            f"Unknown CRAG_WEB_SEARCH_PROVIDER={provider!r}; "
            "expected auto, tavily, ddgs, wikipedia, or none"
        )
    return mapping[provider]


def _run_provider(provider: str, query: str, limit: int, settings: Settings) -> list[WebResult]:
    if provider == "tavily":
        return _tavily_search(query, limit, settings)
    if provider == "ddgs":
        return _ddgs_search(query, limit, settings)
    if provider == "wikipedia":
        return _wikipedia_search(query, limit, settings)
    return []


def search_web(rewritten: RewrittenQuery, settings: Settings | None = None) -> WebSearchResult:
    """Run all rewritten queries and aggregate de-duplicated web results.

    Failures are returned in ``WebSearchResult.errors`` instead of raised so the
    graph can continue to ``refine`` with whatever evidence is available.
    """
    settings = settings or get_settings()
    queries = _dedupe_queries(rewritten, settings.web_max_queries)
    if not queries:
        return WebSearchResult(
            queries=[],
            results=[],
            provider=settings.web_search_provider,
            errors=["The query rewriter produced no search query."],
        )

    try:
        providers = _providers_for(settings)
    except ValueError as exc:
        return WebSearchResult(
            queries=queries,
            results=[],
            provider=settings.web_search_provider,
            errors=[str(exc)],
        )

    if not providers:
        return WebSearchResult(
            queries=queries,
            results=[],
            provider="none",
            errors=["Web search is disabled (CRAG_WEB_SEARCH_PROVIDER=none)."],
        )

    all_results: list[WebResult] = []
    errors: list[str] = []
    seen_urls: set[str] = set()
    seen_titles: set[str] = set()
    used_providers: list[str] = []
    limit = settings.web_results_per_query

    for query in queries:
        query_results: list[WebResult] = []
        for provider in providers:
            try:
                candidate_results = _run_provider(provider, query, limit, settings)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Web search provider %s failed for %r: %s", provider, query, exc)
                errors.append(f"{provider} ({query[:80]}): {str(exc)[:240]}")
                continue
            if candidate_results:
                query_results = candidate_results
                if provider not in used_providers:
                    used_providers.append(provider)
                break
            errors.append(f"{provider} returned no results for {query[:80]!r}")

        for result in query_results:
            url_key = result.url.rstrip("/").lower()
            title_key = re.sub(r"\s+", " ", result.title).strip().lower()
            if (url_key and url_key in seen_urls) or (title_key and title_key in seen_titles):
                continue
            if url_key:
                seen_urls.add(url_key)
            if title_key:
                seen_titles.add(title_key)
            all_results.append(result)

    unique_errors = list(dict.fromkeys(errors))
    return WebSearchResult(
        queries=queries,
        results=all_results,
        provider="+".join(used_providers) if used_providers else "none",
        errors=unique_errors[:10],
    )
