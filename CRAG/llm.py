"""Small helpers for calling the configured ADK model directly outside an agent loop.

Used by the ``eval_each_doc`` node to run an LLM-as-judge retrieval evaluation
while still going through ADK's model registry (Gemini, LiteLLM, Ollama, ...).
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path
from typing import Any

from google.adk.models import LLMRegistry
from google.adk.models.lite_llm import LiteLlm
from google.adk.models.llm_request import LlmRequest
from google.genai import types

from .config import Settings


def build_model(model_spec: str) -> Any:
    """Resolve a model spec; provider/model routes are handled by LiteLLM."""
    model_spec = model_spec.strip()
    if model_spec.startswith("litellm:"):
        return LiteLlm(model=model_spec.split(":", 1)[1])
    if "/" in model_spec:
        return LiteLlm(model=model_spec)
    return LLMRegistry.new_llm(model_spec)


def credentials_maybe_available(model_spec: str) -> bool:
    """Best-effort check to avoid a doomed LLM judge call when no credentials exist."""
    model = model_spec.strip().lower()
    if model.startswith("litellm:"):
        model = model.split(":", 1)[1]
    env = os.environ

    if "ollama" in model or model.startswith("gemma3:"):
        return True
    if model.startswith(("gemini", "gemma-4")):
        if env.get("GEMINI_API_KEY") or env.get("GOOGLE_API_KEY"):
            return True
        adc_file = Path.home() / ".config" / "gcloud" / "application_default_credentials.json"
        return bool(env.get("GOOGLE_APPLICATION_CREDENTIALS") or adc_file.is_file())
    if model.startswith(("gpt-", "o1", "o3", "o4", "openai/")):
        return bool(env.get("OPENAI_API_KEY"))
    provider_keys = (
        ("anthropic", "ANTHROPIC_API_KEY"),
        ("claude", "ANTHROPIC_API_KEY"),
        ("groq/", "GROQ_API_KEY"),
        ("mistral/", "MISTRAL_API_KEY"),
        ("deepseek/", "DEEPSEEK_API_KEY"),
        ("openrouter/", "OPENROUTER_API_KEY"),
    )
    for provider, env_name in provider_keys:
        if provider in model:
            return bool(env.get(env_name))
    # Unknown provider: let the call be attempted and fall back on failure.
    return True


async def generate_text(
    prompt: str,
    *,
    system_instruction: str,
    settings: Settings,
    model_spec: str | None = None,
    json_mode: bool = False,
    temperature: float = 0.0,
) -> str:
    """Run a single-turn generation through an ADK ``BaseLlm`` and return its text."""
    resolved_model = model_spec or settings.eval_model
    model = build_model(resolved_model)
    config = types.GenerateContentConfig(
        system_instruction=system_instruction,
        temperature=temperature,
        response_mime_type="application/json" if json_mode else None,
        http_options=types.HttpOptions(timeout=settings.llm_timeout_ms),
    )
    request = LlmRequest(
        model=resolved_model,
        contents=[
            types.Content(
                role="user",
                parts=[types.Part(text=prompt)],
            )
        ],
        config=config,
    )

    text_parts: list[str] = []
    async for response in model.generate_content_async(request, stream=False):
        if getattr(response, "error_code", None):
            raise RuntimeError(
                f"LLM call failed ({response.error_code}): {response.error_message or 'unknown error'}"
            )
        content = getattr(response, "content", None)
        if content is None:
            continue
        for part in content.parts or []:
            if part.text and not getattr(part, "thought", False):
                text_parts.append(part.text)

    text = "".join(text_parts).strip()
    if not text:
        raise RuntimeError("LLM returned an empty response")
    return text


def parse_json_response(text: str) -> Any:
    """Parse JSON from a model response, tolerating ```json fences and surrounding prose."""
    cleaned = text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s*```$", "", cleaned)

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        pass

    for opener, closer in (("{", "}"), ("[", "]")):
        start = cleaned.find(opener)
        end = cleaned.rfind(closer)
        if start != -1 and end > start:
            try:
                return json.loads(cleaned[start : end + 1])
            except json.JSONDecodeError:
                continue
    raise ValueError("Model response did not contain valid JSON")
