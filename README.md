# Corrective RAG (CRAG) with Google ADK

A local, multimodal **Corrective Retrieval-Augmented Generation** agent built with
Google ADK `Workflow`, Hugging Face CLIP embeddings, and a persistent FAISS vector
store.

The workflow matches `CRAG_nodes.png`:

```text
__start__
   │
retrieve                 (CLIP text/image embedding -> local FAISS search)
   │
eval_each_doc            (per-document verdict: correct | ambiguous | incorrect)
   ├── sufficient ──────► refine ─────────► generate ──► __end__
   └── insufficient ──► rewrite_query ──► web_search ──► refine
```

## Features

- **Multimodal local knowledge base** — text files, PDFs, and images share one
  CLIP embedding space (`openai/clip-vit-base-patch32`), indexed with
  `faiss.IndexFlatIP` over L2-normalized vectors.
- **Text, image, or combined queries** — CLIP embeds both the text and image
  parts of the user message (weighted by `CRAG_QUERY_TEXT_WEIGHT`) into a single
  search vector.
- **True CRAG evaluation loop** — `eval_each_doc` assigns a verdict to every
  retrieved document. With model credentials available it uses an LLM judge for
  text-bearing documents; uncaptioned images use CLIP similarity, and any judge
  failure falls back to modality-aware local CLIP thresholds. The branch is
  `sufficient` when at least one document is `correct`, otherwise `insufficient`.
- **Conditional web search** — insufficient evidence triggers `rewrite_query`
  and `web_search`, then merges web snippets with surviving local evidence.
- **Image-aware generation** — `refine` builds a multimodal `types.Content`
  message containing the refined evidence text, the original query image (if
  any), and locally retrieved images. Image files are attached as inline data so
  the final vision-capable LLM can actually see them.
- **Persisted index** — `index.faiss`, `documents.jsonl`, and `manifest.json` are
  stored under `data/faiss_index/` by default and reloaded automatically.

## Quick start

```bash
# 1. Install dependencies (PyTorch CPU wheel comes from the pytorch-cpu index)
uv sync

# 2. Configure model + search credentials
cp .env.example CRAG/.env    # or copy to .env in the project root
# edit CRAG/.env, e.g. set GEMINI_API_KEY/GOOGLE_API_KEY and TAVILY_API_KEY

# 3. Build the local multimodal FAISS index from data/corpus
uv run python -m CRAG.ingest --source data/corpus

# 4. Run the agent
uv run adk run CRAG "What is the battery runtime of Orbit-1?"
# or the web UI:
uv run adk web .
```

The first ingestion or retrieval run downloads the CLIP model
(`openai/clip-vit-base-patch32`, ~600 MB) into the Hugging Face cache, then runs
fully offline for embeddings. The sample corpus in `data/corpus/` contains the
Orbit-1 robot, Helios lantern, a warranty policy, and an image of Orbit-1 with a
caption sidecar.

> The generated index is git-ignored. Rebuild it after adding or changing corpus
> files. If the index is missing at query time, `retrieve` records a warning and
> the graph still proceeds through the insufficient-evidence/web-search branch.

## Adding documents and images

Drop files into `data/corpus/` (or any folder) and rebuild:

```bash
uv run python -m CRAG.ingest --source /path/to/corpus --index-dir data/faiss_index
```

Supported files:

| Type | Extensions | How it is indexed |
| --- | --- | --- |
| Plain text / Markdown | `.txt`, `.md`, `.markdown`, `.rst` | Chunked (default 400 chars, 80 overlap) and embedded with CLIP text tower |
| PDF | `.pdf` | Text extracted per page with `pypdf`, then chunked/embedded |
| Images | `.png`, `.jpg`, `.jpeg`, `.webp`, `.bmp` | Embedded with CLIP image tower; decoded/verified with Pillow |

Optional image captions: create `photo.png.caption.txt` or
`photo.caption.txt` next to an image. The caption is stored as the image
document's text (used by the LLM judge and shown to the final LLM), while
retrieval still uses the image's CLIP embedding.

Useful ingestion options:

```text
--source PATH            corpus folder (default: data/corpus)
--index-dir PATH         output folder (default: data/faiss_index)
--clip-model ID          default: openai/clip-vit-base-patch32
--device auto|cpu|cuda
--chunk-size N
--chunk-overlap N
--batch-size N
--verbose
```

Store layout:

```text
data/faiss_index/
  index.faiss       FAISS IndexFlatIP vectors (cosine similarity via inner product)
  documents.jsonl   one JSON metadata/text record per vector, in vector order
  manifest.json     model id, dimension, count, creation time, metric
```

If you change `CRAG_CLIP_MODEL`, rebuild the index; dimensions must match.

## How the graph works

1. **`retrieve`** (`FunctionNode`)
   Extracts text and images from the user `types.Content`, snapshots the user's
   image payloads into `temp:crag_query_images`, embeds the query with CLIP, and
   searches FAISS for `CRAG_TOP_K` candidates. Failures (missing index, model
   errors) are recorded as a warning rather than raised.
2. **`eval_each_doc`** (`FunctionNode`)
   Evaluates every retrieved document and stores the result in
   `temp:crag_eval_result`. Routes `sufficient` if any document is `correct`,
   else `insufficient`.
   - **LLM judge:** text and PDF chunks, plus captioned images, are sent as JSON
     and return `correct` / `ambiguous` / `incorrect` verdicts.
   - **Local fallback:** modality-aware CLIP cosine thresholds:
     text→text `0.72/0.64`, fused text+image→text `0.55/0.47`,
     image↔text `0.27/0.22`, fused→image `0.58/0.50`,
     image→image `0.94/0.90` (correct/ambiguous).
   - Set `CRAG_EVAL_MODE=local` to force local-only evaluation (useful for
     offline tests or deterministic behavior), `llm` to require the judge, or
     keep `auto` (default).
3. **`rewrite_query`** (`LlmAgent`, insufficient route only)
   Produces structured `RewrittenQuery` output with 1–3 standalone search
   queries. Its `before_model_callback` attaches the original user image (from
   temporary state), so image-only or mixed queries can be described in text for
   web search. The original image is also forwarded to the final generator.
4. **`web_search`** (`FunctionNode`, insufficient route only)
   Runs the rewritten queries through a configurable provider:
   - **auto** (default): Tavily if `TAVILY_API_KEY` is set, then DuckDuckGo via
     `ddgs`, then the Wikipedia API.
   - Force with `CRAG_WEB_SEARCH_PROVIDER=tavily|ddgs|wikipedia|none`.
   Errors and empty results are returned in `WebSearchResult.errors`; the graph
   still continues to `refine`.
5. **`refine`** (`FunctionNode`)
   Drops `incorrect` local documents, keeps `correct`/`ambiguous` ones, merges
   web results when on the web branch, renders source-tagged evidence blocks
   (`[S1]`, `[S2]`, …) within `CRAG_MAX_CONTEXT_CHARS`, and attaches the original
   user image plus up to `CRAG_MAX_IMAGES` retrieved local images. Returns an
   `Event(output=types.Content(...))` so the next node sees a normal user turn.
6. **`generate`** (`LlmAgent`)
   Terminal node. Answers the original query using only the refined evidence and
   attached images, cites sources by label, and states when evidence is
   insufficient.

## Multimodal usage

- **Text query:** send a normal text message.
- **Image query:** attach an image in the ADK web UI (or send a user `Content`
  with an image part). `retrieve` embeds it with the CLIP image tower; image
  documents can match directly and the generator receives both the query image
  and any retrieved images.
- **Combined query:** send text plus one or more images; `retrieve` fuses the
  normalized text and image vectors using `CRAG_QUERY_TEXT_WEIGHT` (default 0.5).

Programmatic example:

```python
import asyncio
from pathlib import Path

from google.adk.apps import App
from google.adk.runners import InMemoryRunner
from google.genai import types

from CRAG.agent import root_agent

async def main() -> None:
    runner = InMemoryRunner(app=App(name="CRAG", root_agent=root_agent))
    session = await runner.session_service.create_session(
        app_name="CRAG", user_id="demo"
    )
    image = Path("data/corpus/orbit_one.png").read_bytes()
    message = types.Content(
        role="user",
        parts=[
            types.Part(text="What is this robot and what is its battery runtime?"),
            types.Part.from_bytes(data=image, mime_type="image/png"),
        ],
    )
    async for event in runner.run_async(
        user_id="demo", session_id=session.id, new_message=message
    ):
        if event.content and event.content.role == "model":
            for part in event.content.parts:
                if part.text:
                    print(part.text)

asyncio.run(main())
```

## Configuration

All settings are environment variables (loaded from the project-root `.env`
and/or `CRAG/.env`; existing shell variables take precedence). See
`.env.example` for the full annotated list:

| Variable | Default | Purpose |
| --- | --- | --- |
| `CRAG_MODEL` | `openai/gpt-4o` | Model for `rewrite_query` and `generate` (ADK model string; provider/model routes use LiteLlm) |
| `CRAG_EVAL_MODEL` | same as `CRAG_MODEL` | Model for the `eval_each_doc` LLM judge |
| `CRAG_LLM_TIMEOUT_MS` | `180000` | LLM request timeout in ms |
| `CRAG_CLIP_MODEL` | `openai/clip-vit-base-patch32` | Hugging Face CLIP model |
| `CRAG_CLIP_DEVICE` | `auto` | `auto`, `cpu`, or `cuda` |
| `CRAG_EMBED_BATCH_SIZE` | `16` | Embedding batch size |
| `CRAG_INDEX_DIR` | `data/faiss_index` | Local FAISS index folder |
| `CRAG_TOP_K` | `5` | Number of local candidates |
| `CRAG_MIN_RETRIEVAL_SCORE` | `0.0` | Minimum cosine similarity |
| `CRAG_CHUNK_SIZE` / `CRAG_CHUNK_OVERLAP` | `400` / `80` | Text chunking during ingest |
| `CRAG_EVAL_MODE` | `auto` | `auto`, `llm`, or `local` |
| `CRAG_JUDGE_MAX_CHARS` | `1500` | Max text chars per document sent to the LLM judge |
| `CRAG_MAX_CONTEXT_CHARS` | `6000` | Evidence budget for `refine` |
| `CRAG_MAX_IMAGES` / `CRAG_MAX_IMAGE_BYTES` | `3` / `8000000` | Limits on attached retrieved images |
| `CRAG_QUERY_TEXT_WEIGHT` | `0.5` | Text weight in fused text+image query vectors |
| `CRAG_WEB_SEARCH_PROVIDER` | `auto` | `auto`, `tavily`, `ddgs`, `wikipedia`, or `none` |
| `TAVILY_API_KEY` | unset | Enables Tavily in `auto` mode |
| `CRAG_WEB_RESULTS_PER_QUERY` | `3` | Web results requested per rewritten query |
| `CRAG_WEB_MAX_QUERIES` | `3` | Max rewritten queries executed per run |
| `CRAG_REQUEST_TIMEOUT` | `20` | Web request timeout in seconds |
| `CRAG_WIKI_LANGUAGE` | `en` | Wikipedia language subdomain for fallback |

Model provider examples:

- OpenAI via LiteLlm (default): `OPENAI_API_KEY`, `CRAG_MODEL=openai/gpt-4o`.
- Gemini API: `GOOGLE_API_KEY` or `GEMINI_API_KEY`, `CRAG_MODEL=gemini-3.5-flash`.
- Ollama (local): `CRAG_MODEL=ollama_chat/llama3.1` with the Ollama server running.
- Other LiteLlm providers: use `provider/model` (for example `anthropic/claude-sonnet-4-5`).
  The final generator must be vision-capable to use image inputs.

When credentials are absent and `CRAG_EVAL_MODE=auto`, `eval_each_doc` does not
attempt an LLM call; it uses local CLIP thresholds. Generation still requires a
working model provider.

## Files

```text
CRAG/
  agent.py        Workflow graph, rewrite_query/generate LlmAgents, App export
  nodes.py        retrieve, eval_each_doc, web_search, refine, visual callbacks
  evaluator.py    LLM judge + CLIP fallback verdicts and routing summary
  embeddings.py   Lazy CLIP text/image embedder
  vectorstore.py  Persistent FAISS IndexFlatIP store with manifest
  ingest.py       Corpus loader and `python -m CRAG.ingest` CLI
  web_search.py   Tavily / ddgs / Wikipedia search with fallback
  llm.py          ADK/LiteLlm model resolution and JSON generation helpers
  schemas.py      Pydantic node I/O schemas
  config.py       Environment-backed settings
data/
  corpus/         Sample multimodal corpus (text + image + caption)
  faiss_index/    Generated local index (git-ignored)
```
