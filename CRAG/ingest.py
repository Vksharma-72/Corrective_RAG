"""Build the local multimodal FAISS index from a folder of documents and images.

Usage:
    uv run python -m CRAG.ingest --source data/corpus --index-dir data/faiss_index

Supported files:
    - .txt, .md, .markdown, .rst -> chunked and embedded with CLIP's text tower
    - .pdf -> text extracted per page with pypdf, then chunked
    - .png, .jpg, .jpeg, .webp, .bmp -> embedded with CLIP's image tower
      Optional caption sidecar: ``<image>.caption.txt`` or ``<stem>.caption.txt``
"""

from __future__ import annotations

import argparse
import hashlib
import logging
import re
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np

if __package__ in (None, ""):
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from CRAG.config import PROJECT_ROOT, Settings, get_settings
    from CRAG.embeddings import get_embedder
    from CRAG.schemas import RetrievedDoc
    from CRAG.vectorstore import VectorStore
else:
    from .config import PROJECT_ROOT, Settings, get_settings
    from .embeddings import get_embedder
    from .schemas import RetrievedDoc
    from .vectorstore import VectorStore

logger = logging.getLogger(__name__)

TEXT_EXTENSIONS = {".txt", ".md", ".markdown", ".rst"}
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".webp", ".bmp"}
PDF_EXTENSIONS = {".pdf"}


def chunk_text(text: str, max_chars: int = 400, overlap: int = 80) -> list[str]:
    """Split text into overlapping, paragraph-aware chunks of at most ~max_chars."""
    normalized = re.sub(r"\r\n?", "\n", text or "")
    normalized = re.sub(r"[ \t]+", " ", normalized)
    normalized = re.sub(r"\n{3,}", "\n\n", normalized).strip()
    if not normalized:
        return []

    overlap = max(0, min(overlap, max_chars - 1))
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", normalized) if p.strip()]
    pieces: list[str] = []
    for paragraph in paragraphs:
        if len(paragraph) <= max_chars:
            pieces.append(paragraph)
            continue
        # Long paragraph: split into overlapping windows, preferring whitespace boundaries.
        start = 0
        while start < len(paragraph):
            end = min(len(paragraph), start + max_chars)
            if end < len(paragraph):
                cut = paragraph.rfind(" ", start + max_chars // 2, end)
                if cut > start:
                    end = cut
            piece = paragraph[start:end].strip()
            if piece:
                pieces.append(piece)
            if end >= len(paragraph):
                break
            start = max(start + 1, end - overlap)

    chunks: list[str] = []
    current = ""
    for piece in pieces:
        candidate = f"{current}\n\n{piece}" if current else piece
        if len(candidate) <= max_chars:
            current = candidate
            continue
        if current:
            chunks.append(current)
        current = piece
    if current:
        chunks.append(current)
    return chunks


def _doc_id(relative_path: str, kind: str, chunk_index: int, content: str) -> str:
    digest = hashlib.sha1(
        f"{relative_path}|{kind}|{chunk_index}|{content[:120]}".encode("utf-8", errors="ignore")
    ).hexdigest()[:16]
    return f"{kind}-{digest}"


def _caption_for(image_path: Path) -> str:
    names = {
        (image_path.name + ".caption.txt").lower(),
        (image_path.stem + ".caption.txt").lower(),
    }
    try:
        candidates = sorted(p for p in image_path.parent.iterdir() if p.name.lower() in names)
    except OSError:
        return ""
    for candidate in candidates:
        if candidate.is_file():
            try:
                return candidate.read_text(encoding="utf-8", errors="ignore").strip()
            except OSError:
                return ""
    return ""


def _iter_source_files(source_dir: Path) -> list[Path]:
    files: list[Path] = []
    for path in sorted(source_dir.rglob("*")):
        if not path.is_file():
            continue
        if any(part.startswith(".") for part in path.relative_to(source_dir).parts):
            continue
        if path.name.lower().endswith(".caption.txt"):
            continue
        if path.suffix.lower() in TEXT_EXTENSIONS | IMAGE_EXTENSIONS | PDF_EXTENSIONS:
            files.append(path)
    return files


def load_corpus_documents(source_dir: str | Path, settings: Settings) -> list[RetrievedDoc]:
    """Read all supported files under ``source_dir`` into indexable documents."""
    source_dir = Path(source_dir).expanduser().resolve()
    if not source_dir.is_dir():
        raise FileNotFoundError(f"Corpus directory not found: {source_dir}")

    documents: list[RetrievedDoc] = []
    for path in _iter_source_files(source_dir):
        relative = path.relative_to(source_dir).as_posix()
        suffix = path.suffix.lower()
        try:
            if suffix in IMAGE_EXTENSIONS:
                # Verify that PIL can decode the image before indexing it.
                from PIL import Image

                with Image.open(path) as image:
                    image.verify()
                caption = _caption_for(path)
                documents.append(
                    RetrievedDoc(
                        id=_doc_id(relative, "image", 0, relative),
                        kind="image",
                        text=caption or f"Image: {relative}",
                        source=relative,
                        source_path=str(path.resolve()),
                        metadata={"caption": caption} if caption else {},
                    )
                )
                continue

            if suffix in PDF_EXTENSIONS:
                from pypdf import PdfReader

                reader = PdfReader(str(path))
                chunk_index = 0
                for page_number, page in enumerate(reader.pages, start=1):
                    try:
                        page_text = page.extract_text() or ""
                    except Exception as exc:  # noqa: BLE001
                        logger.warning("Could not extract text from %s page %s: %s", relative, page_number, exc)
                        continue
                    for chunk in chunk_text(page_text, settings.chunk_size, settings.chunk_overlap):
                        documents.append(
                            RetrievedDoc(
                                id=_doc_id(relative, "pdf", chunk_index, chunk),
                                kind="pdf",
                                text=chunk,
                                source=relative,
                                source_path=str(path.resolve()),
                                metadata={"page": page_number},
                            )
                        )
                        chunk_index += 1
                continue

            if suffix in TEXT_EXTENSIONS:
                text = path.read_text(encoding="utf-8", errors="ignore")
                for chunk_index, chunk in enumerate(
                    chunk_text(text, settings.chunk_size, settings.chunk_overlap)
                ):
                    documents.append(
                        RetrievedDoc(
                            id=_doc_id(relative, "text", chunk_index, chunk),
                            kind="text",
                            text=chunk,
                            source=relative,
                            source_path=str(path.resolve()),
                        )
                    )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Skipping %s: %s", relative, exc)

    return documents


def build_index(
    source_dir: str | Path,
    index_dir: str | Path | None = None,
    settings: Settings | None = None,
) -> dict[str, Any]:
    """Ingest ``source_dir`` with CLIP and persist a FAISS index to ``index_dir``."""
    settings = settings or get_settings()
    if index_dir is not None:
        settings = replace(settings, index_dir=Path(index_dir).expanduser().resolve())
    source_path = Path(source_dir).expanduser().resolve()

    documents = load_corpus_documents(source_path, settings)
    if not documents:
        raise ValueError(
            f"No supported files found in {source_path}. "
            "Add .txt/.md/.pdf files or .png/.jpg/.webp images and try again."
        )

    embedder = get_embedder(settings)
    text_indices = [i for i, doc in enumerate(documents) if doc.kind != "image"]
    image_indices = [i for i, doc in enumerate(documents) if doc.kind == "image"]

    image_paths: list[str] = []
    for index in image_indices:
        source_path = documents[index].source_path
        if not source_path:
            raise ValueError(f"Image document is missing source_path: {documents[index].source}")
        image_paths.append(source_path)

    text_vectors = (
        embedder.embed_texts([documents[i].text for i in text_indices])
        if text_indices
        else None
    )
    image_vectors = embedder.embed_image_paths(image_paths) if image_paths else None
    sample = text_vectors if text_vectors is not None else image_vectors
    assert sample is not None
    vectors = np.zeros((len(documents), sample.shape[1]), dtype=np.float32)
    if text_indices and text_vectors is not None:
        vectors[text_indices] = text_vectors
    if image_indices and image_vectors is not None:
        if image_vectors.shape[1] != vectors.shape[1]:
            raise RuntimeError(
                f"CLIP text/image dimension mismatch: {vectors.shape[1]} vs {image_vectors.shape[1]}"
            )
        vectors[image_indices] = image_vectors

    store = VectorStore(index_dir=settings.index_dir, settings=settings)
    store.build(documents, vectors, embedding_model=settings.clip_model)

    summary = {
        "documents": len(documents),
        "text_documents": len(text_indices),
        "image_documents": len(image_indices),
        "dimension": int(vectors.shape[1]),
        "embedding_model": settings.clip_model,
        "source": str(source_path),
        "index_dir": str(settings.index_dir),
    }
    return summary


def _parse_args() -> argparse.Namespace:
    defaults = get_settings()
    parser = argparse.ArgumentParser(
        description="Build a local multimodal FAISS index with Hugging Face CLIP embeddings."
    )
    parser.add_argument(
        "--source",
        type=Path,
        default=PROJECT_ROOT / "data" / "corpus",
        help="Folder containing .txt/.md/.pdf files and/or images (default: data/corpus).",
    )
    parser.add_argument(
        "--index-dir",
        type=Path,
        default=defaults.index_dir,
        help=f"Where to write index.faiss/documents.jsonl/manifest.json (default: {defaults.index_dir}).",
    )
    parser.add_argument("--clip-model", default=defaults.clip_model, help="Hugging Face CLIP model id.")
    parser.add_argument("--device", default=defaults.clip_device, help="CLIP device: auto, cpu, or cuda.")
    parser.add_argument("--chunk-size", type=int, default=defaults.chunk_size, help="Text chunk size in characters.")
    parser.add_argument("--chunk-overlap", type=int, default=defaults.chunk_overlap, help="Chunk overlap characters.")
    parser.add_argument("--batch-size", type=int, default=defaults.embed_batch_size, help="Embedding batch size.")
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging.")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(levelname)s %(name)s: %(message)s",
    )
    settings = replace(
        get_settings(),
        clip_model=args.clip_model,
        clip_device=args.device,
        chunk_size=max(100, args.chunk_size),
        chunk_overlap=max(0, args.chunk_overlap),
        embed_batch_size=max(1, args.batch_size),
    )
    summary = build_index(args.source, args.index_dir, settings)
    print(
        "Built local multimodal FAISS index\n"
        f"  documents:     {summary['documents']} "
        f"({summary['text_documents']} text/pdf, {summary['image_documents']} image)\n"
        f"  embedding:     {summary['embedding_model']} (dim={summary['dimension']})\n"
        f"  source folder: {summary['source']}\n"
        f"  index folder:  {summary['index_dir']}"
    )


if __name__ == "__main__":
    main()
