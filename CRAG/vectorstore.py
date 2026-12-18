"""Local persistent FAISS vector store for multimodal CLIP embeddings."""

from __future__ import annotations

import json
import logging
import os
import threading
from datetime import datetime, timezone
from pathlib import Path

import faiss
import numpy as np

from .config import Settings, get_settings
from .schemas import RetrievedDoc

logger = logging.getLogger(__name__)

INDEX_FILENAME = "index.faiss"
DOCUMENTS_FILENAME = "documents.jsonl"
MANIFEST_FILENAME = "manifest.json"


class IndexNotReadyError(RuntimeError):
    """Raised when the local FAISS index has not been built yet."""


class VectorStore:
    """FAISS ``IndexFlatIP`` over normalized CLIP vectors plus JSONL metadata.

    The directory layout is intentionally simple and inspectable:
      - ``index.faiss``: FAISS index (inner product == cosine similarity)
      - ``documents.jsonl``: one JSON document per vector, in vector order
      - ``manifest.json``: embedding model, dimension, count, creation time
    """

    def __init__(self, index_dir: str | Path | None = None, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        self.index_dir = Path(index_dir) if index_dir is not None else self._settings.index_dir
        self.index_path = self.index_dir / INDEX_FILENAME
        self.documents_path = self.index_dir / DOCUMENTS_FILENAME
        self.manifest_path = self.index_dir / MANIFEST_FILENAME
        self._lock = threading.RLock()
        self._index: faiss.Index | None = None
        self._documents: list[RetrievedDoc] = []
        self._fingerprint: tuple[float, float, float] | None = None

    @property
    def is_ready(self) -> bool:
        return (
            self.index_path.is_file()
            and self.documents_path.is_file()
            and self.manifest_path.is_file()
        )

    def _current_fingerprint(self) -> tuple[float, float, float]:
        return (
            self.index_path.stat().st_mtime,
            self.documents_path.stat().st_mtime,
            self.manifest_path.stat().st_mtime,
        )

    def build(
        self,
        documents: list[RetrievedDoc],
        vectors: np.ndarray,
        *,
        embedding_model: str,
    ) -> None:
        """Write a fresh index and metadata files atomically."""
        if len(documents) != len(vectors):
            raise ValueError(
                f"Document/vector count mismatch: {len(documents)} documents vs {len(vectors)} vectors"
            )
        if len(documents) == 0:
            raise ValueError("Cannot build a FAISS index with zero documents")

        matrix = np.ascontiguousarray(vectors, dtype=np.float32)
        if matrix.ndim != 2:
            raise ValueError(f"Expected a 2-D embedding matrix, got shape {matrix.shape}")
        if not np.isfinite(matrix).all():
            raise ValueError("Embedding matrix contains NaN or infinite values")

        dimension = int(matrix.shape[1])
        index = faiss.IndexFlatIP(dimension)
        index.add(matrix)

        manifest = {
            "format_version": 1,
            "metric": "inner_product",
            "embedding_model": embedding_model,
            "dimension": dimension,
            "count": len(documents),
            "created_at": datetime.now(timezone.utc).isoformat(),
        }

        self.index_dir.mkdir(parents=True, exist_ok=True)
        tmp_index = self.index_path.with_suffix(".faiss.tmp")
        tmp_docs = self.documents_path.with_suffix(".jsonl.tmp")
        tmp_manifest = self.manifest_path.with_suffix(".json.tmp")

        faiss.write_index(index, str(tmp_index))
        with tmp_docs.open("w", encoding="utf-8") as handle:
            for document in documents:
                payload = document.model_dump(mode="json")
                payload.pop("score", None)
                handle.write(json.dumps(payload, ensure_ascii=False) + "\n")
        tmp_manifest.write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")

        os.replace(tmp_index, self.index_path)
        os.replace(tmp_docs, self.documents_path)
        os.replace(tmp_manifest, self.manifest_path)

        with self._lock:
            self._index = index
            self._documents = [doc.model_copy(update={"score": 0.0}) for doc in documents]
            self._fingerprint = self._current_fingerprint()
        logger.info("Saved FAISS index with %s vectors of dim %s to %s", len(documents), dimension, self.index_dir)

    def _load_locked(self) -> None:
        if not self.is_ready:
            raise IndexNotReadyError(
                f"FAISS index not found in {self.index_dir}. "
                "Build it first with: uv run python -m CRAG.ingest --source data/corpus"
            )

        fingerprint = self._current_fingerprint()
        if self._index is not None and self._fingerprint == fingerprint:
            return

        index = faiss.read_index(str(self.index_path))
        manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        documents: list[RetrievedDoc] = []
        with self.documents_path.open("r", encoding="utf-8") as handle:
            for line_number, line in enumerate(handle, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    documents.append(RetrievedDoc.model_validate_json(line))
                except Exception as exc:  # noqa: BLE001
                    raise ValueError(
                        f"Invalid document record on line {line_number} of {self.documents_path}: {exc}"
                    ) from exc

        if int(index.ntotal) != len(documents):
            raise ValueError(
                f"FAISS index has {index.ntotal} vectors but {len(documents)} documents were found"
            )
        manifest_dim = int(manifest.get("dimension", index.d))
        if manifest_dim != int(index.d):
            raise ValueError(
                f"Manifest dimension {manifest_dim} does not match FAISS index dimension {index.d}"
            )

        self._index = index
        self._documents = documents
        self._fingerprint = fingerprint
        logger.info("Loaded FAISS index (%s vectors) from %s", index.ntotal, self.index_dir)

    def search(
        self,
        query_vector: np.ndarray,
        top_k: int | None = None,
        min_score: float | None = None,
    ) -> list[RetrievedDoc]:
        """Return the top-k nearest documents by cosine similarity."""
        settings = self._settings
        k = max(1, int(top_k if top_k is not None else settings.top_k))
        floor = float(min_score if min_score is not None else settings.min_retrieval_score)
        query = np.asarray(query_vector, dtype=np.float32).reshape(1, -1)
        if query.shape[1] == 0:
            return []

        with self._lock:
            self._load_locked()
            assert self._index is not None
            if query.shape[1] != self._index.d:
                raise ValueError(
                    "Query embedding dimension "
                    f"{query.shape[1]} does not match FAISS index dimension {self._index.d}. "
                    "The index was built with a different CLIP model; rebuild it with the same CRAG_CLIP_MODEL."
                )
            if self._index.ntotal == 0:
                return []
            k = min(k, int(self._index.ntotal))
            scores, indices = self._index.search(query, k)
            results: list[RetrievedDoc] = []
            for score, idx in zip(scores[0].tolist(), indices[0].tolist(), strict=True):
                if idx < 0:
                    continue
                if float(score) < floor:
                    continue
                document = self._documents[idx]
                results.append(document.model_copy(update={"score": float(score)}))
            return results


_stores: dict[str, VectorStore] = {}
_stores_lock = threading.Lock()


def get_vector_store(settings: Settings | None = None) -> VectorStore:
    """Return a process-wide cached store for the configured index directory."""
    settings = settings or get_settings()
    key = str(settings.index_dir)
    with _stores_lock:
        store = _stores.get(key)
        if store is None:
            store = VectorStore(index_dir=settings.index_dir, settings=settings)
            _stores[key] = store
        return store
