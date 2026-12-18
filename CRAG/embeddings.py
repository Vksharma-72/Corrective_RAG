"""Local CLIP embeddings for text and images (Hugging Face ``transformers``)."""

from __future__ import annotations

import logging
import threading
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .config import Settings, get_settings

logger = logging.getLogger(__name__)


class CLIPEmbedder:
    """Lazy, thread-safe CLIP text/image embedder returning L2-normalized vectors.

    ``openai/clip-vit-base-patch32`` maps text and images into the same
    512-dimensional embedding space, so a single FAISS inner-product index can
    serve text-to-text, text-to-image, image-to-text, and image-to-image search.
    """

    def __init__(self, model_name: str, device: str = "auto", batch_size: int = 16) -> None:
        self.model_name = model_name
        self.device_setting = device
        self.batch_size = max(1, batch_size)
        self._lock = threading.RLock()
        self._model: Any | None = None
        self._processor: Any | None = None
        self._torch: Any | None = None
        self._device: str = "cpu"

    def _resolve_device(self, torch: Any) -> str:
        if self.device_setting == "auto":
            return "cuda" if torch.cuda.is_available() else "cpu"
        return self.device_setting

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        with self._lock:
            if self._model is not None:
                return
            import torch
            from transformers import CLIPModel, CLIPProcessor

            device = self._resolve_device(torch)
            logger.info("Loading CLIP model %s on %s", self.model_name, device)
            processor = CLIPProcessor.from_pretrained(self.model_name)
            model = CLIPModel.from_pretrained(self.model_name)
            model.to(device)
            model.eval()
            self._torch = torch
            self._processor = processor
            self._model = model
            self._device = device

    @staticmethod
    def _unwrap_features(output: Any, torch: Any) -> Any:
        """Handle both transformers <5 tensors and 5.x ModelOutput objects."""
        if isinstance(output, torch.Tensor):
            return output
        for attr in ("pooler_output", "text_embeds", "image_embeds"):
            value = getattr(output, attr, None)
            if isinstance(value, torch.Tensor):
                return value
        if isinstance(output, (tuple, list)) and output:
            return output[0]
        raise TypeError(f"Unsupported CLIP feature output: {type(output)!r}")

    def _to_normalized_numpy(self, features: Any) -> np.ndarray:
        torch = self._torch
        assert torch is not None
        normalized = torch.nn.functional.normalize(features.float(), p=2, dim=-1)
        return normalized.detach().cpu().numpy().astype(np.float32)

    def embed_texts(self, texts: Sequence[str]) -> np.ndarray:
        """Embed texts. Returns shape ``(len(texts), dim)`` float32 normalized."""
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        self._ensure_loaded()
        torch = self._torch
        model = self._model
        processor = self._processor
        assert torch is not None and model is not None and processor is not None

        chunks: list[np.ndarray] = []
        for start in range(0, len(texts), self.batch_size):
            batch = [str(t or " ") for t in texts[start : start + self.batch_size]]
            inputs = processor(
                text=batch,
                return_tensors="pt",
                padding=True,
                truncation=True,
            )
            inputs = {
                key: value.to(self._device)
                for key, value in inputs.items()
                if hasattr(value, "to")
            }
            with torch.inference_mode():
                output = model.get_text_features(**inputs)
                features = self._unwrap_features(output, torch)
            chunks.append(self._to_normalized_numpy(features))
        return np.concatenate(chunks, axis=0)

    def embed_images(self, images: Sequence[Image.Image]) -> np.ndarray:
        """Embed PIL images. Returns shape ``(len(images), dim)`` float32 normalized."""
        if not images:
            return np.zeros((0, 0), dtype=np.float32)
        self._ensure_loaded()
        torch = self._torch
        model = self._model
        processor = self._processor
        assert torch is not None and model is not None and processor is not None

        chunks: list[np.ndarray] = []
        for start in range(0, len(images), self.batch_size):
            batch = [image.convert("RGB") for image in images[start : start + self.batch_size]]
            inputs = processor(images=batch, return_tensors="pt")
            inputs = {
                key: value.to(self._device)
                for key, value in inputs.items()
                if hasattr(value, "to")
            }
            with torch.inference_mode():
                output = model.get_image_features(**inputs)
                features = self._unwrap_features(output, torch)
            chunks.append(self._to_normalized_numpy(features))
        return np.concatenate(chunks, axis=0)

    def embed_image_paths(self, paths: Sequence[str | Path]) -> np.ndarray:
        """Load image files in batches and embed them."""
        if not paths:
            return np.zeros((0, 0), dtype=np.float32)
        chunks: list[np.ndarray] = []
        for start in range(0, len(paths), self.batch_size):
            batch_images: list[Image.Image] = []
            for raw_path in paths[start : start + self.batch_size]:
                with Image.open(Path(raw_path)) as image:
                    batch_images.append(image.convert("RGB"))
            chunks.append(self.embed_images(batch_images))
        return np.concatenate(chunks, axis=0)


_embedders: dict[tuple[str, str, int], CLIPEmbedder] = {}
_embedders_lock = threading.Lock()


def get_embedder(settings: Settings | None = None) -> CLIPEmbedder:
    """Return a process-wide cached embedder for the current settings."""
    settings = settings or get_settings()
    key = (settings.clip_model, settings.clip_device, settings.embed_batch_size)
    with _embedders_lock:
        embedder = _embedders.get(key)
        if embedder is None:
            embedder = CLIPEmbedder(
                model_name=settings.clip_model,
                device=settings.clip_device,
                batch_size=settings.embed_batch_size,
            )
            _embedders[key] = embedder
        return embedder
