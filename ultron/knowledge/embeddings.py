"""Meaning-based ("semantic") search vectors, computed locally with a small model2vec model.

Free and private: the model runs on this machine and no text is sent anywhere. The model is
downloaded from Hugging Face once (tens of MB) and cached in ~/.cache/huggingface.

Settings (environment variables):
  ULTRON_SEMANTIC      on (default) / off. Off means keyword search only.
  ULTRON_EMBED_MODEL   model2vec model name (default below).
"""

from __future__ import annotations

import logging
import os
import threading

import numpy as np

log = logging.getLogger("ultron.knowledge")

# ~30 MB. Tested against potion-retrieval-32M on the Infinity SOP: equal or better, and smaller.
DEFAULT_MODEL = "minishlab/potion-base-8M"


class Embedder:
    """Turns text into unit-length vectors. Loads the model on first use."""

    def __init__(self, model_name: str = DEFAULT_MODEL):
        self.name = model_name
        self._model = None
        self._lock = threading.Lock()

    def _load(self):
        with self._lock:
            if self._model is None:
                from model2vec import StaticModel

                log.info("loading embedding model %s", self.name)
                self._model = StaticModel.from_pretrained(self.name)
        return self._model

    def encode(self, texts: list[str]) -> np.ndarray:
        vecs = np.asarray(self._load().encode(texts), dtype=np.float32)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        return vecs / np.where(norms == 0, 1, norms)


_default: Embedder | None = None
_default_lock = threading.Lock()


def default_embedder() -> Embedder | None:
    """The shared embedder (the model is loaded once per process), or None if semantic search is off."""
    global _default
    if os.environ.get("ULTRON_SEMANTIC", "on").strip().lower() in {"0", "off", "false", "no"}:
        return None
    try:
        import model2vec  # noqa: F401
    except ImportError:
        log.warning("model2vec not installed: using keyword search only (pip install model2vec)")
        return None
    with _default_lock:
        name = os.environ.get("ULTRON_EMBED_MODEL", DEFAULT_MODEL)
        if _default is None or _default.name != name:
            _default = Embedder(name)
        return _default


def to_blob(vec: np.ndarray) -> bytes:
    return np.asarray(vec, dtype=np.float32).tobytes()


def from_blob(blob: bytes) -> np.ndarray:
    return np.frombuffer(blob, dtype=np.float32)
