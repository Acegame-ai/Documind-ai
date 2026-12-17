"""Generate ChromaDB-compatible embeddings for document text."""

from functools import lru_cache
from threading import Lock
from typing import Sequence

import numpy as np
from sentence_transformers import SentenceTransformer


DEFAULT_MODEL_NAME = "all-MiniLM-L6-v2"
DEFAULT_BATCH_SIZE = 32

_MODEL_LOCK = Lock()


class EmbeddingGenerationError(RuntimeError):
    """Raised when a model returns embeddings in an unusable format."""


@lru_cache(maxsize=1)
def _load_model(model_name: str) -> SentenceTransformer:
    return SentenceTransformer(model_name)


def _get_model(model_name: str) -> SentenceTransformer:
    with _MODEL_LOCK:
        return _load_model(model_name)


def generate_embeddings(
    texts: Sequence[str],
    batch_size: int = DEFAULT_BATCH_SIZE,
    model_name: str = DEFAULT_MODEL_NAME,
) -> list[list[float]]:
    """Encode text strings in batches and return plain float lists.

    Pass chunk text as ``[chunk.text for chunk in chunks]``. The model is loaded
    lazily and cached, while ``batch_size`` controls encoding memory use.
    """
    if isinstance(texts, (str, bytes)) or not isinstance(texts, Sequence):
        raise TypeError("texts must be a sequence of strings.")
    if not isinstance(batch_size, int) or isinstance(batch_size, bool):
        raise TypeError("batch_size must be an integer.")
    if batch_size <= 0:
        raise ValueError("batch_size must be greater than zero.")
    if not isinstance(model_name, str):
        raise TypeError("model_name must be a string.")
    if not model_name.strip():
        raise ValueError("model_name must not be empty.")

    for index, text in enumerate(texts):
        if not isinstance(text, str):
            raise TypeError(f"texts[{index}] must be a string.")
        if not text.strip():
            raise ValueError(f"texts[{index}] must not be empty.")

    if not texts:
        return []

    model = _get_model(model_name)
    encoded = model.encode(
        list(texts),
        batch_size=batch_size,
        show_progress_bar=False,
        convert_to_numpy=True,
    )

    try:
        embeddings = np.asarray(encoded, dtype=np.float32)
    except (TypeError, ValueError) as error:
        raise EmbeddingGenerationError(
            "The embedding model returned non-numeric values."
        ) from error

    if embeddings.ndim != 2 or embeddings.shape[0] != len(texts):
        raise EmbeddingGenerationError(
            "The embedding model returned an unexpected number or shape of vectors."
        )
    if embeddings.shape[1] == 0:
        raise EmbeddingGenerationError("The embedding model returned empty vectors.")
    if not np.isfinite(embeddings).all():
        raise EmbeddingGenerationError(
            "The embedding model returned non-finite values."
        )

    return embeddings.tolist()
