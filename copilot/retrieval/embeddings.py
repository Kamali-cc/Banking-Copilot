"""Sentence-embedding wrapper that applies each model family's query/passage
instruction prefixes (getting these wrong silently costs several points of recall)."""

from __future__ import annotations

from functools import lru_cache

import numpy as np

QUERY_PREFIX = {
    "bge": "Represent this sentence for searching relevant passages: ",
    "e5": "query: ",
}
PASSAGE_PREFIX = {"e5": "passage: "}


def _family(model_name: str) -> str:
    name = model_name.lower()
    if "bge" in name:
        return "bge"
    if "e5" in name:
        return "e5"
    return "plain"


@lru_cache(maxsize=4)
def _load(model_name: str):
    from sentence_transformers import SentenceTransformer
    return SentenceTransformer(model_name, device="cpu")


class Embedder:
    def __init__(self, model_name: str):
        self.model_name = model_name
        self.family = _family(model_name)
        self.model = _load(model_name)

    @property
    def dim(self) -> int:
        return self.model.get_sentence_embedding_dimension()

    def embed_passages(self, texts: list[str], batch_size: int = 64) -> np.ndarray:
        prefix = PASSAGE_PREFIX.get(self.family, "")
        vecs = self.model.encode([prefix + t for t in texts], batch_size=batch_size,
                                 normalize_embeddings=True, show_progress_bar=len(texts) > 500)
        return np.asarray(vecs, dtype="float32")

    def embed_queries(self, texts: list[str]) -> np.ndarray:
        prefix = QUERY_PREFIX.get(self.family, "")
        vecs = self.model.encode([prefix + t for t in texts], normalize_embeddings=True)
        return np.asarray(vecs, dtype="float32")
