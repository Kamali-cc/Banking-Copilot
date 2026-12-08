"""
Hybrid retrieval pipeline

    query ──► dense (FAISS, cosine) top-30 ─┐
          └─► BM25 top-30 ──────────────────┴─► Reciprocal Rank Fusion ─► cross-encoder rerank ─► top-5

* RRF fuses rankings without having to calibrate BM25 scores against cosine
  similarities (they live on different scales).
* The cross-encoder reads (query, passage) jointly, so it is far more precise
  than bi-encoder similarity; its score also drives the "I don't know" guardrail.

`mode` lets the evaluation script compare: bm25 | dense | hybrid | hybrid_rerank.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path


from copilot.config import CHUNKS_PATH, INDEX_DIR, settings
from copilot.ingestion.schema import Chunk
from copilot.retrieval.bm25 import BM25Index
from copilot.retrieval.embeddings import Embedder


@dataclass
class RetrievedChunk:
    chunk: Chunk
    score: float                       # final score used for ranking
    scores: dict = field(default_factory=dict)


def model_slug(model_name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "_", model_name).strip("_").lower()


def load_chunks(path: Path = CHUNKS_PATH) -> list[Chunk]:
    with path.open(encoding="utf-8") as fh:
        return [Chunk.from_dict(json.loads(line)) for line in fh]


def build_dense_index(chunks: list[Chunk], model_name: str) -> Path:
    import faiss

    embedder = Embedder(model_name)
    vecs = embedder.embed_passages([c.embed_text for c in chunks])
    index = faiss.IndexFlatIP(vecs.shape[1])  # inner product on unit vectors == cosine
    index.add(vecs)
    out = INDEX_DIR / model_slug(model_name)
    out.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(out / "faiss.index"))
    (out / "chunk_ids.json").write_text(json.dumps([c.id for c in chunks]), encoding="utf-8")
    (out / "meta.json").write_text(json.dumps({
        "model": model_name, "dim": int(vecs.shape[1]), "count": len(chunks),
        "built_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }, indent=2), encoding="utf-8")
    return out


@lru_cache(maxsize=2)
def _load_cross_encoder(name: str):
    from sentence_transformers import CrossEncoder
    return CrossEncoder(name, device="cpu", max_length=512)


class HybridRetriever:
    def __init__(self, embedding_model: str | None = None, reranker_model: str | None = None,
                 chunks: list[Chunk] | None = None):
        import faiss

        self.embedding_model = embedding_model or settings.embedding_model
        self.reranker_model = reranker_model or settings.reranker_model
        self.chunks = chunks if chunks is not None else load_chunks()
        index_dir = INDEX_DIR / model_slug(self.embedding_model)
        if not (index_dir / "faiss.index").exists():
            raise FileNotFoundError(f"No index for {self.embedding_model}. Run: python scripts/build_index.py")
        ids = json.loads((index_dir / "chunk_ids.json").read_text(encoding="utf-8"))
        if ids != [c.id for c in self.chunks]:
            raise RuntimeError("Index is stale (chunks.jsonl changed). Re-run scripts/build_index.py")
        self.index = faiss.read_index(str(index_dir / "faiss.index"))
        self.embedder = Embedder(self.embedding_model)
        self.bm25 = BM25Index([c.embed_text for c in self.chunks])
        self._reranker = None

    @property
    def reranker(self):
        if self._reranker is None:
            self._reranker = _load_cross_encoder(self.reranker_model)
        return self._reranker

    # -- individual retrievers ---------------------------------------------
    def dense_search(self, query: str, k: int) -> list[tuple[int, float]]:
        qv = self.embedder.embed_queries([query])
        scores, idx = self.index.search(qv, k)
        return [(int(i), float(s)) for i, s in zip(idx[0], scores[0]) if i >= 0]

    def sparse_search(self, query: str, k: int) -> list[tuple[int, float]]:
        return self.bm25.search(query, k)

    @staticmethod
    def rrf(rankings: list[list[tuple[int, float]]], k: int,
            weights: list[float] | None = None) -> list[tuple[int, float]]:
        """(Weighted) Reciprocal Rank Fusion: score(d) = sum_i w_i / (k + rank_i(d))."""
        weights = weights or [1.0] * len(rankings)
        fused: dict[int, float] = {}
        for ranking, w in zip(rankings, weights):
            for rank, (doc, _score) in enumerate(ranking):
                fused[doc] = fused.get(doc, 0.0) + w / (k + rank + 1)
        return sorted(fused.items(), key=lambda kv: -kv[1])

    def rerank(self, query: str, candidates: list[int]) -> list[tuple[int, float]]:
        if not candidates:
            return []
        pairs = [(query, self.chunks[i].embed_text) for i in candidates]
        scores = self.reranker.predict(pairs, batch_size=32, show_progress_bar=False)
        return sorted(zip(candidates, map(float, scores)), key=lambda kv: -kv[1])

    # -- main entry point ----------------------------------------------------
    def search(self, query: str, top_k: int | None = None, mode: str = "hybrid_rerank",
               categories: list[str] | None = None) -> list[RetrievedChunk]:
        top_k = top_k or settings.final_top_k
        dense = self.dense_search(query, settings.dense_top_k) if mode != "bm25" else []
        sparse = self.sparse_search(query, settings.sparse_top_k) if mode != "dense" else []

        if mode == "dense":
            ranked = dense
        elif mode == "bm25":
            ranked = sparse
        else:
            ranked = self.rrf([dense, sparse], settings.rrf_k)

        if categories:  # metadata filter, e.g. only "Cards & ATMs"
            ranked = [(i, s) for i, s in ranked if self.chunks[i].category in categories]

        dense_map, sparse_map = dict(dense), dict(sparse)
        fused_map = dict(ranked)
        if mode == "hybrid_rerank":
            candidates = [i for i, _ in ranked[: settings.rerank_candidates]]
            ranked = self.rerank(query, candidates)

        results = []
        for i, score in ranked[:top_k]:
            results.append(RetrievedChunk(
                chunk=self.chunks[i], score=score,
                scores={"dense": dense_map.get(i), "bm25": sparse_map.get(i),
                        "fused": fused_map.get(i), "rerank": score if mode == "hybrid_rerank" else None}))
        return results


    def search_multi(self, queries: list[str], rerank_query: str, top_k: int | None = None,
                     rerank: bool = True, n_primary: int = 2,
                     expansion_weight: float | None = None) -> list[RetrievedChunk]:
        """Multi-query retrieval: every query variant contributes a dense and a BM25
        ranking; all rankings are fused with *weighted* RRF; the cross-encoder then scores
        the fused candidates against the (rewritten) standalone question.

        The first `n_primary` queries (the customer's own words and the standalone
        rewrite) get weight 1. LLM expansion queries get `expansion_weight`: they add
        candidates the customer's wording would miss, without outvoting it (measured in
        reports/retrieval_eval.md)."""
        top_k = top_k or settings.final_top_k
        w_exp = settings.expansion_weight if expansion_weight is None else expansion_weight
        weighted: dict[str, float] = {}
        for pos, q in enumerate(q for q in queries if q and q.strip()):
            weighted[q] = max(weighted.get(q, 0.0), 1.0 if pos < n_primary else w_exp)
        queries, q_weights = list(weighted), list(weighted.values())
        qvecs = self.embedder.embed_queries(queries)
        scores, idx = self.index.search(qvecs, settings.dense_top_k)
        rankings: list[list[tuple[int, float]]] = []
        weights: list[float] = []
        dense_best: dict[int, float] = {}
        for row_idx, row_scores, w in zip(idx, scores, q_weights):
            ranking = [(int(i), float(s)) for i, s in zip(row_idx, row_scores) if i >= 0]
            rankings.append(ranking)
            weights.append(w)
            for i, s in ranking:
                dense_best[i] = max(s, dense_best.get(i, -1.0))
        for q, w in zip(queries, q_weights):
            rankings.append(self.sparse_search(q, settings.sparse_top_k))
            weights.append(w)
        fused = self.rrf(rankings, settings.rrf_k, weights)
        fused_map = dict(fused)
        if rerank:
            candidates = [i for i, _ in fused[: settings.rerank_candidates]]
            ranked = self.rerank(rerank_query, candidates)
        else:
            ranked = fused
        return [RetrievedChunk(chunk=self.chunks[i], score=s,
                               scores={"dense": dense_best.get(i), "fused": fused_map.get(i),
                                       "rerank": s if rerank else None})
                for i, s in ranked[:top_k]]
