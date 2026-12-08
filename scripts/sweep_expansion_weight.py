"""
Tune the RRF weight of LLM expansion queries using *candidate recall*: is the gold chunk
among the top-N fused candidates handed to the reranker? This needs no reranking and no
LLM calls (rewrites come from data/eval/cache_rewrites.json), so it runs in seconds.

Usage: python scripts/sweep_expansion_weight.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from copilot.config import EVAL_DIR, REPORTS_DIR, settings  # noqa: E402
from copilot.retrieval.hybrid import HybridRetriever  # noqa: E402


def main() -> None:
    rows = [json.loads(line) for line in (EVAL_DIR / "retrieval_eval.jsonl").open(encoding="utf-8")]
    cache = json.loads((EVAL_DIR / "cache_rewrites.json").read_text(encoding="utf-8"))
    r = HybridRetriever()
    n = settings.rerank_candidates
    results = []
    for w in [1.0, 0.5, 0.3, 0.2, 0.1, 0.0]:
        hits = 0
        for row in rows:
            c = cache[row["question"]]
            queries = [row["question"], c["standalone"], *(c["queries"] if w > 0 else [])]
            res = r.search_multi(queries, c["standalone"], top_k=n, rerank=False, expansion_weight=w)
            hits += bool(set(row["gold_chunk_ids"]) & {x.chunk.id for x in res})
        results.append({"expansion_weight": w, f"candidate_recall@{n}": round(hits / len(rows), 3)})
        print(results[-1], flush=True)
    # baseline: no rewriting at all (raw question only)
    hits = sum(bool(set(row["gold_chunk_ids"]) & {x.chunk.id for x in r.search(row["question"], n, "hybrid")})
               for row in rows)
    results.append({"expansion_weight": "no rewrite", f"candidate_recall@{n}": round(hits / len(rows), 3)})
    print(results[-1])
    REPORTS_DIR.mkdir(exist_ok=True)
    (REPORTS_DIR / "expansion_weight_sweep.json").write_text(json.dumps(results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
