"""
STEP 5a - Retrieval evaluation (ablation study).

Compares the original project's retriever with each improvement, on the same
paraphrased questions:

  A  MiniLM dense only                (original project baseline)
  B  bge-small dense
  C  e5-small dense
  D  BM25 only
  E  Hybrid (bge + BM25, RRF)
  F  Hybrid + cross-encoder rerank
  G  Hybrid + rerank + LLM query rewriting/expansion  (production config)

Metrics: Hit@1/3/5 (= recall of the gold chunk in top-k), MRR@10, document-level
Hit@5, latency p50/p95. Writes reports/retrieval_eval.{json,md}.

Usage: python scripts/evaluate_retrieval.py [--limit N] [--skip-llm]
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from copilot.config import EVAL_DIR, REPORTS_DIR  # noqa: E402
from copilot.retrieval.hybrid import HybridRetriever, load_chunks  # noqa: E402

REWRITE_CACHE = EVAL_DIR / "cache_rewrites.json"


def metrics(ranked_ids: list[list[str]], ranked_titles: list[list[str]], rows: list[dict],
            latencies: list[float]) -> dict:
    hit = {1: 0, 3: 0, 5: 0}
    mrr = 0.0
    doc_hit5 = 0
    for ids, titles, row in zip(ranked_ids, ranked_titles, rows):
        gold = set(row["gold_chunk_ids"])
        rank = next((r for r, cid in enumerate(ids[:10], 1) if cid in gold), None)
        if rank:
            mrr += 1 / rank
            for k in hit:
                if rank <= k:
                    hit[k] += 1
        if row["gold_title"] in titles[:5]:
            doc_hit5 += 1
    n = len(rows)
    lat = sorted(latencies)
    return {
        "hit@1": round(hit[1] / n, 3), "hit@3": round(hit[3] / n, 3), "hit@5": round(hit[5] / n, 3),
        "mrr@10": round(mrr / n, 3), "doc_hit@5": round(doc_hit5 / n, 3),
        "latency_p50_ms": round(statistics.median(lat) * 1000),
        "latency_p95_ms": round(lat[int(0.95 * (len(lat) - 1))] * 1000),
    }


def run_config(name: str, search_fn, rows: list[dict]) -> dict:
    ids, titles, lat = [], [], []
    for row in rows:
        t0 = time.perf_counter()
        results = search_fn(row)
        lat.append(time.perf_counter() - t0)
        ids.append([r.chunk.id for r in results])
        titles.append([r.chunk.title for r in results])
    m = metrics(ids, titles, rows, lat)
    print(f"  {name:<48} {m}", flush=True)
    return {"config": name, **m}


def get_rewrites(rows: list[dict]) -> dict[str, dict]:
    from copilot.llm import get_llm
    from copilot.query_rewriter import rewrite_query

    try:
        cache = json.loads(REWRITE_CACHE.read_text(encoding="utf-8"))
    except (FileNotFoundError, json.JSONDecodeError):
        cache = {}

    def save() -> None:  # atomic write: a crash can never leave a truncated cache
        tmp = REWRITE_CACHE.with_suffix(".tmp")
        tmp.write_text(json.dumps(cache, indent=1, ensure_ascii=False), encoding="utf-8")
        tmp.replace(REWRITE_CACHE)

    llm = get_llm()
    todo = [r for r in rows if r["question"] not in cache]
    for i, row in enumerate(todo, 1):
        rq = rewrite_query(row["question"], None, llm)
        if rq.used_llm:  # don't cache a fallback caused by a transient API error
            cache[row["question"]] = {"standalone": rq.standalone_question, "queries": rq.search_queries,
                                      "used_llm": True}
        if i % 20 == 0:
            print(f"    rewrites {i}/{len(todo)}", flush=True)
            save()
    save()
    missing = [r["question"] for r in rows if r["question"] not in cache]
    for q in missing:  # still evaluate them, with the raw question only
        cache[q] = {"standalone": q, "queries": [], "used_llm": False}
    return cache


def main(limit: int | None, skip_llm: bool) -> None:
    rows = [json.loads(line) for line in (EVAL_DIR / "retrieval_eval.jsonl").open(encoding="utf-8")]
    rows = rows[:limit] if limit else rows
    print(f"{len(rows)} evaluation questions")
    chunks = load_chunks()

    minilm = HybridRetriever("sentence-transformers/all-MiniLM-L6-v2", chunks=chunks)
    bge = HybridRetriever("BAAI/bge-small-en-v1.5", chunks=chunks)
    e5 = HybridRetriever("intfloat/e5-small-v2", chunks=chunks)

    results = [
        run_config("A. MiniLM dense (original baseline)", lambda r: minilm.search(r["question"], 10, "dense"), rows),
        run_config("B. bge-small dense", lambda r: bge.search(r["question"], 10, "dense"), rows),
        run_config("C. e5-small dense", lambda r: e5.search(r["question"], 10, "dense"), rows),
        run_config("D. BM25 only", lambda r: e5.search(r["question"], 10, "bm25"), rows),
        run_config("E1. Hybrid bge + BM25 (RRF)", lambda r: bge.search(r["question"], 10, "hybrid"), rows),
        run_config("E2. Hybrid e5 + BM25 (RRF)", lambda r: e5.search(r["question"], 10, "hybrid"), rows),
        run_config("F1. Hybrid bge + rerank", lambda r: bge.search(r["question"], 10, "hybrid_rerank"), rows),
        run_config("F2. Hybrid e5 + rerank", lambda r: e5.search(r["question"], 10, "hybrid_rerank"), rows),
    ]
    if not skip_llm:
        print("  computing LLM rewrites (cached in data/eval/cache_rewrites.json) ...")
        rw = get_rewrites(rows)

        def with_rewrite(retriever, row: dict, rerank: bool, weight: float, rerank_on_original: bool):
            c = rw[row["question"]]
            queries = [row["question"], c["standalone"], *c["queries"]]
            rq = row["question"] if rerank_on_original else c["standalone"]
            return retriever.search_multi(queries, rq, top_k=10, rerank=rerank, expansion_weight=weight)

        results.append(run_config("G. Hybrid e5 + rewrite, equal RRF weights (no rerank)",
                                  lambda r: with_rewrite(e5, r, False, 1.0, False), rows))
        results.append(run_config("H1. Hybrid bge + rewrite + rerank on rewritten question",
                                  lambda r: with_rewrite(bge, r, True, 1.0, False), rows))
        results.append(run_config("H2. Hybrid e5 + rewrite + rerank on rewritten question",
                                  lambda r: with_rewrite(e5, r, True, 1.0, False), rows))
        results.append(run_config("H3. Hybrid bge + rewrite (w=0.3) + rerank on customer wording (prod)",
                                  lambda r: with_rewrite(bge, r, True, 0.3, True), rows))

    REPORTS_DIR.mkdir(exist_ok=True)
    (REPORTS_DIR / "retrieval_eval.json").write_text(json.dumps({"n": len(rows), "results": results}, indent=2), encoding="utf-8")
    lines = [f"# Retrieval evaluation ({len(rows)} paraphrased customer questions)\n",
             "| Config | Hit@1 | Hit@3 | Hit@5 | MRR@10 | Doc Hit@5 | p50 ms | p95 ms |",
             "|---|---|---|---|---|---|---|---|"]
    for r in results:
        lines.append(f"| {r['config']} | {r['hit@1']:.3f} | {r['hit@3']:.3f} | {r['hit@5']:.3f} | {r['mrr@10']:.3f} "
                     f"| {r['doc_hit@5']:.3f} | {r['latency_p50_ms']} | {r['latency_p95_ms']} |")
    lines.append("\nLatency for G/H excludes the LLM rewrite call (~0.5 s, measured separately in the "
                 "end-to-end evaluation).")
    (REPORTS_DIR / "retrieval_eval.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--skip-llm", action="store_true")
    a = parser.parse_args()
    main(a.limit, a.skip_llm)
