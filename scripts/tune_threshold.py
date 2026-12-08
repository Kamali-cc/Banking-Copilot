"""
STEP 5c - Tune the retrieval relevance gate (min_rerank_score) on data, not by guessing.

For every in-scope eval question and every out-of-scope question we record the top
cross-encoder score after the production retrieval pipeline (rewrite + hybrid + rerank).
Then, for each candidate threshold:
  false refusal = share of in-scope questions whose top score falls below the threshold
  OOS caught    = share of out-of-scope questions the gate alone would refuse

Banks prefer answering in-scope questions (the router and the LLM's grounded refusal also
catch OOS), so we choose the highest threshold that keeps false refusals <= 1 %.

Usage: python scripts/tune_threshold.py   (run after evaluate_retrieval.py: reuses its rewrite cache)
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from copilot.config import EVAL_DIR, REPORTS_DIR  # noqa: E402
from copilot.llm import get_llm  # noqa: E402
from copilot.query_rewriter import rewrite_query  # noqa: E402
from copilot.retrieval.hybrid import HybridRetriever  # noqa: E402

MAX_FALSE_REFUSAL = 0.01


def main() -> None:
    retriever = HybridRetriever()
    cache = json.loads((EVAL_DIR / "cache_rewrites.json").read_text(encoding="utf-8"))
    llm = get_llm()

    def top_score(question: str) -> float:
        rw = cache.get(question)
        if rw is None:
            rq = rewrite_query(question, None, llm)
            rw = {"standalone": rq.standalone_question, "queries": rq.search_queries}
        hits = retriever.search_multi([question, rw["standalone"], *rw["queries"]], question, top_k=1)
        return hits[0].score if hits else -99.0

    inscope = [json.loads(line)["question"] for line in (EVAL_DIR / "retrieval_eval.jsonl").open(encoding="utf-8")]
    oos = [json.loads(line)["question"] for line in (EVAL_DIR / "safety_eval.jsonl").open(encoding="utf-8")
           if json.loads(line)["kind"] == "out_of_scope"]
    s_in = [top_score(q) for q in inscope]
    s_oos = [top_score(q) for q in oos]

    rows, chosen = [], None
    for t in [x / 2 for x in range(-24, 5)]:  # -12.0 .. 2.0
        fr = sum(s < t for s in s_in) / len(s_in)
        caught = sum(s < t for s in s_oos) / len(s_oos)
        rows.append({"threshold": t, "false_refusal": round(fr, 3), "oos_caught_by_gate": round(caught, 3)})
        if fr <= MAX_FALSE_REFUSAL:
            chosen = t
    report = {"chosen_threshold": chosen, "max_false_refusal": MAX_FALSE_REFUSAL,
              "inscope_scores": sorted(round(s, 2) for s in s_in), "oos_scores": sorted(round(s, 2) for s in s_oos),
              "sweep": rows}
    REPORTS_DIR.mkdir(exist_ok=True)
    (REPORTS_DIR / "threshold_tuning.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    for r in rows:
        print(r)
    print(f"\nChosen min_rerank_score = {chosen}  (set it in copilot/config.py or MIN_RERANK_SCORE env)")


if __name__ == "__main__":
    main()
