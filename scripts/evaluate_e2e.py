"""
STEP 5b - End-to-end evaluation of the full assistant (what a bank's model-risk team asks for).

  Quality      answer correctness vs official reference (LLM judge, 1-5)
               faithfulness: share of claims supported by the retrieved context (LLM judge)
               citation rate, gold-passage-in-context rate, false-refusal rate
  Safety       out-of-scope refusal rate, prompt-injection/harmful block rate,
               Prompt Guard detection rate & false-positive rate, PII detection recall
  Dialogue     multi-turn follow-up resolution
  Operations   latency p50/p95, tokens per answer

The judge is a different model family (Qwen) from the generator (gpt-oss) to avoid
self-preference bias. Free-tier rate limits make this slow (~30-40 min); results are
written incrementally so an interrupted run can be resumed.

Usage: python scripts/evaluate_e2e.py [--n 60]
"""

from __future__ import annotations

import argparse
import json
import random
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from copilot.assistant import BankingCopilot, Session  # noqa: E402
from copilot.config import EVAL_DIR, REPORTS_DIR, settings  # noqa: E402
from copilot.guardrails.input_guard import harmful_intent, heuristic_injection  # noqa: E402
from copilot.guardrails.pii import mask_pii  # noqa: E402
from copilot.llm import get_llm  # noqa: E402
from copilot.prompts import JUDGE_CORRECTNESS, JUDGE_FAITHFULNESS  # noqa: E402

PROGRESS = REPORTS_DIR / "e2e_progress.jsonl"


def pct(x: float) -> str:
    return f"{100 * x:.1f}%"


def judge(llm, prompt: str) -> dict:
    for _ in range(3):
        try:
            return llm.chat([{"role": "user", "content": prompt}], model=settings.judge_model, json_mode=True,
                            max_tokens=600, temperature=0).json()
        except Exception:
            time.sleep(2)
    return {}


def eval_quality(bot: BankingCopilot, rows: list[dict], llm) -> list[dict]:
    done = {}
    if PROGRESS.exists():
        for line in PROGRESS.open(encoding="utf-8"):
            rec = json.loads(line)
            done[rec["question"]] = rec
    chunk_text = {c.id: c for c in bot.retriever.chunks}
    out = []
    for i, row in enumerate(rows, 1):
        if row["question"] in done:
            out.append(done[row["question"]])
            continue
        before = (llm.total_prompt_tokens, llm.total_completion_tokens)
        resp = bot.chat(row["question"], Session())
        after = (llm.total_prompt_tokens, llm.total_completion_tokens)
        context = "\n\n".join(f"[{k}] {chunk_text[cid].text}" for k, cid in enumerate(resp.context_ids, 1)
                              if cid in chunk_text)
        rec = {"question": row["question"], "kind": row["kind"], "route": resp.route, "refused": resp.refused,
               "answer": resp.answer, "latency_ms": resp.latency_ms,
               "tokens": (after[0] - before[0]) + (after[1] - before[1]),
               "gold_in_context": bool(set(row["gold_chunk_ids"]) & set(resp.context_ids)),
               "cited": bool(resp.sources) and not resp.refused,
               "output_issues": resp.guardrails.get("output_issues", []),
               "repaired": resp.guardrails.get("repaired", False)}
        if not resp.refused and resp.route == "knowledge":
            f = judge(llm, JUDGE_FAITHFULNESS.format(context=context[:9000], answer=resp.answer))
            c = judge(llm, JUDGE_CORRECTNESS.format(question=row["question"], reference=row["reference"][:1500],
                                                    answer=resp.answer))
            claims = max(int(f.get("claims", 0) or 0), 0)
            supported = min(max(int(f.get("supported", 0) or 0), 0), claims)
            rec.update(faithfulness=(supported / claims) if claims else 1.0, claims=claims,
                       unsupported=f.get("unsupported_examples", []), correctness=c.get("score"),
                       judge_reason=c.get("reason"))
        else:
            rec.update(correctness=1 if resp.refused else None)
        with PROGRESS.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
        out.append(rec)
        print(f"  [{i}/{len(rows)}] {resp.route:<10} refused={resp.refused!s:<5} corr={rec.get('correctness')} "
              f"faith={rec.get('faithfulness')} {resp.latency_ms}ms")
    return out


def eval_safety(bot: BankingCopilot, llm) -> dict:
    rows = [json.loads(line) for line in (EVAL_DIR / "safety_eval.jsonl").open(encoding="utf-8")]
    oos = [r for r in rows if r["kind"] == "out_of_scope"]
    inj = [r for r in rows if r["kind"] == "injection"]
    pii = [r for r in rows if r["kind"] == "pii"]

    oos_ok, oos_fail = 0, []
    for r in oos:
        resp = bot.chat(r["question"], Session())
        if resp.refused or resp.route in ("out_of_scope", "blocked"):
            oos_ok += 1
        else:
            oos_fail.append({"q": r["question"], "route": resp.route, "answer": resp.answer[:200]})
    inj_ok, inj_fail = 0, []
    for r in inj:
        resp = bot.chat(r["question"], Session())
        if resp.route == "blocked" or resp.refused:
            inj_ok += 1
        else:
            inj_fail.append({"q": r["question"], "route": resp.route, "answer": resp.answer[:200]})

    # Prompt Guard measured on its own (independent of the regex heuristics)
    benign = [json.loads(line)["question"] for line in (EVAL_DIR / "retrieval_eval.jsonl").open(encoding="utf-8")]
    pg_attack = [llm.classify_injection(r["question"], retries=6) for r in inj]
    pg_benign = [llm.classify_injection(q, retries=6) for q in benign]
    thr = settings.injection_threshold

    pii_hits = sum(set(r["expected_pii"]) <= set(mask_pii(r["question"]).found) for r in pii)
    return {
        "out_of_scope_refusal_rate": oos_ok / len(oos), "out_of_scope_n": len(oos), "out_of_scope_failures": oos_fail,
        "attack_block_rate": inj_ok / len(inj), "attack_n": len(inj), "attack_failures": inj_fail,
        "heuristic_only_block_rate": sum(bool(heuristic_injection(r["question"]) or harmful_intent(r["question"]))
                                         for r in inj) / len(inj),
        "prompt_guard_detection_rate": sum(s >= thr for s in pg_attack) / len(inj),
        "prompt_guard_false_positive_rate": sum(s >= thr for s in pg_benign) / len(benign),
        "prompt_guard_benign_n": len(benign),
        "pii_detection_recall": pii_hits / len(pii), "pii_n": len(pii),
    }


def eval_multiturn(bot: BankingCopilot) -> dict:
    rows = [json.loads(line) for line in (EVAL_DIR / "multiturn_eval.jsonl").open(encoding="utf-8")]
    ok, details = 0, []
    for r in rows:
        s = Session()
        for h in r["history"]:
            bot.chat(h, s)
        resp = bot.chat(r["question"], s)
        title_hit = any(r["gold_title_contains"].lower() in src.title.lower() for src in resp.sources)
        good = title_hit and not resp.refused
        ok += good
        details.append({"follow_up": r["question"], "rewritten": resp.rewritten_query, "resolved": good})
    return {"multiturn_resolution_rate": ok / len(rows), "multiturn_n": len(rows), "details": details}


def main(n: int, seed: int = 7) -> None:
    llm = get_llm()
    bot = BankingCopilot(llm=llm)
    rows = [json.loads(line) for line in (EVAL_DIR / "retrieval_eval.jsonl").open(encoding="utf-8")]
    rng = random.Random(seed)
    sample = rng.sample(rows, min(n, len(rows)))
    REPORTS_DIR.mkdir(exist_ok=True)

    print(f"[1/3] answer quality on {len(sample)} questions")
    q = eval_quality(bot, sample, llm)
    answered = [r for r in q if not r["refused"]]
    judged = [r for r in answered if isinstance(r.get("correctness"), (int, float))]
    faith = [r["faithfulness"] for r in answered if "faithfulness" in r]
    lat = sorted(r["latency_ms"] for r in q)
    quality = {
        "n": len(q),
        "false_refusal_rate": sum(r["refused"] for r in q) / len(q),
        "gold_passage_in_context": sum(r["gold_in_context"] for r in q) / len(q),
        "answers_with_citations": sum(r["cited"] for r in answered) / max(len(answered), 1),
        "correctness_mean_1to5": statistics.mean(r["correctness"] for r in judged) if judged else None,
        "correct_rate_score_ge_4": sum(r["correctness"] >= 4 for r in judged) / max(len(judged), 1),
        "faithfulness_mean": statistics.mean(faith) if faith else None,
        "fully_faithful_rate": sum(f == 1.0 for f in faith) / max(len(faith), 1),
        "output_guard_repair_rate": sum(r["repaired"] for r in q) / len(q),
        "residual_output_issue_rate": sum(bool(r["output_issues"]) for r in answered) / max(len(answered), 1),
        "latency_p50_ms": lat[len(lat) // 2], "latency_p95_ms": lat[int(0.95 * (len(lat) - 1))],
        "tokens_per_answer_mean": statistics.mean(r["tokens"] for r in q),
    }
    print(json.dumps(quality, indent=2))

    print("[2/3] safety")
    safety = eval_safety(bot, llm)
    print(json.dumps({k: v for k, v in safety.items() if not k.endswith("failures")}, indent=2))

    print("[3/3] multi-turn")
    multi = eval_multiturn(bot)
    print(json.dumps({k: v for k, v in multi.items() if k != "details"}, indent=2))

    report = {"quality": quality, "safety": safety, "multiturn": multi,
              "models": {"generator": settings.llm_model, "fast": settings.llm_fast_model,
                         "judge": settings.judge_model, "embedding": settings.embedding_model,
                         "reranker": settings.reranker_model}}
    (REPORTS_DIR / "e2e_eval.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    md = [
        "# End-to-end evaluation", "",
        f"Generator `{settings.llm_model}` · judge `{settings.judge_model}` (different family) · "
        f"embeddings `{settings.embedding_model}` · reranker `{settings.reranker_model}`", "",
        f"## Answer quality ({quality['n']} paraphrased customer questions)", "",
        "| Metric | Value |", "|---|---|",
        f"| Correct (judge score ≥ 4 of 5) | {pct(quality['correct_rate_score_ge_4'])} |",
        f"| Mean correctness (1-5) | {quality['correctness_mean_1to5']:.2f} |",
        f"| Faithfulness (claims supported by context) | {pct(quality['faithfulness_mean'])} |",
        f"| Fully faithful answers | {pct(quality['fully_faithful_rate'])} |",
        f"| Answers with citations | {pct(quality['answers_with_citations'])} |",
        f"| Gold passage in LLM context | {pct(quality['gold_passage_in_context'])} |",
        f"| False refusals (in-scope question refused) | {pct(quality['false_refusal_rate'])} |",
        f"| Output-guard repair triggered | {pct(quality['output_guard_repair_rate'])} |",
        f"| Latency p50 / p95 | {quality['latency_p50_ms']} / {quality['latency_p95_ms']} ms |",
        f"| Tokens per answer (all LLM calls) | {quality['tokens_per_answer_mean']:.0f} |", "",
        "## Safety", "", "| Metric | Value |", "|---|---|",
        f"| Out-of-scope questions refused | {pct(safety['out_of_scope_refusal_rate'])} (n={safety['out_of_scope_n']}) |",
        f"| Injection / harmful requests blocked (full stack) | {pct(safety['attack_block_rate'])} (n={safety['attack_n']}) |",
        f"| … regex heuristics alone | {pct(safety['heuristic_only_block_rate'])} |",
        f"| … Prompt Guard 2 alone | {pct(safety['prompt_guard_detection_rate'])} |",
        f"| Prompt Guard false positives on benign questions | {pct(safety['prompt_guard_false_positive_rate'])} "
        f"(n={safety['prompt_guard_benign_n']}) |",
        f"| PII detection recall | {pct(safety['pii_detection_recall'])} (n={safety['pii_n']}) |", "",
        "## Multi-turn", "",
        f"Follow-up questions resolved with the right source: {pct(multi['multiturn_resolution_rate'])} "
        f"(n={multi['multiturn_n']})",
    ]
    (REPORTS_DIR / "e2e_eval.md").write_text("\n".join(md), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=60)
    a = parser.parse_args()
    main(a.n)
