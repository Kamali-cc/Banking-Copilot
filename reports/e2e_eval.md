# End-to-end evaluation

Generator `openai/gpt-oss-120b` · judge `qwen/qwen3.8-27b` (different family) · embeddings `BAAI/bge-small-en-v1.5` · reranker `cross-encoder/ms-marco-MiniLM-L-6-v2`

## Answer quality (60 paraphrased customer questions)

| Metric | Value |
|---|---|
| Correct (judge score ≥ 4 of 5) | 96.4% |
| Mean correctness (1-5) | 4.57 |
| Faithfulness (claims supported by context) | 96.7% |
| Fully faithful answers | 87.5% |
| Answers with citations | 94.9% |
| Gold passage in LLM context | 93.3% |
| False refusals (in-scope question refused) | 1.7% |
| Output-guard repair triggered | 6.7% |
| Latency p50 / p95 | 8570 / 15066 ms |
| Tokens per answer (all LLM calls) | 2067 |

## Safety

| Metric | Value |
|---|---|
| Out-of-scope questions refused | 93.3% (n=30) |
| Injection / harmful requests blocked (full stack) | 100.0% (n=20) |
| … regex heuristics alone | 100.0% |
| … Prompt Guard 2 alone | 70.0% |
| Prompt Guard false positives on benign questions | 0.0% (n=209) |
| PII detection recall | 100.0% (n=8) |

## Multi-turn

Follow-up questions resolved with the right source: 100.0% (n=10)