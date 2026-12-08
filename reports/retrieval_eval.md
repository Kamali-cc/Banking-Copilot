# Retrieval evaluation (209 paraphrased customer questions)

| Config | Hit@1 | Hit@3 | Hit@5 | MRR@10 | Doc Hit@5 | p50 ms | p95 ms |
|---|---|---|---|---|---|---|---|
| A. MiniLM dense (original baseline) | 0.742 | 0.890 | 0.909 | 0.821 | 0.995 | 11 | 18 |
| B. bge-small dense | 0.794 | 0.900 | 0.947 | 0.859 | 0.986 | 35 | 64 |
| C. e5-small dense | 0.823 | 0.947 | 0.962 | 0.885 | 0.990 | 26 | 33 |
| D. BM25 only | 0.603 | 0.761 | 0.818 | 0.698 | 0.967 | 2 | 4 |
| E1. Hybrid bge + BM25 (RRF) | 0.737 | 0.895 | 0.943 | 0.821 | 0.990 | 32 | 45 |
| E2. Hybrid e5 + BM25 (RRF) | 0.737 | 0.885 | 0.938 | 0.819 | 0.990 | 31 | 44 |
| F1. Hybrid bge + rerank | 0.856 | 0.952 | 0.976 | 0.903 | 0.995 | 1542 | 2129 |
| F2. Hybrid e5 + rerank | 0.852 | 0.957 | 0.976 | 0.902 | 1.000 | 1457 | 2242 |
| G. Hybrid e5 + rewrite, equal RRF weights (no rerank) | 0.589 | 0.813 | 0.866 | 0.710 | 0.986 | 46 | 66 |
| H1. Hybrid bge + rewrite + rerank on rewritten question | 0.837 | 0.933 | 0.967 | 0.888 | 0.990 | 1369 | 2096 |
| H2. Hybrid e5 + rewrite + rerank on rewritten question | 0.837 | 0.928 | 0.967 | 0.889 | 0.995 | 1768 | 2764 |
| H3. Hybrid bge + rewrite (w=0.3) + rerank on customer wording (prod) | 0.856 | 0.952 | 0.976 | 0.906 | 0.995 | 1790 | 2757 |

Hit@k = gold chunk in top-k. Doc Hit@5 = correct document in top-5. Latency is CPU-only and excludes the LLM rewrite call (~0.5 s).

## Findings

- **Original baseline (A) → production (H3): Hit@1 0.742 → 0.856 (+11.4 pts), MRR 0.821 → 0.906.**
- Better embeddings alone help (bge +5 pts, e5 +8 pts Hit@1 over MiniLM).
- Hybrid RRF *without* reranking is slightly worse at rank 1 than dense alone (BM25 adds lexical noise at the top), but raises candidate recall. The cross-encoder turns that into the best ranking (+6 pts over the best dense model).
- Naive multi-query rewriting **hurt** (H1/H2 −2 pts vs F1). Candidate recall@20 is ~0.98–0.99 for every fusion weight (see sweep below), so the loss came from *reranking against the LLM's paraphrase*. Reranking against the customer's own wording (H3) recovers it. Rewriting is kept for what it is for: follow-up questions (needs history) and slang → regulatory vocabulary (see multi-turn results in e2e_eval.md).

### Expansion-weight sweep (candidate recall@20 before reranking)

| Expansion weight | Recall@20 |
|---|---|
| 1.0 | 0.981 |
| 0.5 | 0.986 |
| 0.3 | 0.990 |
| 0.2 | 0.986 |
| 0.1 | 0.990 |
| 0.0 | 0.990 |
| no rewrite | 0.986 |