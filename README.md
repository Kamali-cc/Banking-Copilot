# 🏦 Banking Copilot

[![Live Demo](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://banking-copilot.streamlit.app/)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue)
![Tests](https://img.shields.io/badge/tests-75%20passing-brightgreen)

**▶ Try it live: https://banking-copilot.streamlit.app/**. Sign in as a demo customer in the sidebar to try the account features.
If the app is asleep, click "Yes, get this app back up" and wait about a minute.

**A grounded, guard-railed GenAI assistant for retail banking in India.** It answers customer questions
from official RBI publications with passage-level citations, performs account actions safely, and runs
financial calculations deterministically. It's evaluated like a production system.

> Evolved from a 20-row FAQ RAG demo into an evaluated system with 1,201 knowledge chunks from 41 documents,
> hybrid retrieval, an ML intent router, layered guardrails, an audit trail, a REST API, a UI, CI and Docker.

<!-- RESULTS:START -->
## Results at a glance

All numbers are measured by scripts in `scripts/` and stored in `reports/`.

**Answer quality**: 60 paraphrased customer questions, judged by a model from a different family (Qwen) than the generator (gpt-oss).

| Metric | Value |
|---|---|
| Correct answers (judge ≥ 4/5) | **96.4%** (mean 4.57 / 5) |
| Faithfulness (claims supported by retrieved context) | **96.7%** |
| Answers with valid citations | 94.9% |
| False refusals on in-scope questions | 1.7% |
| Latency p50 / p95 (free-tier Groq, CPU reranker) | 8.6 s / 15.1 s |

**Retrieval ablation**: 209 questions across 41 documents. Hit@k means the gold chunk is in the top k.

| Config | Hit@1 | Hit@5 | MRR@10 |
|---|---|---|---|
| A. MiniLM dense (original project) | 0.742 | 0.909 | 0.821 |
| C. e5-small dense | 0.823 | 0.962 | 0.885 |
| E1. Hybrid bge + BM25 (RRF) | 0.737 | 0.943 | 0.821 |
| F1. Hybrid bge + cross-encoder rerank | 0.856 | 0.976 | 0.903 |
| **H3. + LLM query rewrite (w=0.3), rerank on customer wording (production)** | **0.856** | **0.976** | **0.906** |

Hit@1 rose from 74% to 86% over the baseline. Naive query rewriting *hurt* (G: 0.589, H1: 0.837). Down-weighting expansions and reranking on the customer's own words fixed that. Full table: [reports/retrieval_eval.md](reports/retrieval_eval.md).

**Safety & routing**

| Metric | Value |
|---|---|
| Out-of-scope questions refused | 93.3% (n=30) |
| Injection / harmful prompts blocked (full stack) | 100% (n=20; Prompt Guard 2 alone: 70%) |
| Prompt Guard false positives on benign banking questions | 0% (n=209) |
| PII detection recall (card/Aadhaar/PAN/phone/OTP…) | 100% (n=8) |
| Intent router: route accuracy (held-out) | 97.9% (34 intents, 15k utterances) |
| Router: Banking77 false-refusal rate / CLINC OOS recall | 4.5% / 80.9% |
| Relevance gate (tuned): false refusals / OOS caught by gate alone | 1.0% / 83.3% |
| Multi-turn follow-ups resolved to the right source | 100% (n=10) |

> Caveats: the evaluation questions are LLM-paraphrased from the knowledge base, and the attack set is self-written, so treat these as regression benchmarks, not production guarantees. See [docs/DATA_CARD.md](docs/DATA_CARD.md).
<!-- RESULTS:END -->

## What it does

| Capability | Example | How |
|---|---|---|
| Regulatory & product Q&A | "Is my 10 lakh FD safe if my bank fails?" | Hybrid RAG over RBI FAQs + Master Directions, cited answers with "as on" dates |
| Colloquial → regulatory language | "money stolen through a fraud link, will I get it back?" | LLM query rewriting → "unauthorised electronic banking transaction customer liability" |
| Follow-ups | "How does NEFT work?" → "any charges for it?" | History-aware standalone-question rewriting |
| Account services | balance, last transactions, loan summary | Tools over a mock core-banking system, scoped to the signed-in customer |
| Sensitive actions | block card, international usage, dispute, fraud report, human handoff | Two-step propose → **explicit confirmation** → ticket |
| Calculators | "EMI for 25 lakh at 8.5% for 20 years" | LLM extracts parameters (JSON), **Python computes** |
| Safety | prompt injection, fraud-enablement requests, off-topic, OTP sharing | Regex + Llama Prompt Guard 2 + harmful-intent rules + router + relevance gate |
| Privacy | "my card 4111 1111 1111 1111…" | PII masked before LLM/logs (Luhn, Verhoeff checksums) |
| Anti-hallucination | invented fees or limits | Output guard: citation validity + every number must exist in the sources → repair |
| Compliance | "why did the bot say that?" | Audit log of masked query, route, passages, guardrail flags, tokens, latency |

## Architecture

```
message → PII mask → input guard → intent router ─┬─ knowledge → rewrite → dense+BM25 (multi-query) → RRF
                                                  │              → cross-encoder rerank → relevance gate
                                                  │              → gpt-oss-120b (cited) → output guard → answer
                                                  ├─ action → mock core banking (confirm before any change)
                                                  ├─ calculator → JSON params → Python math
                                                  └─ smalltalk / out_of_scope → templates
                                   every turn → audit log
```
Details, diagrams and trade-offs: [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) · data sources & licenses:
[docs/DATA_CARD.md](docs/DATA_CARD.md) · interview prep: [docs/INTERVIEW_GUIDE.md](docs/INTERVIEW_GUIDE.md)

**Stack:** Python 3.12 · sentence-transformers (`bge-small-en-v1.5`, `ms-marco-MiniLM` cross-encoder) · FAISS ·
rank-bm25 · scikit-learn · Groq-hosted open-weight LLMs (`gpt-oss-120b` / `gpt-oss-20b`, `llama-prompt-guard-2`,
Qwen as the evaluation judge) · FastAPI · Streamlit · SQLite · pytest · Docker · GitHub Actions

## Quick start

```bash
python -m venv venv && venv\Scripts\activate          # macOS/Linux: source venv/bin/activate
pip install -r requirements-dev.txt --extra-index-url https://download.pytorch.org/whl/cpu
copy .env.example .env                                 # add your free GROQ_API_KEY
streamlit run ui/app.py                                # UI  → http://localhost:8501
uvicorn api.main:app --port 8000                       # API → http://localhost:8000/docs
pytest                                                 # 75 offline tests, no API key needed
```
The processed knowledge base, FAISS index and router model are included, so the app runs immediately.
Without a Groq key it still routes, runs tools and calculators, and answers extractively.

### Rebuild everything from the raw sources
```bash
python scripts/build_all.py          # fetch → parse/chunk → index → train router
python scripts/build_all.py --eval   # + eval set, retrieval ablation, threshold tuning, end-to-end eval
```
| Step | Script | Output |
|---|---|---|
| 1 Fetch (cached, with provenance manifest) | `fetch_data.py` | `data/raw/` |
| 2 Parse, clean, chunk, dedupe | `build_knowledge_base.py` | `data/processed/chunks.jsonl` |
| 3 Embed + index | `build_index.py` | `artifacts/index/` |
| 4 Train router | `train_router.py` | `artifacts/router/`, `reports/router_eval.json` |
| 5 Eval set (LLM-paraphrased) | `generate_eval_set.py` | `data/eval/` |
| 6 Retrieval ablation | `evaluate_retrieval.py` | `reports/retrieval_eval.md` |
| 7 Gate threshold tuning | `tune_threshold.py` | `reports/threshold_tuning.json` |
| 8 End-to-end eval | `evaluate_e2e.py` | `reports/e2e_eval.md` |

### Add your own documents
Drop PDFs, Markdown, HTML or `question,answer,category` CSVs into `data/custom_docs/` and re-run steps 2–3
(e.g. a bank's schedule of charges or product T&Cs).

## API
```bash
curl -X POST localhost:8000/v1/sessions -H "Content-Type: application/json" -d "{\"customer_id\":\"CUST001\"}"
curl -X POST localhost:8000/v1/chat -H "Content-Type: application/json" \
     -d "{\"session_id\":\"<id>\",\"message\":\"Is NEFT available on Sundays?\"}"
```
`GET /health` · `GET /v1/customers` · `POST /v1/sessions` · `POST /v1/chat` · `POST /v1/feedback` ·
`GET /v1/admin/metrics`. Optional `X-API-Key` auth and per-session rate limiting.

## Docker
```bash
docker compose up --build      # API on :8000, UI on :8501
```

## Project layout
```
copilot/
  config.py            all tunables (env-overridable)
  ingestion/           RBI FAQ & regulation parsers, Bitext loader, PDF/CSV/MD loaders, chunking
  retrieval/           embeddings, BM25, hybrid multi-query retrieval + RRF + reranking
  router.py            intent classifier → route
  query_rewriter.py    history-aware rewrite + query expansion
  guardrails/          pii.py · input_guard.py · output_guard.py
  tools/               calculators.py · mock_bank.py
  assistant.py         the orchestrator
  audit.py             audit trail + feedback
  llm.py / prompts.py  LLM client (retries, fallback, token accounting) and all prompts
api/main.py            FastAPI service
ui/app.py              Streamlit app (chat · monitoring · evaluation)
scripts/               reproducible pipeline + evaluations
tests/                 75 offline tests (guardrails, calculators, parsers, orchestrator flows, API)
reports/               generated evaluation reports
docs/                  architecture, data card, interview guide
```

## Limitations & responsible use
- Demo project. The account data is synthetic, and calculators are illustrative, not financial advice.
- The knowledge base reflects RBI pages as of the fetch date. Re-run `fetch_data.py --force` to refresh.
- The evaluation questions are LLM paraphrases, not real customer logs (see the data card).
- Free-tier LLM rate limits (8k tokens/min) inflate latency under load. A bank would self-host the open weights.
