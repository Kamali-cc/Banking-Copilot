# Architecture

## Request flow

```mermaid
flowchart TD
    U[Customer message] --> PII[1. PII masking<br/>card/Aadhaar/PAN/phone/OTP<br/>Luhn + Verhoeff checksums]
    PII --> P{Pending action?}
    P -- yes / no / card / txn --> EX[Execute or cancel<br/>state-changing tool]
    P -- no --> G[2. Input guard<br/>regex heuristics + Llama Prompt Guard 2<br/>+ harmful-intent rules]
    G -- blocked --> B[Safe refusal]
    G -- ok --> R[3. Intent router<br/>bge-small embedding + logistic regression<br/>34 intents → 5 routes, ~5 ms]
    R -- smalltalk --> ST[Templated reply]
    R -- out_of_scope --> OOS{KB second opinion:<br/>top rerank score ≥ 2?}
    OOS -- no --> RF[Polite refusal + capabilities]
    OOS -- yes --> K
    R -- calculator --> C[LLM extracts parameters (JSON)<br/>Python computes EMI/FD/RD/eligibility]
    R -- action --> A[Mock core banking<br/>read: balance, txns, loans<br/>write: block card, intl usage,<br/>dispute, fraud, human handoff<br/>→ explicit confirmation]
    R -- knowledge --> K[4. Query rewrite<br/>history-aware standalone question<br/>+ 2-3 RBI-terminology queries]
    K --> H[5. Hybrid retrieval per query<br/>FAISS dense top-30 + BM25 top-30]
    H --> F[RRF fusion across all lists]
    F --> X[Cross-encoder rerank top-20 → top-5]
    X --> GATE{Relevance gate:<br/>score ≥ threshold?}
    GATE -- no --> RF2[Refuse: no verified info<br/>no LLM call]
    GATE -- yes --> GEN[6. Grounded generation<br/>gpt-oss-120b, numbered passages,<br/>mandatory citations]
    GEN --> OG[7. Output guard<br/>citations valid? every number in context?]
    OG -- issues --> REP[One repair pass with feedback]
    OG -- ok --> OUT[Answer + sources + dates]
    REP --> OUT
    OUT --> AUD[(8. Audit log<br/>masked query, route, passages,<br/>guardrail flags, tokens, latency)]
    EX --> AUD
    A --> AUD
    C --> AUD
```

## Components

| Layer | Module | Key decisions |
|---|---|---|
| Ingestion | `copilot/ingestion/` | RBI FAQ pages → one chunk per Q&A pair (TOC duplicates and disclaimers removed, long answers split with the question repeated). Regulations → section-aware chunks carrying the heading path. Bitext → one medoid answer per intent (avoids 1,000 near-duplicates). Table dumps filtered by alpha-ratio. |
| Index | `copilot/retrieval/hybrid.py` | FAISS `IndexFlatIP` on L2-normalised vectors (= cosine, exact search; 1.2k chunks don't need ANN). BM25 rebuilt in memory at start (<1 s). Index refuses to load if `chunks.jsonl` changed (stale-index guard). |
| Retrieval | `hybrid.py`, `query_rewriter.py` | Multi-query + RRF + cross-encoder. Contextual chunk headers (`title > section`) are embedded with the text. |
| Routing | `copilot/router.py` | Trained classifier instead of an LLM router: deterministic, measurable, ~free. Low-confidence predictions fall back to the knowledge path. |
| Generation | `copilot/assistant.py`, `prompts.py` | The generator sees only the standalone question and numbered passages (no chat history, which reduces ungrounded carry-over). |
| Guardrails | `copilot/guardrails/` | Defence in depth: input (PII, injection, harmful intent) → retrieval (relevance gate) → output (citations, numeric grounding, prompt-leak). |
| Tools | `copilot/tools/` | Money math is never done by the LLM. State-changing account operations are two-step (propose → confirm), scoped to the authenticated customer, and always create a ticket. |
| Observability | `copilot/audit.py` | Every turn is reconstructable for compliance; KPIs feed the Monitoring tab and `/v1/admin/metrics`. |
| Serving | `api/main.py`, `ui/app.py` | FastAPI (sessions, API key, per-session rate limit, feedback) and Streamlit (citations, confirmations, monitoring, eval reports). |

## Why these choices (trade-offs)

- **Small local embedding + reranker models (CPU)** keep customer queries on-premise for retrieval and cost nothing per query. Only the masked question and public passages are sent to the LLM.
- **Open-weight LLMs via Groq**: gpt-oss-120b for answers, gpt-oss-20b for cheap JSON tasks. Swappable through config; a bank would self-host the same weights.
- **The relevance gate is deliberately permissive.** The MS-MARCO cross-encoder is not calibrated for this domain (relevant fraud passages can score below −8). Out-of-scope defence is layered (router → gate → LLM's own grounded refusal) instead of relying on one threshold.
- **Repair instead of reject:** an answer with an invented number gets one regeneration with explicit feedback. If it still fails, the issue is logged and surfaced.

## Scaling path

| Now | At production scale |
|---|---|
| FAISS flat, in-process | Qdrant / pgvector with metadata filters, multi-tenant collections |
| In-memory sessions | Redis, sticky sessions not required |
| SQLite audit log | Append-only store (Postgres / data lake) + SIEM export |
| Sync LLM call | Streaming responses + semantic cache for frequent questions |
| Mock core banking | Bank APIs behind an API gateway, OAuth scopes per tool |
