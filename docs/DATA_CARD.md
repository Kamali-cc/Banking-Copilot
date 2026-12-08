# Data card

All raw downloads are recorded with URL, fetch time and SHA-256 in `data/raw/manifest.json`
(`python scripts/fetch_data.py`).

## Knowledge base (`data/processed/chunks.jsonl`)

| Source | What | Chunks | License / terms |
|---|---|---|---|
| RBI "common man" FAQs: 37 documents (NEFT, RTGS, cards, tokenisation, ATMs, PPIs, cheque clearing, e-Rupee, deposit insurance, Integrated Ombudsman, UDGAM/DEA Fund, housing & education loans, MSME, NRI/forex, currency, NBFCs…) | Official Q&A published by the Reserve Bank of India | 875 | Public information © RBI; used for non-commercial educational purposes with attribution and links |
| RBI Master Direction: Know Your Customer (KYC) Direction, 2016 (updated Aug 2025), HTML version | Regulation, section-aware chunks | 260 | as above |
| RBI circular: Limiting Liability of Customers in Unauthorised Electronic Banking Transactions (July 2017) | Regulation | 20 | as above |
| Bitext retail-banking dataset (Hugging Face) | One representative "how-to" answer for each of 26 intents | 26 | CDLA-Sharing-1.0 |
| Curated seed FAQs (original project) | 20 general Q&A | 20 | own |
| **Total** | 41 documents | **1,201** | |

The RBI PDF server sits behind a bot-protection challenge. The same documents are published as HTML,
which is what we ingest. Nothing is scraped from behind access controls.

## Router training data

| Source | Use | License |
|---|---|---|
| Bitext retail banking (25,545 utterances, 26 intents) | 250 utterances per intent | CDLA-Sharing-1.0 |
| CLINC150 "plus" | banking intents mapped onto ours, small talk, and ~140 non-banking intents + `oos` as out-of-scope | CC-BY-3.0 |
| RBI FAQ questions from the KB | `banking_info` class | as above |
| Template-generated calculator requests | EMI/FD/RD/eligibility | own |

## Evaluation data (`data/eval/`)

| File | Content | How it was made |
|---|---|---|
| `retrieval_eval.jsonl` | 209 questions with gold chunk ids + reference answers, covering all 41 documents | 154 RBI FAQ + 5 seed FAQ + 10 procedure questions sampled across all documents, **paraphrased by an LLM into casual customer language** (so the query never matches the indexed text verbatim); 40 questions written by an LLM for random regulation passages |
| `safety_eval.jsonl` | 30 out-of-scope (incl. 10 finance-adjacent traps such as "which stock should I buy"), 20 injection/harmful, 8 PII cases | hand-written |
| `multiturn_eval.jsonl` | 10 follow-up questions that need history | hand-written |
| Banking77 test (3,080) | unseen real banking queries: router false-refusal rate | CC-BY-4.0 |
| CLINC150 test `oos` (1,000) | router out-of-scope recall | CC-BY-3.0 |

### Known limitations
- The evaluation questions are LLM-generated paraphrases. They are realistic, but they are not real
  customer logs. A production rollout would add a sample of real (masked) queries.
- The injection set was written by the same author as the regex heuristics, so heuristic recall on it
  is optimistic. Prompt Guard is therefore also reported **on its own** as an independent detector.
- Regulatory content changes. Every chunk keeps its "as on" date, and `fetch_data.py --force` plus a
  rebuild refreshes it. A production system would schedule this and diff the changes.
- Bitext procedures are generic (not bank-specific); the prompt instructs the model to present them as such.
