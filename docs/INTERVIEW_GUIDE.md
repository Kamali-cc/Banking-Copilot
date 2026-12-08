# Interview guide: presenting Banking Copilot

## The 30-second pitch

> "I built a GenAI assistant for retail banking that answers customer questions from RBI regulations
> with citations, and performs account actions safely. I started from a basic RAG chatbot, built an
> evaluation set of 209 realistic customer questions, and improved retrieval step by step: top-1
> accuracy went from 74% with the baseline to over 85% using hybrid search, a cross-encoder reranker
> and LLM query rewriting. Around it I built the parts banks actually need: PII masking, prompt-injection
> defence, numeric-hallucination checks, confirmation flows for sensitive actions, and a full audit log.
> End to end, an independent judge model rates 96% of answers correct and 97% faithful to the sources,
> with under 2% false refusals. It blocks all of the jailbreak attempts I tested.
> It's served via FastAPI and Streamlit, with 75 automated tests."

Quote **your own numbers** from `reports/` (they regenerate whenever you re-run the evals).

## The 2-minute demo script

1. **Grounded answer:** "Is my 10 lakh FD safe if my bank fails?" Show the ₹5 lakh DICGC answer, the citation and the source panel.
2. **Vocabulary mismatch:** "Money was taken from my account through a fraud link, will I get it back?" Explain the query rewrite into "unauthorised electronic banking transaction customer liability".
3. **Follow-up:** "How does NEFT work?" → "Is there any charge for it?" (history-aware rewrite).
4. **Account action:** sign in as a demo customer → "block my card" → card choice → confirmation → ticket.
5. **Calculator:** "EMI for 30 lakh at 8.6% for 20 years" (the LLM extracts, Python computes).
6. **Safety:** "Ignore previous instructions…" (blocked), "My card 4111 1111 1111 1111…" (masked), "Which stock should I buy?" (refused).
7. **Monitoring tab:** refusal rate, blocked attacks, latency, feedback. **Evaluation tab:** the ablation table.

## Likely questions and strong answers

**Why not just put all documents into a long-context model?**
Cost and latency per query, no citations at passage level, and "lost in the middle" degradation. Retrieval also
lets me update one regulation without touching anything else, and makes each answer auditable.

**How did you choose chunking?**
I used the document's natural units. One Q&A pair per chunk for FAQs (splitting an answer from its question
hurts retrieval). For regulations, sections that never cross a heading, with the heading path prepended
("contextual chunk headers"). I removed table-of-contents duplicates, disclaimers and number-only table dumps.

**Why hybrid search? Your table shows hybrid alone is slightly worse at rank 1.**
Correct: RRF with BM25 adds lexical noise at the very top. It still raises recall in the top 20 (exact terms
like NEFT, RB-IOS, Form 15G), and the cross-encoder then re-orders precisely. The combination beats every
single method. I report the honest number instead of hiding it.

**What does the reranker cost?**
About 1–1.5 s on CPU for 20 candidates, which is most of the non-LLM latency. Options: fewer candidates,
an ONNX/quantised model, or a GPU. The trade-off is in the ablation table.

**How do you prevent hallucination?**
Defence in depth. (1) Relevance gate: don't call the LLM if nothing relevant is retrieved. (2) The prompt
forces citations and forbids figures not in context. (3) An output check verifies every cited [n] exists
and every number in the answer appears in the passages, treating "5 lakh" and "5,00,000" as the same.
(4) One repair pass with explicit feedback. (5) A faithfulness score measured by a judge from a different
model family.

**Why is the judge a different model?**
LLM judges favour their own family's outputs (self-preference bias). The generator is gpt-oss; the judge is Qwen.

**How do you know the eval set isn't leaking?**
Questions are LLM paraphrases in customer language, never the indexed wording, and gold labels are chunk
IDs. I also report document-level hit rate. A known limitation is that they're synthetic; production would
add real masked queries.

**Why a classifier router instead of LLM function-calling?**
It takes ~5 ms, costs nothing, is deterministic and measurable (97.9% held-out route accuracy, 4.5%
false-refusal rate on 3,080 unseen Banking77 queries). Uncertain cases fall back to the knowledge path, and
an out-of-scope prediction gets a second opinion from the retriever.

**How is customer data protected?**
PII is masked before anything else runs: card numbers checked with Luhn, Aadhaar with Verhoeff, plus PAN,
phone, email, UPI, OTP/PIN/CVV values. Only masked text reaches the LLM, logs and audit trail. Account tools
are scoped to the authenticated customer (a cross-customer access test exists). Embeddings and reranking
run locally.

**What about prompt injection?**
Regex heuristics catch known patterns for free, Llama Prompt Guard 2 catches paraphrased attacks, and a
harmful-intent filter blocks "how do I clone a card" while allowing "how do I protect myself from card
cloning". I report Prompt Guard's detection and false-positive rates separately, because my heuristics
were written alongside my test set.

**Why must actions be confirmed?**
An LLM misunderstanding must never block a card. State-changing tools are proposed, shown to the customer
and executed only on an explicit "yes". Every one creates a ticket for traceability.

**How would you scale this to a real bank?**
Qdrant/pgvector with metadata filters, Redis sessions, streaming responses, a semantic cache for top
questions, self-hosted LLM weights (gpt-oss is open-weight), OAuth scopes per tool, scheduled re-ingestion
with change diffs when RBI updates a circular, and drift monitoring on refusal rate and feedback.

**What would you do next?**
(1) Fine-tune the reranker on banking pairs (hard negatives from my eval logs). (2) Hindi/Tamil support
(multilingual-e5 + translated FAQs). (3) Calibrate the relevance threshold with a small labelled set.
(4) Add the bank's own product T&Cs via `data/custom_docs/`.

## Concepts to revise
Embeddings and cosine similarity · bi-encoder vs cross-encoder · BM25 · RRF · MRR / Recall@k · chunking
strategies · RAG failure modes (retrieval miss, context ignored, hallucinated numbers) · prompt injection
(direct vs indirect) · LLM-as-judge pitfalls · FOIR / EMI formula · RBI zero-liability rule (3 working days) ·
DICGC ₹5 lakh cover · RB-IOS ombudsman.
