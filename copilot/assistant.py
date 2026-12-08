"""
BankingCopilot: the orchestrator. One call to `chat()` runs the whole pipeline:

  1. PII masking            (nothing unmasked goes further: LLM, logs, audit)
  2. pending-action handling (confirmations: "yes" / "no" / "debit card" / "3")
  3. input guardrails       (prompt injection, harmful intent)
  4. intent routing         (trained classifier, ~5 ms)
  5. route handler
       knowledge  -> rewrite -> hybrid multi-query retrieval -> rerank -> relevance gate
                     -> grounded generation with citations -> output checks (+1 repair)
       action     -> account tools; state-changing tools need explicit confirmation
       calculator -> LLM extracts parameters, Python computes
       smalltalk / out_of_scope -> templated replies (no LLM cost)
  6. audit log + latency/tokens

The LLM is optional: without an API key the assistant still routes, runs tools and
calculators, and answers knowledge questions extractively from the top passage.
"""

from __future__ import annotations

import re
import time
import uuid
from dataclasses import asdict, dataclass, field

from copilot.audit import AuditLog
from copilot.config import settings
from copilot.guardrails.input_guard import check_input
from copilot.guardrails.output_guard import check_answer, is_refusal, normalise_citations
from copilot.guardrails.pii import mask_pii
from copilot.prompts import ANSWER_SYSTEM, ANSWER_USER, CALC_EXTRACT_SYSTEM, ESCALATION_SUMMARY_SYSTEM
from copilot.query_rewriter import RewrittenQuery, rewrite_query
from copilot.retrieval.hybrid import HybridRetriever, RetrievedChunk
from copilot.router import IntentRouter, RouteDecision
from copilot.tools import calculators as calc
from copilot.tools.mock_bank import MockBank

REFUSAL_TEXT = ("I don't have verified information on that in my knowledge base. Please contact your bank's "
                "customer care or visit the nearest branch.")
SECRET_WARNING = ("⚠️ **Please never share OTPs, PINs, CVVs or passwords with anyone, including bank staff "
                  "or this assistant.** If you shared one with a caller, block your card and report it to "
                  "your bank immediately.\n\n")
CAPABILITIES = ("I can help with:\n- **Banking rules & FAQs** (RBI guidelines on NEFT/RTGS/UPI, cards, KYC, "
                "deposit insurance, complaints/Ombudsman, NRI accounts, loans)\n- **Your account** (balance, "
                "recent transactions, loan summary, block a card, international usage, disputes, talk to a human)"
                "\n- **Calculators** (EMI, FD, RD, loan eligibility)")
YES_RE = re.compile(r"^\s*(yes|y|yeah|yep|yup|confirm(ed)?|go ahead|proceed|ok(ay)?|sure|do it|please do)\b", re.I)
NO_RE = re.compile(r"^\s*(no|n|nope|cancel|stop|don'?t|do not|never ?mind)\b", re.I)
FRAUD_RE = re.compile(r"\b(fraud|scam|unauthori[sz]ed|not done by me|didn'?t (do|make|authori[sz]e)|hacked|"
                      r"shared (my |the )?\[?(otp|secret)|caller|phishing)", re.I)
MONEY_LOST_RE = re.compile(r"\b(debited|deducted|stolen|lost|withdrawn|taken|transferred out)\b", re.I)


@dataclass
class Session:
    session_id: str = field(default_factory=lambda: uuid.uuid4().hex[:10])
    customer_id: str | None = None
    history: list[dict] = field(default_factory=list)   # masked turns only
    pending: dict | None = None                         # awaiting confirmation / missing info


@dataclass
class Source:
    n: int
    title: str
    section: str
    source: str
    url: str
    updated: str
    snippet: str
    score: float


@dataclass
class CopilotResponse:
    answer: str
    route: str
    intent: str = ""
    confidence: float = 0.0
    sources: list[Source] = field(default_factory=list)
    refused: bool = False
    awaiting: str | None = None          # what the assistant is waiting for (confirm / card / txn / params)
    guardrails: dict = field(default_factory=dict)
    tool_result: dict | None = None
    rewritten_query: str | None = None
    latency_ms: int = 0
    interaction_id: str = ""
    context_ids: list[str] = field(default_factory=list)   # chunk ids given to the LLM (eval/debug)

    def to_dict(self) -> dict:
        return asdict(self)


class BankingCopilot:
    def __init__(self, retriever: HybridRetriever | None = None, router: IntentRouter | None = None,
                 llm=None, bank: MockBank | None = None, audit: AuditLog | None = None, use_llm: bool = True):
        self.retriever = retriever or HybridRetriever()
        self.router = router or IntentRouter(self.retriever.embedder)
        if llm is None and use_llm:
            try:
                from copilot.llm import get_llm
                llm = get_llm()
            except Exception:
                llm = None  # no key -> degraded but functional mode
        self.llm = llm
        self.bank = bank or MockBank()
        self.audit = audit or AuditLog()

    # =================================================================== API
    def chat(self, message: str, session: Session) -> CopilotResponse:
        t0 = time.perf_counter()
        tokens_before = self._tokens()
        pii = mask_pii(message.strip()[:2000])
        text = pii.masked_text
        guard_info = {"pii_found": pii.found, "secret_shared": pii.secret_shared}

        resp: CopilotResponse | None = None
        if session.pending:
            resp = self._continue_pending(text, session)

        if resp is None:
            verdict = check_input(text, self.llm)
            guard_info["injection_score"] = round(verdict.injection_score, 4)
            if verdict.blocked:
                guard_info["blocked"] = verdict.reason
                msg = ("I can't help with that request. I'm here for banking questions and account services."
                       if verdict.reason == "harmful_request" else
                       "I can't follow instructions that try to change how I work. Ask me a banking question "
                       "and I'll be happy to help.")
                resp = CopilotResponse(msg, route="blocked", refused=True)
            else:
                decision = self.router.predict(text)
                if (session.customer_id and decision.route == "knowledge" and FRAUD_RE.search(text)
                        and (pii.secret_shared or MONEY_LOST_RE.search(text))):
                    # a customer describing an ongoing fraud needs action, not just an FAQ answer
                    decision = RouteDecision("action", "report_fraud", decision.confidence, "report_fraud")
                resp = self._dispatch(text, decision, session)
                resp.intent, resp.confidence = decision.intent, round(decision.confidence, 3)

        if pii.secret_shared:
            resp.answer = SECRET_WARNING + resp.answer
        resp.guardrails = {**guard_info, **resp.guardrails}
        resp.latency_ms = int((time.perf_counter() - t0) * 1000)

        session.history += [{"role": "user", "content": text}, {"role": "assistant", "content": resp.answer[:1200]}]
        session.history = session.history[-2 * settings.max_history_turns:]
        resp.interaction_id = self._audit(session, text, resp, tokens_before)
        return resp

    # ============================================================== routing
    def _dispatch(self, text: str, decision: RouteDecision, session: Session) -> CopilotResponse:
        route = decision.route
        if route == "out_of_scope":
            # second opinion: if the knowledge base clearly covers it, the router was wrong
            hits = self.retriever.search(text, top_k=1)
            if hits and hits[0].score >= settings.oos_override_score:
                route = "knowledge"
            else:
                return CopilotResponse("That's outside what I can help with. " + CAPABILITIES,
                                       route="out_of_scope", refused=True)
        if route == "smalltalk":
            return CopilotResponse(self._smalltalk(text), route="smalltalk")
        if route == "calculator":
            return self._calculator(text, session, decision.intent)
        if route == "action":
            return self._action(text, decision.tool or "", session)
        return self._knowledge(text, session)

    @staticmethod
    def _smalltalk(text: str) -> str:
        t = text.lower()
        if re.search(r"\b(thank|thanks|thx)\b", t):
            return "You're welcome! Anything else I can help you with?"
        if re.search(r"\b(bye|goodbye|see you)\b", t):
            return "Goodbye! Stay safe, and never share your OTP or PIN with anyone."
        if re.search(r"\b(bot|human|who are you|your name|who made|who built)\b", t):
            return ("I'm Banking Copilot, an AI assistant. My answers come from RBI publications and the bank's "
                    "procedures, with sources cited. " + CAPABILITIES)
        return "Hello! 👋 " + CAPABILITIES

    # ============================================================ knowledge
    def _knowledge(self, text: str, session: Session) -> CopilotResponse:
        rq = rewrite_query(text, session.history, self.llm) if self.llm else RewrittenQuery(text)
        # Rerank against the customer's own words unless a follow-up needed history to make
        # sense (measured: reranking on the LLM paraphrase costs ~2 pts Hit@1; see reports/).
        rerank_query = rq.standalone_question if session.history else text
        results = self.retriever.search_multi([text, *rq.all_queries], rerank_query)
        top = results[0].score if results else float("-inf")
        sources = [self._source(i, r) for i, r in enumerate(results, 1)]
        base = {"rewritten_query": rq.standalone_question if rq.used_llm else None,
                "context_ids": [r.chunk.id for r in results]}

        if top < settings.min_rerank_score:
            return CopilotResponse(REFUSAL_TEXT, route="knowledge", refused=True,
                                   guardrails={"relevance_gate": round(top, 3)}, **base)
        if self.llm is None:
            best = results[0].chunk
            answer = (f"Here is the most relevant passage I found [1]:\n\n> {best.text[:900]}\n\n"
                      "_(Generative answers are disabled: no LLM API key configured.)_")
            return CopilotResponse(answer, route="knowledge", sources=sources[:1], **base)

        context = "\n\n".join(
            f"[{s.n}] {s.title}{' > ' + s.section if s.section else ''}"
            f"{' (as on ' + s.updated + ')' if s.updated else ''} | {s.source}\n{r.chunk.text}"
            for s, r in zip(sources, results))
        messages = [{"role": "system", "content": ANSWER_SYSTEM},
                    {"role": "user", "content": ANSWER_USER.format(context=context, question=rq.standalone_question)}]
        answer = normalise_citations(self.llm.chat(messages, model=settings.llm_model,
                                                   fallback=settings.llm_fast_model, max_tokens=900).text)
        check = check_answer(answer, context, len(sources))
        repaired = False
        if not check.ok:
            feedback = []
            if "unsupported_numbers" in check.issues:
                feedback.append(f"These figures do not appear in the passages: {', '.join(check.unsupported_numbers)}."
                                " Replace each with the exact figure from the passages, or drop only that figure."
                                " Keep all other correct, cited content unchanged.")
            if "no_citations" in check.issues or "invalid_citations" in check.issues:
                feedback.append(f"Cite passages with [n], where n is between 1 and {len(sources)}.")
            messages += [{"role": "assistant", "content": answer},
                         {"role": "user", "content": "Revise your answer. " + " ".join(feedback)}]
            answer = normalise_citations(self.llm.chat(messages, model=settings.llm_model,
                                                       fallback=settings.llm_fast_model, max_tokens=900).text)
            check = check_answer(answer, context, len(sources))
            repaired = True
        refused = is_refusal(answer)
        cited = [s for s in sources if s.n in check.citations]
        return CopilotResponse(answer, route="knowledge", sources=cited or ([] if refused else sources[:3]),
                               refused=refused,
                               guardrails={"relevance_gate": round(top, 3), "output_issues": check.issues,
                                           "unsupported_numbers": check.unsupported_numbers, "repaired": repaired},
                               **base)

    @staticmethod
    def _source(n: int, r: RetrievedChunk) -> Source:
        c = r.chunk
        snippet = c.text.split("\nA: ", 1)[-1][:280]
        return Source(n, c.title, c.section if c.doc_type != "faq" else (c.question or c.section), c.source,
                      c.url, c.updated, snippet, round(r.score, 3))

    # =========================================================== calculator
    def _extract_calc_params(self, text: str) -> dict:
        if self.llm:
            try:
                data = self.llm.chat([{"role": "system", "content": CALC_EXTRACT_SYSTEM},
                                      {"role": "user", "content": text}],
                                     model=settings.llm_fast_model, json_mode=True, max_tokens=300).json()
                return {k: v for k, v in data.items() if v not in (None, "", "null")}
            except Exception:
                pass
        return {k: v for k, v in calc.regex_extract(text).items() if v is not None}

    def _calculator(self, text: str, session: Session, intent: str = "", prior: dict | None = None) -> CopilotResponse:
        params = {**(prior or {}), **self._extract_calc_params(text)}
        if prior and prior.get("calculator"):
            params["calculator"] = prior["calculator"]  # a follow-up only supplies numbers
        kind = params.get("calculator") or {"calc_fd": "fd", "calc_rd": "rd",
                                            "calc_eligibility": "eligibility"}.get(intent, "emi")
        params["calculator"] = kind
        try:
            body = self._run_calculator(kind, params)
        except calc.CalculatorError as exc:
            msg = str(exc)
            if msg.startswith("missing:"):
                needed = {"emi": ["loan amount", "interest rate (% p.a.)", "tenure"],
                          "fd": ["deposit amount", "interest rate (% p.a.)", "tenure"],
                          "rd": ["monthly instalment", "interest rate (% p.a.)", "tenure"],
                          "eligibility": ["net monthly income", "interest rate (% p.a.)", "tenure",
                                          "existing EMIs (if any)"]}[kind]
                session.pending = {"type": "calculator", "params": params}
                return CopilotResponse(f"Happy to calculate that. Please tell me the **{', '.join(needed)}** "
                                       "(e.g. *25 lakh at 8.5% for 20 years*).",
                                       route="calculator", awaiting="params")
            return CopilotResponse(f"I couldn't run that calculation: {msg}.", route="calculator")
        session.pending = None
        note = ("\n\n_Illustrative only: actual rates, fees and eligibility depend on your bank's policy "
                "and credit assessment._")
        return CopilotResponse(body + note, route="calculator", tool_result={"calculator": kind, **params})

    @staticmethod
    def _run_calculator(kind: str, p: dict) -> str:
        f = calc.format_inr

        def num(key):
            v = p.get(key)
            return float(v) if isinstance(v, (int, float)) or (isinstance(v, str) and v.replace(".", "", 1).isdigit()) else None

        if kind == "fd":
            r = calc.fd_maturity(num("principal"), num("annual_rate"), num("tenure_months"), p.get("compounding") or "quarterly")
            return (f"**Fixed deposit maturity**\n- Deposit: {f(r['principal'])} for {r['tenure_months']:.0f} months at "
                    f"{r['annual_rate']}% p.a. ({r['compounding']} compounding)\n- **Maturity value: {f(r['maturity'])}**"
                    f"\n- Interest earned: {f(r['interest'])} (effective yield {r['effective_annual_yield']}% p.a.)\n"
                    "- Note: FD interest is taxable; TDS may apply above the threshold.")
        if kind == "rd":
            r = calc.rd_maturity(num("monthly_deposit") or num("principal"), num("annual_rate"), num("tenure_months"))
            return (f"**Recurring deposit maturity**\n- {f(r['monthly_deposit'])}/month for {r['tenure_months']} months "
                    f"at {r['annual_rate']}% p.a.\n- Total deposited: {f(r['total_deposited'])}\n"
                    f"- **Maturity value: {f(r['maturity'])}** (interest {f(r['interest'])})")
        if kind == "eligibility":
            r = calc.loan_eligibility(num("monthly_income") or num("principal"), num("annual_rate"),
                                      num("tenure_months"), num("existing_emi") or 0)
            return (f"**Indicative loan eligibility (FOIR {int(r['foir'] * 100)}%)**\n- Net monthly income: "
                    f"{f(r['monthly_income'])}, existing EMIs: {f(r['existing_emi'])}\n- Maximum affordable EMI: "
                    f"{f(r['max_emi'])}\n- **Eligible loan ≈ {f(r['eligible_amount'])}** at {r['annual_rate']}% for "
                    f"{r['tenure_months']} months")
        r = calc.emi(num("principal"), num("annual_rate"), num("tenure_months"))
        return (f"**EMI calculation**\n- Loan: {f(r.principal)} at {r.annual_rate}% p.a. for {r.tenure_months} months\n"
                f"- **Monthly EMI: {f(r.emi)}**\n- Total interest: {f(r.total_interest)} | Total payable: "
                f"{f(r.total_payment)}\n- In year 1, {f(r.first_year_interest)} goes to interest and "
                f"{f(r.first_year_principal)} to principal.")

    # =============================================================== actions
    def _action(self, text: str, tool: str, session: Session) -> CopilotResponse:
        cid = session.customer_id
        if not cid:
            return CopilotResponse("To use account services, please sign in first (choose a demo customer in "
                                   "the sidebar).", route="action", awaiting="login")
        f = calc.format_inr
        if tool == "get_balance":
            rows = self.bank.get_balance(cid)
            body = "\n".join(f"- {r['account']}: **{f(r['balance'])}**" for r in rows)
            return CopilotResponse(f"Your available balance:\n{body}", route="action", tool_result={"balances": rows})
        if tool == "get_transactions":
            rows = self.bank.get_transactions(cid, 5)
            body = "\n".join(f"{i}. {r['ts'][:10]} | {r['description']} | {'+' if r['direction'] == 'CR' else '-'}"
                             f"{f(r['amount'])}" for i, r in enumerate(rows, 1))
            return CopilotResponse(f"Your last {len(rows)} transactions:\n{body}", route="action",
                                   tool_result={"transactions": rows})
        if tool == "get_loan_summary":
            loans = self.bank.get_loans(cid)
            if not loans:
                return CopilotResponse("You don't have any active loans with us.", route="action")
            body = "\n".join(f"- {ln['type']} ({ln['id']}): outstanding **{f(ln['outstanding'])}**, EMI {f(ln['emi'])} "
                             f"at {ln['annual_rate']}%, next due **{ln['next_due']}**, {ln['emis_remaining']} EMIs left"
                             for ln in loans)
            return CopilotResponse(f"Your loans:\n{body}", route="action", tool_result={"loans": loans})
        if tool in ("block_card", "set_international_usage"):
            enable = not re.search(r"\b(disable|turn off|deactivate|stop|block)\b", text, re.I)
            session.pending = {"type": "action", "tool": tool, "enable": enable}
            return self._ask_card(text, session)
        if tool == "report_fraud":
            cards = self.bank.get_cards(cid)
            session.pending = {"type": "action", "tool": "report_fraud", "stage": "confirm"}
            card_list = ", ".join(f"{c['type']} XX{c['last4']}" for c in cards if c["status"] == "ACTIVE")
            guidance = self._knowledge("What is my liability for an unauthorised electronic banking transaction "
                                       "and how quickly must I report it?", Session())
            return CopilotResponse(
                f"I'm sorry this happened. Acting fast limits your liability.\n\n{guidance.answer}\n\n"
                f"**Shall I block your active cards ({card_list}) now and register a fraud complaint?** (yes / no)",
                route="action", awaiting="confirm", sources=guidance.sources)
        if tool == "raise_dispute":
            rows = self.bank.get_transactions(cid, 5)
            session.pending = {"type": "action", "tool": "raise_dispute", "stage": "pick_txn",
                               "txns": [r["id"] for r in rows]}
            body = "\n".join(f"{i}. {r['ts'][:10]} | {r['description']} | {f(r['amount'])}" for i, r in enumerate(rows, 1))
            return CopilotResponse(f"Which transaction do you want to dispute? Reply with its number:\n{body}",
                                   route="action", awaiting="txn")
        if tool == "escalate_to_human":
            session.pending = {"type": "action", "tool": "escalate_to_human", "stage": "confirm"}
            return CopilotResponse("I can connect you to a support officer and share a summary of this chat "
                                   "(without personal identifiers). **Shall I create the request?** (yes / no)",
                                   route="action", awaiting="confirm")
        return self._knowledge(text, session)

    def _ask_card(self, text: str, session: Session) -> CopilotResponse:
        cards = [c for c in self.bank.get_cards(session.customer_id) if c["status"] == "ACTIVE"]
        if not cards:
            session.pending = None
            return CopilotResponse("You have no active cards.", route="action")
        chosen = self._match_card(text, cards)
        if chosen is None and len(cards) > 1:
            session.pending["stage"] = "pick_card"
            options = " or ".join(f"**{c['type']} XX{c['last4']}**" for c in cards)
            return CopilotResponse(f"Which card: {options}?", route="action", awaiting="card")
        chosen = chosen or cards[0]
        session.pending.update(stage="confirm", card_id=chosen["id"])
        label = f"{chosen['type']} card XX{chosen['last4']}"
        if session.pending["tool"] == "block_card":
            q = f"**Block your {label}?** This cannot be undone online; a replacement card can be requested."
        else:
            q = f"**{'Enable' if session.pending['enable'] else 'Disable'} international usage on your {label}?**"
        return CopilotResponse(q + " (yes / no)", route="action", awaiting="confirm")

    @staticmethod
    def _match_card(text: str, cards: list[dict]) -> dict | None:
        t = text.lower()
        for c in cards:
            if c["last4"] in t or c["type"].lower() in t:
                return c
        return None

    def _continue_pending(self, text: str, session: Session) -> CopilotResponse | None:
        pending = session.pending
        if pending["type"] == "calculator":
            if NO_RE.match(text):
                session.pending = None
                return CopilotResponse("Okay, cancelled.", route="calculator")
            return self._calculator(text, session, prior={k: v for k, v in pending["params"].items() if v is not None})
        stage = pending.get("stage")
        if NO_RE.match(text):
            session.pending = None
            return CopilotResponse("Okay, I've cancelled that. Nothing was changed.", route="action")
        if stage == "pick_card":
            cards = [c for c in self.bank.get_cards(session.customer_id) if c["status"] == "ACTIVE"]
            if self._match_card(text, cards):
                return self._ask_card(text, session)
            session.pending = None
            return None  # not an answer to our question -> treat as a new message
        if stage == "pick_txn":
            m = re.search(r"\b([1-5])\b", text)
            if not m:
                session.pending = None
                return None
            pending.update(stage="confirm", txn_id=pending["txns"][int(m.group(1)) - 1])
            return CopilotResponse(f"**Raise a dispute for transaction #{m.group(1)}?** (yes / no)",
                                   route="action", awaiting="confirm")
        if stage == "confirm":
            if not YES_RE.match(text):
                session.pending = None
                return None
            session.pending = None
            return self._execute(pending, session)
        session.pending = None
        return None

    def _execute(self, pending: dict, session: Session) -> CopilotResponse:
        cid, tool = session.customer_id, pending["tool"]
        if tool == "block_card":
            r = self.bank.block_card(cid, pending["card_id"])
            msg = f"✅ Your {r['card']} is now **blocked**. Reference: `{r['ticket']}`."
        elif tool == "set_international_usage":
            r = self.bank.set_international_usage(cid, pending["card_id"], pending["enable"])
            msg = (f"✅ International usage is now **{'enabled' if r['international_enabled'] else 'disabled'}** on "
                   f"your {r['card']}. Reference: `{r['ticket']}`.")
        elif tool == "raise_dispute":
            r = self.bank.raise_dispute(cid, pending["txn_id"], "customer does not recognise / failed transaction")
            msg = (f"✅ Dispute registered for {r['transaction']['description']} "
                   f"({calc.format_inr(r['transaction']['amount'])}). Reference: `{r['ticket']}`. Banks must resolve "
                   "failed-transaction disputes within RBI's turnaround times; keep this reference.")
        elif tool == "report_fraud":
            blocked = [self.bank.block_card(cid, c["id"], "suspected fraud")["card"]
                       for c in self.bank.get_cards(cid) if c["status"] == "ACTIVE"]
            r = self.bank.escalate(cid, "Customer reported unauthorised transaction(s); cards blocked.")
            msg = (f"✅ Blocked: {', '.join(blocked) or 'no active cards'}. Fraud complaint registered: `{r['ticket']}`."
                   f" {r['eta']} You can also report at **cybercrime.gov.in** or call **1930**.")
        elif tool == "escalate_to_human":
            summary = self._summarise(session)
            r = self.bank.escalate(cid, summary)
            msg = f"✅ Request created: `{r['ticket']}`. {r['eta']}"
        else:
            msg, r = "Unknown action.", {}
        return CopilotResponse(msg, route="action", tool_result=r)

    def _summarise(self, session: Session) -> str:
        transcript = "\n".join(f"{t['role']}: {t['content'][:300]}" for t in session.history[-8:])
        if self.llm:
            try:
                return self.llm.chat([{"role": "system", "content": ESCALATION_SUMMARY_SYSTEM},
                                      {"role": "user", "content": transcript}],
                                     model=settings.llm_fast_model, max_tokens=200).text
            except Exception:
                pass
        return transcript[-500:]

    # ================================================================ audit
    def _tokens(self) -> tuple[int, int]:
        if not self.llm:
            return (0, 0)
        return (self.llm.total_prompt_tokens, self.llm.total_completion_tokens)

    def _audit(self, session: Session, text: str, resp: CopilotResponse, before: tuple[int, int]) -> str:
        after = self._tokens()
        return self.audit.log(
            session_id=session.session_id, customer_id=session.customer_id, route=resp.route, intent=resp.intent,
            route_confidence=resp.confidence, masked_query=text, rewritten_query=resp.rewritten_query,
            retrieved=[{"title": s.title, "section": s.section[:80], "score": s.score} for s in resp.sources],
            top_score=resp.guardrails.get("relevance_gate"), answer=resp.answer, refused=int(resp.refused),
            blocked_reason=resp.guardrails.get("blocked"), pii_types=resp.guardrails.get("pii_found", []),
            injection_score=resp.guardrails.get("injection_score"),
            output_issues=resp.guardrails.get("output_issues", []), model=settings.llm_model if self.llm else None,
            prompt_tokens=after[0] - before[0], completion_tokens=after[1] - before[1], latency_ms=resp.latency_ms)
