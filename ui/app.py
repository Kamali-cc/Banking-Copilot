"""
Streamlit front-end for Banking Copilot.

    streamlit run ui/app.py

Tabs: Assistant (chat with citations, confirmations, feedback) · Monitoring (audit-log
KPIs) · Evaluation (latest offline evaluation reports).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from copilot.assistant import BankingCopilot, Session  # noqa: E402
from copilot.config import PROCESSED_DIR, REPORTS_DIR, settings  # noqa: E402

st.set_page_config(page_title="Banking Copilot", page_icon="🏦", layout="wide")

ROUTE_BADGE = {"knowledge": "📚 Knowledge base", "action": "🔐 Account service", "calculator": "🧮 Calculator",
               "smalltalk": "💬 Small talk", "out_of_scope": "🚫 Out of scope", "blocked": "🛡️ Blocked"}
EXAMPLES = [
    "Money was debited from my account through a fraud UPI link. Will I get it back?",
    "Is my 10 lakh FD safe if my bank collapses?",
    "What is the NEFT timing and are there charges for online transfers?",
    "How do I complain to RBI if my bank doesn't resolve my complaint?",
    "EMI for a 30 lakh home loan at 8.6% for 20 years",
    "Show my last transactions",
]


@st.cache_resource(show_spinner="Loading models and knowledge base…")
def load_bot() -> BankingCopilot:
    return BankingCopilot()


bot = load_bot()

# ------------------------------------------------------------------ state
if "session" not in st.session_state:
    st.session_state.session = Session()
    st.session_state.messages = []
    st.session_state.queued = None


def reset(customer_id: str | None) -> None:
    st.session_state.session = Session(customer_id=customer_id)
    st.session_state.messages = []


# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.title("🏦 Banking Copilot")
    st.caption("Grounded answers from RBI publications · guard-railed account services")
    customers = bot.bank.list_customers()
    options = ["Guest (not signed in)"] + [f"{c['name']} · {c['segment']} ({c['id']})" for c in customers]
    current = st.session_state.session.customer_id
    idx = next((i + 1 for i, c in enumerate(customers) if c["id"] == current), 0)
    choice = st.selectbox("Demo sign-in", options, index=idx,
                          help="Synthetic customers in a mock core-banking system.")
    chosen_id = None if choice.startswith("Guest") else choice.split("(")[-1].rstrip(")")
    if chosen_id != current:
        reset(chosen_id)
        st.rerun()
    if chosen_id:
        with st.expander("My cards", expanded=False):
            for c in bot.bank.get_cards(chosen_id):
                st.write(f"{c['type']} {c['network']} XX{c['last4']}: **{c['status']}**"
                         f"{' · intl ✅' if c['international_enabled'] else ''}")
    if st.button("🧹 New conversation", use_container_width=True):
        reset(chosen_id)
        st.rerun()
    st.divider()
    stats_path = PROCESSED_DIR / "kb_stats.json"
    if stats_path.exists():
        stats = json.loads(stats_path.read_text(encoding="utf-8"))
        st.metric("Knowledge-base chunks", stats["total_chunks"])
        st.caption(f"{stats['documents']} documents · RBI FAQs, RBI Master Direction (KYC), "
                   "customer-liability circular, bank procedures")
    st.caption(f"LLM: `{settings.llm_model}`" if bot.llm else "⚠️ No GROQ_API_KEY: extractive mode")
    st.caption("Demo project. Not financial advice. Never share OTP/PIN/CVV.")

tab_chat, tab_monitor, tab_eval = st.tabs(["💬 Assistant", "📊 Monitoring", "🧪 Evaluation"])


def render_assistant(msg: dict, key: str) -> None:
    meta = msg.get("meta", {})
    st.markdown(msg["content"])
    chips = [ROUTE_BADGE.get(meta.get("route"), meta.get("route", ""))]
    g = meta.get("guardrails", {})
    if g.get("pii_found"):
        chips.append(f"🔒 PII masked: {', '.join(sorted(set(g['pii_found'])))}")
    if g.get("repaired"):
        chips.append("🩹 auto-corrected")
    if meta.get("latency_ms") is not None:
        chips.append(f"⏱ {meta['latency_ms'] / 1000:.1f}s")
    st.caption(" · ".join(c for c in chips if c))
    if meta.get("sources"):
        with st.expander(f"Sources ({len(meta['sources'])})"):
            for s in meta["sources"]:
                label = f"**[{s['n']}] {s['title']}**" + (f" › {s['section']}" if s["section"] else "")
                st.markdown(label + (f"  \n_as on {s['updated']}_" if s["updated"] else ""))
                st.caption(s["snippet"] + "…")
                if s["url"].startswith("http"):
                    st.markdown(f"[Open source]({s['url']})")
    if meta.get("interaction_id"):
        c1, c2, _ = st.columns([1, 1, 10])
        if c1.button("👍", key=f"up{key}"):
            bot.audit.feedback(meta["interaction_id"], 1)
            st.toast("Thanks for the feedback!")
        if c2.button("👎", key=f"down{key}"):
            bot.audit.feedback(meta["interaction_id"], -1)
            st.toast("Thanks, we'll use this to improve.")


with tab_chat:
    if not st.session_state.messages:
        st.markdown("#### Try asking")
        cols = st.columns(3)
        for i, ex in enumerate(EXAMPLES):
            if cols[i % 3].button(ex, key=f"ex{i}", use_container_width=True):
                st.session_state.queued = ex
                st.rerun()

    for i, msg in enumerate(st.session_state.messages):
        with st.chat_message(msg["role"]):
            if msg["role"] == "assistant":
                render_assistant(msg, str(i))
            else:
                st.markdown(msg["content"])

    last = st.session_state.messages[-1] if st.session_state.messages else None
    if last and last["role"] == "assistant" and last.get("meta", {}).get("awaiting") == "confirm":
        c1, c2, _ = st.columns([1, 1, 6])
        if c1.button("✅ Yes, proceed", type="primary"):
            st.session_state.queued = "yes"
            st.rerun()
        if c2.button("✖ Cancel"):
            st.session_state.queued = "no"
            st.rerun()

    prompt = st.chat_input("Ask about banking rules, your account, or a calculation…")
    prompt = prompt or st.session_state.queued
    st.session_state.queued = None
    if prompt:
        st.session_state.messages.append({"role": "user", "content": prompt})
        with st.chat_message("user"):
            st.markdown(prompt)
        with st.chat_message("assistant"):
            with st.spinner("Thinking…"):
                resp = bot.chat(prompt, st.session_state.session)
            meta = resp.to_dict()
            msg = {"role": "assistant", "content": resp.answer, "meta": meta}
            st.session_state.messages.append(msg)
            render_assistant(msg, str(len(st.session_state.messages)))
        if resp.awaiting == "confirm":
            st.rerun()

with tab_monitor:
    st.subheader("Live operational metrics (from the audit log)")
    summary = bot.audit.summary()
    if not summary.get("total"):
        st.info("No interactions logged yet.")
    else:
        c = st.columns(6)
        c[0].metric("Interactions", summary["total"])
        c[1].metric("Refusal rate", f"{summary['refusal_rate']:.0%}")
        c[2].metric("Blocked attacks", summary["blocked"])
        c[3].metric("PII detected", summary["pii_detected"])
        c[4].metric("p50 latency", f"{(summary['latency_p50_ms'] or 0) / 1000:.1f}s")
        c[5].metric("Feedback avg", summary["feedback_avg"] if summary["feedback_avg"] is not None else "–")
        st.bar_chart(summary["by_route"], horizontal=True)
        st.caption("Recent interactions (PII-masked)")
        rows = bot.audit.recent(25)
        st.dataframe([{k: r[k] for k in ("ts", "route", "intent", "masked_query", "refused", "blocked_reason",
                                          "latency_ms", "prompt_tokens", "completion_tokens")} for r in rows],
                     use_container_width=True, hide_index=True)

with tab_eval:
    st.subheader("Offline evaluation reports")
    found = False
    for name in ("retrieval_eval.md", "e2e_eval.md"):
        path = REPORTS_DIR / name
        if path.exists():
            found = True
            st.markdown(path.read_text(encoding="utf-8"))
            st.divider()
    router = REPORTS_DIR / "router_eval.json"
    if router.exists():
        found = True
        st.markdown("### Intent router")
        st.json(json.loads(router.read_text(encoding="utf-8")))
    if not found:
        st.info("Run `python scripts/evaluate_retrieval.py` and `python scripts/evaluate_e2e.py` to generate reports.")
