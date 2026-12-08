"""Conversation-aware query rewriting + expansion.

Fixes two real failure modes of naive RAG:
1. Follow-ups ("what about for NRIs?") are meaningless without the history.
2. Customers speak colloquially ("money stolen online") while regulations use formal terms
   ("unauthorised electronic banking transactions"): vocabulary mismatch kills recall.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field

from copilot.config import settings
from copilot.llm import LLMClient, LLMUnavailable
from copilot.prompts import QUERY_REWRITE_SYSTEM


@dataclass
class RewrittenQuery:
    standalone_question: str
    search_queries: list[str] = field(default_factory=list)
    used_llm: bool = False

    @property
    def all_queries(self) -> list[str]:
        return [self.standalone_question, *self.search_queries]


def rewrite_query(question: str, history: list[dict] | None, llm: LLMClient | None) -> RewrittenQuery:
    if llm is None:
        return RewrittenQuery(question)
    turns = (history or [])[-settings.max_history_turns:]
    history_txt = "\n".join(f"{t['role']}: {t['content'][:400]}" for t in turns) or "(none)"
    messages = [
        {"role": "system", "content": QUERY_REWRITE_SYSTEM},
        {"role": "user", "content": f"History:\n{history_txt}\n\nLatest message: {question}"},
    ]
    try:
        data = llm.chat(messages, model=settings.llm_fast_model, json_mode=True, max_tokens=400).json()
        standalone = str(data.get("standalone_question") or question).strip()
        queries = [str(q).strip() for q in data.get("search_queries", []) if str(q).strip()][:3]
        return RewrittenQuery(standalone, queries, used_llm=True)
    except (LLMUnavailable, json.JSONDecodeError, KeyError, TypeError, AttributeError):
        return RewrittenQuery(question)  # degrade gracefully to the raw question
