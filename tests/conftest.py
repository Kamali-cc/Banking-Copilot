"""Test doubles so the orchestrator and API can be tested without models or API keys."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from copilot.audit import AuditLog  # noqa: E402
from copilot.ingestion.schema import Chunk  # noqa: E402
from copilot.retrieval.hybrid import RetrievedChunk  # noqa: E402
from copilot.router import ACTION_INTENTS, RouteDecision, route_of  # noqa: E402
from copilot.tools.mock_bank import MockBank  # noqa: E402

KB = [
    Chunk(text="Q: What are NEFT timings?\nA: NEFT is available 24x7x365.", title="NEFT", source="RBI FAQ",
          question="What are NEFT timings?", updated="November 20, 2026"),
    Chunk(text="Q: What is the deposit insurance limit?\nA: Each depositor is insured up to ₹5 lakh.",
          title="Deposit Insurance", source="RBI FAQ", question="What is the deposit insurance limit?"),
]


class StubRetriever:
    chunks = KB

    def search(self, query, top_k=5, mode="hybrid_rerank", categories=None):
        return self.search_multi([query], query, top_k)

    def search_multi(self, queries, rerank_query, top_k=5, rerank=True):
        q = rerank_query.lower()
        if "neft" in q:
            return [RetrievedChunk(KB[0], 5.0), RetrievedChunk(KB[1], -6.0)]
        if "insur" in q or "deposit" in q:
            return [RetrievedChunk(KB[1], 4.0), RetrievedChunk(KB[0], -7.0)]
        return [RetrievedChunk(KB[0], -11.0)]


class StubRouter:
    RULES = [("balance", "check_current_balance_on_card"), ("block", "block_card"), ("emi", "calc_emi"),
             ("hello", "smalltalk"), ("weather", "out_of_scope"), ("cricket", "out_of_scope")]

    def predict(self, text):
        t = text.lower()
        intent = next((i for k, i in self.RULES if k in t), "banking_info")
        return RouteDecision(route_of(intent), intent, 0.95, ACTION_INTENTS.get(intent))


class StubLLM:
    total_prompt_tokens = 0
    total_completion_tokens = 0

    def __init__(self, answer="NEFT is available 24x7x365 [1]."):
        self.answer = answer
        self.calls = []

    def chat(self, messages, model=None, json_mode=False, **kw):
        from copilot.llm import LLMResult
        self.calls.append(messages)
        self.total_prompt_tokens += 100
        if json_mode and "search queries" in messages[0]["content"]:
            last = messages[-1]["content"].split("Latest message: ")[-1]
            return LLMResult('{"standalone_question": "%s", "search_queries": []}' % last, "stub")
        if json_mode:
            return LLMResult('{"calculator": "emi", "principal": 2500000, "annual_rate": 8.5, "tenure_months": 240}',
                             "stub")
        return LLMResult(self.answer, "stub")

    def classify_injection(self, text):
        return 0.0


@pytest.fixture()
def make_bot(tmp_path):
    from copilot.assistant import BankingCopilot

    def factory(llm=None):
        return BankingCopilot(retriever=StubRetriever(), router=StubRouter(), llm=llm, use_llm=False,
                              bank=MockBank(tmp_path / "bank.db"), audit=AuditLog(tmp_path / "audit.db"))
    return factory
