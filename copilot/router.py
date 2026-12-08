"""
Intent router: a cheap, fast classifier that runs before any LLM call.

    message ─► embedding (bge-small, already loaded for retrieval) ─► logistic regression
            ─► fine intent (e.g. block_card) ─► route (knowledge | action | calculator | smalltalk | out_of_scope)

Why a trained classifier and not "ask the LLM"? ~5 ms on CPU, zero API cost, deterministic,
measurable (accuracy / F1 on a held-out set), and it gives the first layer of out-of-scope
defence before retrieval. Low-confidence predictions fall back to the knowledge route,
whose own guardrails can still refuse.
"""

from __future__ import annotations

from dataclasses import dataclass

import joblib
import numpy as np

from copilot.config import ROUTER_PATH, settings

# fine intent -> route
ACTION_INTENTS = {
    "check_current_balance_on_card": "get_balance",
    "check_recent_transactions": "get_transactions",
    "block_card": "block_card",
    "activate_card_international_usage": "set_international_usage",
    "dispute_ATM_withdrawal": "raise_dispute",
    "report_fraud": "report_fraud",
    "check_loan_payments": "get_loan_summary",
    "check_mortgage_payments": "get_loan_summary",
    "human_agent": "escalate_to_human",
}
CALCULATOR_INTENTS = {"calc_emi", "calc_fd", "calc_rd", "calc_eligibility"}
ROUTES = ("knowledge", "action", "calculator", "smalltalk", "out_of_scope")


def route_of(intent: str) -> str:
    if intent in ACTION_INTENTS:
        return "action"
    if intent in CALCULATOR_INTENTS:
        return "calculator"
    if intent in ("smalltalk", "out_of_scope"):
        return intent
    return "knowledge"


@dataclass
class RouteDecision:
    route: str
    intent: str
    confidence: float
    tool: str | None = None
    low_confidence: bool = False


class IntentRouter:
    def __init__(self, embedder, path=ROUTER_PATH):
        bundle = joblib.load(path)
        self.clf = bundle["model"]
        self.classes: list[str] = list(self.clf.classes_)
        self.embedder = embedder
        if bundle.get("embedding_model") != embedder.model_name:
            raise RuntimeError("Router was trained with a different embedding model; retrain it.")

    def predict(self, text: str) -> RouteDecision:
        vec = self.embedder.embed_queries([text])
        probs = self.clf.predict_proba(vec)[0]
        best = int(np.argmax(probs))
        intent = self.classes[best]
        route = route_of(intent)
        # Route-level confidence: sum probabilities of intents sharing the route.
        route_conf = float(sum(p for c, p in zip(self.classes, probs) if route_of(c) == route))
        low = route_conf < settings.router_min_confidence
        if low and route in ("action", "calculator", "smalltalk"):
            # unsure -> safest useful default is the guarded knowledge path
            return RouteDecision("knowledge", intent, route_conf, None, True)
        return RouteDecision(route, intent, route_conf, ACTION_INTENTS.get(intent), low)
