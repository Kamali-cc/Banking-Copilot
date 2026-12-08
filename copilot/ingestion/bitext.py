"""
Bitext retail-banking dataset -> (a) "how-to" procedure documents for the KB and
(b) labelled utterances for the intent router.

Bitext has ~1,000 paraphrased answers per intent. Indexing all of them would flood
retrieval with near-duplicates, so for each intent we keep the single *medoid*
answer (the one closest to the TF-IDF centroid of its intent) and replace the
dataset's {{placeholders}} with neutral wording.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from copilot.ingestion.schema import Chunk

CATEGORY_MAP = {
    "CARD": "Cards & ATMs", "ATM": "Cards & ATMs", "LOAN": "Loans & Credit", "ACCOUNT": "Accounts",
    "FIND": "Branches & ATMs", "CONTACT": "Customer Support", "TRANSFER": "Payments & Transfers",
    "PASSWORD": "Digital Banking", "FEES": "Fees & Charges",
}

CANONICAL_QUESTION = {
    "activate_card": "How do I activate my new card?",
    "activate_card_international_usage": "How do I enable my card for international usage?",
    "apply_for_loan": "How do I apply for a loan?",
    "apply_for_mortgage": "How do I apply for a home loan / mortgage?",
    "block_card": "How do I block my card if it is lost or stolen?",
    "cancel_card": "How do I cancel my card?",
    "cancel_loan": "How do I cancel a loan application or close a loan?",
    "cancel_mortgage": "How do I cancel or close my mortgage?",
    "cancel_transfer": "How do I cancel a money transfer?",
    "check_card_annual_fee": "How do I check my card's annual fee?",
    "check_current_balance_on_card": "How do I check the current balance on my card?",
    "check_fees": "How do I check the fees and charges on my account?",
    "check_loan_payments": "How do I check my loan payments?",
    "check_mortgage_payments": "How do I check my mortgage payments?",
    "check_recent_transactions": "How do I check my recent transactions?",
    "close_account": "How do I close my bank account?",
    "create_account": "How do I open a new bank account?",
    "customer_service": "How do I contact customer service?",
    "dispute_ATM_withdrawal": "How do I dispute a failed or incorrect ATM withdrawal?",
    "find_ATM": "How do I find the nearest ATM?",
    "find_branch": "How do I find a bank branch near me?",
    "get_password": "I forgot my net banking password. How do I recover it?",
    "human_agent": "How can I speak to a human agent?",
    "make_transfer": "How do I transfer money to another account?",
    "recover_swallowed_card": "The ATM swallowed my card. How do I get it back?",
    "set_up_password": "How do I set up or change my net banking password?",
}

PLACEHOLDER_WORDING = {
    "customer support phone number": "the customer care number printed on the back of your card / on the bank's website",
    "customer service phone number": "the customer care number on the bank's website",
    "company website url": "the bank's official website",
    "bank website url": "the bank's official website",
    "company website": "the bank's official website",
    "customer support working hours": "customer support working hours",
    "customer service working hours": "customer service working hours",
    "credit card": "card",
    "banking app": "the bank's mobile banking app",
    "bank app": "the bank's mobile banking app",
    "bank name": "your bank",
    "company name": "your bank",
}


def _fill_placeholders(text: str) -> str:
    def repl(match: re.Match) -> str:
        key = match.group(1).strip().lower()
        if key in PLACEHOLDER_WORDING:
            return PLACEHOLDER_WORDING[key]
        if "email" in key:
            return "the bank's official customer-care e-mail"
        if any(w in key for w in ("number", "password", "username", "name")):
            return f"your {key}"
        return key  # "Account Settings" -> "account settings"
    return re.sub(r"\{\{([^}]+)\}\}", repl, text)


def medoid_answers(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for intent, group in df.groupby("intent"):
        responses = group["response"].tolist()
        vec = TfidfVectorizer(stop_words="english").fit(responses)
        mat = vec.transform(responses)
        centroid = np.asarray(mat.mean(axis=0))
        sims = (mat @ centroid.T).ravel()
        # prefer typical answers with few placeholders
        penalty = np.array([r.count("{{") for r in responses]) * 0.01
        best = int(np.argmax(sims - penalty))
        rows.append({"intent": intent, "category": group["category"].iloc[0], "response": responses[best]})
    return pd.DataFrame(rows)


def load_procedure_chunks(parquet_path: str) -> list[Chunk]:
    df = pd.read_parquet(parquet_path)
    chunks = []
    for row in medoid_answers(df).itertuples():
        answer = _fill_placeholders(row.response.strip())
        question = CANONICAL_QUESTION.get(row.intent, row.intent.replace("_", " ").capitalize() + "?")
        chunks.append(Chunk(
            text=f"Q: {question}\nA: {answer}",
            title="General banking procedures",
            source="Bank procedures (Bitext)",
            url="https://huggingface.co/datasets/bitext/Bitext-retail-banking-llm-chatbot-training-dataset",
            section=row.intent, doc_type="procedure",
            category=CATEGORY_MAP.get(row.category, "General"), question=question))
    return chunks
