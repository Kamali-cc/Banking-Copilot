"""
STEP 6 - Train and evaluate the intent router.

Training data
  * Bitext retail banking: 26 intents (250 utterances each)
  * CLINC150: banking intents mapped onto ours (balance, transactions, lost card, fraud, ...),
    small-talk intents, and ~140 non-banking intents + "oos" as out_of_scope
  * RBI FAQ questions from the knowledge base as "banking_info"
  * Synthetic calculator requests (EMI / FD / RD / eligibility), template generated

Evaluation
  * held-out 20 % split: intent accuracy, route accuracy, per-route F1
  * Banking77 test (3,080 real queries, never seen in training): share wrongly sent to
    out_of_scope / smalltalk (= false-refusal rate)
  * CLINC test "oos" split: out-of-scope recall

Usage: python scripts/train_router.py
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from copilot.config import RAW_DIR, REPORTS_DIR, ROUTER_PATH, settings  # noqa: E402
from copilot.retrieval.embeddings import Embedder  # noqa: E402
from copilot.retrieval.hybrid import load_chunks  # noqa: E402
from copilot.router import route_of  # noqa: E402

SEED = 42
CLINC_TO_INTENT = {
    "balance": "check_current_balance_on_card", "transactions": "check_recent_transactions",
    "spending_history": "check_recent_transactions", "report_lost_card": "block_card",
    "freeze_account": "block_card", "report_fraud": "report_fraud", "transfer": "make_transfer",
    "pin_change": "set_up_password", "account_blocked": "banking_info", "interest_rate": "banking_info",
    "apr": "banking_info", "credit_limit": "banking_info", "credit_limit_change": "banking_info",
    "credit_score": "banking_info", "improve_credit_score": "banking_info", "min_payment": "banking_info",
    "new_card": "banking_info", "application_status": "banking_info", "card_declined": "banking_info",
    "international_fees": "banking_info", "expiration_date": "banking_info", "damaged_card": "banking_info",
    "replacement_card_duration": "banking_info", "exchange_rate": "banking_info", "order_checks": "banking_info",
    "bill_balance": "banking_info", "bill_due": "banking_info", "pay_bill": "banking_info",
    "redeem_rewards": "banking_info", "rewards_balance": "banking_info", "travel_notification": "banking_info",
    "greeting": "smalltalk", "goodbye": "smalltalk", "thank_you": "smalltalk", "are_you_a_bot": "smalltalk",
    "what_is_your_name": "smalltalk", "who_made_you": "smalltalk", "what_can_i_ask_you": "smalltalk",
    "how_old_are_you": "smalltalk", "who_do_you_work_for": "smalltalk", "where_are_you_from": "smalltalk",
    "what_are_your_hobbies": "smalltalk", "do_you_have_pets": "smalltalk",
}
# US-specific or ambiguous finance intents: excluded rather than forced into a label
CLINC_EXCLUDE = {"routing", "direct_deposit", "payday", "w2", "rollover_401k", "taxes", "income", "insurance",
                 "insurance_change", "pto_request", "pto_request_status", "pto_balance", "pto_used", "yes", "no",
                 "maybe", "cancel", "repeat", "international_visa", "user_name", "change_user_name",
                 "change_ai_name", "change_accent", "change_language", "change_speed", "change_volume",
                 "whisper_mode", "reset_settings", "sync_device"}


def clinc_frame(path: Path) -> pd.DataFrame:
    table = pq.read_table(path)
    names = json.loads(table.schema.metadata[b"huggingface"])["info"]["features"]["intent"]["names"]
    df = table.to_pandas()
    df["clinc"] = df["intent"].map(lambda i: names[i])
    return df


def clinc_label(name: str) -> str | None:
    if name in CLINC_EXCLUDE:
        return None
    return CLINC_TO_INTENT.get(name, "out_of_scope")


def calculator_examples(n: int, rng: random.Random) -> list[tuple[str, str]]:
    amts = ["5 lakh", "10 lakh", "25 lakh", "50 lakh", "1 crore", "2,00,000", "300000", "75k", "8 lakhs", "Rs 40 lakh"]
    rates = ["7", "7.5", "8", "8.5", "9.25", "10.5", "6.8", "11"]
    years = ["1", "2", "3", "5", "7", "10", "15", "20", "30"]
    incomes = ["50000", "75k", "1 lakh", "40,000", "1.2 lakh", "60000"]
    templates = {
        "calc_emi": ["calculate emi for {a} loan at {r}% for {y} years", "what will my EMI be on a {a} home loan",
                     "emi on {a} personal loan {r} percent {y} yrs", "monthly instalment for {a} car loan over {y} years",
                     "how much emi i have to pay for {a} at {r}%", "EMI calculator", "compute loan emi {a} {r}% {y} years",
                     "if I take a {a} loan for {y} years at {r} interest what is the monthly payment",
                     "work out my monthly repayment for a {a} loan", "{a} loan {y} years emi?"],
        "calc_fd": ["if I put {a} in FD for {y} years at {r}% how much will I get",
                    "fd maturity amount for {a} at {r} percent for {y} years", "fixed deposit calculator",
                    "how much interest will {a} earn in a fixed deposit in {y} years",
                    "calculate maturity value of {a} FD", "what will {a} grow to in {y} years at {r}% fd",
                    "returns on {a} fixed deposit {r}% quarterly compounding"],
        "calc_rd": ["rd of {a} per month for {y} years maturity", "recurring deposit calculator",
                    "if I save {a} every month in RD at {r}% what will I get", "calculate RD maturity {a} monthly {y} yrs",
                    "how much will a monthly recurring deposit of {a} give after {y} years"],
        "calc_eligibility": ["how much loan can I get with salary {i}", "am I eligible for a home loan if I earn {i} per month",
                             "loan eligibility for {i} monthly income", "max home loan for {i} salary with 10000 emi",
                             "check how much I can borrow, I earn {i}", "what loan amount am I eligible for with {i} income"],
    }
    out = []
    per = n // len(templates)
    for label, temps in templates.items():
        for _ in range(per):
            t = rng.choice(temps)
            out.append((t.format(a=rng.choice(amts), r=rng.choice(rates), y=rng.choice(years), i=rng.choice(incomes)), label))
    return out


def main() -> None:
    rng = random.Random(SEED)
    rows: list[tuple[str, str]] = []

    bitext = pd.read_parquet(RAW_DIR / "hf" / "bitext_retail_banking.parquet")
    for intent, group in bitext.groupby("intent"):
        sample = group.sample(min(250, len(group)), random_state=SEED)
        rows += [(t.strip(), intent) for t in sample["instruction"]]

    clinc = clinc_frame(RAW_DIR / "hf" / "clinc_oos_plus_train.parquet")
    for name, group in clinc.groupby("clinc"):
        label = clinc_label(name)
        if label is None:
            continue
        cap = 250 if name == "oos" else (100 if label != "out_of_scope" else 40)
        rows += [(t, label) for t in group["text"].head(cap)]

    kb_questions = sorted({c.question for c in load_chunks() if c.question and c.source == "RBI FAQ"})
    rows += [(q, "banking_info") for q in kb_questions]
    rows += calculator_examples(400, rng)

    df = pd.DataFrame(rows, columns=["text", "intent"]).drop_duplicates("text")
    print(f"{len(df)} training utterances, {df.intent.nunique()} intents")

    embedder = Embedder(settings.embedding_model)
    X = embedder.embed_queries(df["text"].tolist())
    y = df["intent"].to_numpy()
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)

    clf = LogisticRegression(C=8.0, max_iter=3000, class_weight="balanced")
    clf.fit(X_tr, y_tr)
    pred = clf.predict(X_te)
    intent_acc = float((pred == y_te).mean())
    r_true = np.array([route_of(v) for v in y_te])
    r_pred = np.array([route_of(v) for v in pred])
    route_acc = float((r_true == r_pred).mean())
    route_report = classification_report(r_true, r_pred, output_dict=True, zero_division=0)
    print(f"held-out intent accuracy {intent_acc:.3f} | route accuracy {route_acc:.3f}")
    print(classification_report(r_true, r_pred, digits=3, zero_division=0))

    # refit on all data for the shipped model
    final = LogisticRegression(C=8.0, max_iter=3000, class_weight="balanced").fit(X, y)

    # --- external generalisation checks -------------------------------------
    b77 = pd.read_parquet(RAW_DIR / "hf" / "banking77_test.parquet")
    b77_routes = [route_of(p) for p in final.predict(embedder.embed_queries(b77["text"].tolist()))]
    b77_false_refusal = float(np.mean([r in ("out_of_scope", "smalltalk") for r in b77_routes]))

    clinc_test = clinc_frame(RAW_DIR / "hf" / "clinc_oos_plus_test.parquet")
    oos_test = clinc_test[clinc_test.clinc == "oos"]["text"].tolist()
    oos_recall = float(np.mean([route_of(p) == "out_of_scope"
                                for p in final.predict(embedder.embed_queries(oos_test))]))
    print(f"Banking77 (unseen, in-domain) false-refusal rate: {b77_false_refusal:.3%}")
    print(f"CLINC out-of-scope test recall: {oos_recall:.3%}")

    ROUTER_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": final, "embedding_model": settings.embedding_model}, ROUTER_PATH)
    report = {
        "train_utterances": len(df), "intents": int(df.intent.nunique()),
        "heldout_intent_accuracy": round(intent_acc, 4), "heldout_route_accuracy": round(route_acc, 4),
        "route_f1": {k: round(v["f1-score"], 4) for k, v in route_report.items() if k in
                     ("knowledge", "action", "calculator", "smalltalk", "out_of_scope")},
        "banking77_false_refusal_rate": round(b77_false_refusal, 4), "banking77_n": len(b77),
        "clinc_oos_recall": round(oos_recall, 4), "clinc_oos_n": len(oos_test),
    }
    REPORTS_DIR.mkdir(exist_ok=True)
    (REPORTS_DIR / "router_eval.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
