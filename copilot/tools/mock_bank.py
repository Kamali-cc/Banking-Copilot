"""
Mock core-banking system (SQLite) standing in for the bank's real APIs (CBS, card
management, CRM ticketing). All customers and numbers are synthetic.

Design rules that mirror production:
* every function is scoped to the authenticated customer_id: no cross-customer access
* only masked identifiers (last 4 digits) ever leave this module
* state-changing operations are separate functions that the orchestrator calls only
  after explicit customer confirmation, and each one writes an audit ticket
"""

from __future__ import annotations

import random
import sqlite3
import threading
from datetime import datetime, timedelta
from pathlib import Path

from copilot.config import RUNTIME_DIR

DB_PATH = RUNTIME_DIR / "mock_bank.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS customers (id TEXT PRIMARY KEY, name TEXT, segment TEXT, city TEXT);
CREATE TABLE IF NOT EXISTS accounts (id TEXT PRIMARY KEY, customer_id TEXT, type TEXT, last4 TEXT,
    balance REAL, currency TEXT DEFAULT 'INR');
CREATE TABLE IF NOT EXISTS cards (id TEXT PRIMARY KEY, customer_id TEXT, account_id TEXT, type TEXT,
    network TEXT, last4 TEXT, status TEXT, international_enabled INTEGER);
CREATE TABLE IF NOT EXISTS transactions (id TEXT PRIMARY KEY, account_id TEXT, ts TEXT, description TEXT,
    amount REAL, direction TEXT, channel TEXT);
CREATE TABLE IF NOT EXISTS loans (id TEXT PRIMARY KEY, customer_id TEXT, type TEXT, sanctioned REAL,
    outstanding REAL, emi REAL, annual_rate REAL, next_due TEXT, emis_remaining INTEGER);
CREATE TABLE IF NOT EXISTS tickets (id TEXT PRIMARY KEY, customer_id TEXT, kind TEXT, reference TEXT,
    summary TEXT, status TEXT, created_at TEXT);
"""

DEMO_CUSTOMERS = [
    ("CUST001", "Asha Verma", "Salaried", "Bengaluru"),
    ("CUST002", "Rahul Nair", "Self-employed", "Kochi"),
    ("CUST003", "Meera Iyer", "Senior citizen", "Chennai"),
]

MERCHANTS = [("UPI/Swiggy", "UPI"), ("UPI/Zepto", "UPI"), ("POS/Reliance Fresh", "POS"), ("ATM WDL", "ATM"),
             ("NEFT/Salary credit", "NEFT"), ("UPI/Electricity bill", "UPI"), ("ECOM/Amazon", "ECOM"),
             ("IMPS/Rent transfer", "IMPS"), ("POS/Indian Oil", "POS"), ("UPI/Friend transfer", "UPI"),
             ("ECOM/IRCTC", "ECOM"), ("NACH/Mutual fund SIP", "NACH")]


class MockBank:
    def __init__(self, db_path: Path = DB_PATH):
        db_path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(db_path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.lock = threading.Lock()
        self.conn.executescript(SCHEMA)
        if not self.conn.execute("SELECT 1 FROM customers LIMIT 1").fetchone():
            self._seed()

    # ------------------------------------------------------------------ seed
    def _seed(self, seed: int = 7) -> None:
        rng = random.Random(seed)
        now = datetime.now()
        with self.lock, self.conn:
            for idx, (cid, name, segment, city) in enumerate(DEMO_CUSTOMERS, 1):
                self.conn.execute("INSERT INTO customers VALUES (?,?,?,?)", (cid, name, segment, city))
                acc_id = f"ACC{idx:03d}"
                balance = rng.randint(25_000, 4_00_000) + rng.random()
                self.conn.execute("INSERT INTO accounts VALUES (?,?,?,?,?,?)",
                                  (acc_id, cid, "Savings", f"{rng.randint(1000, 9999)}", round(balance, 2), "INR"))
                self.conn.execute("INSERT INTO cards VALUES (?,?,?,?,?,?,?,?)",
                                  (f"CRD{idx}D", cid, acc_id, "Debit", "RuPay", f"{rng.randint(1000, 9999)}", "ACTIVE", 0))
                self.conn.execute("INSERT INTO cards VALUES (?,?,?,?,?,?,?,?)",
                                  (f"CRD{idx}C", cid, acc_id, "Credit", "Visa", f"{rng.randint(1000, 9999)}", "ACTIVE", 1))
                for t in range(40):
                    desc, channel = rng.choice(MERCHANTS)
                    credit = desc.startswith("NEFT/Salary")
                    amount = rng.randint(40_000, 1_20_000) if credit else rng.choice(
                        [rng.randint(80, 2_500), rng.randint(2_500, 15_000)])
                    ts = now - timedelta(days=rng.randint(0, 45), minutes=rng.randint(0, 1440))
                    self.conn.execute("INSERT INTO transactions VALUES (?,?,?,?,?,?,?)",
                                      (f"TXN{idx}{t:03d}", acc_id, ts.isoformat(timespec="minutes"), desc,
                                       float(amount), "CR" if credit else "DR", channel))
                if segment != "Senior citizen":
                    sanctioned = rng.choice([15_00_000, 35_00_000, 60_00_000])
                    self.conn.execute("INSERT INTO loans VALUES (?,?,?,?,?,?,?,?,?)",
                                      (f"LN{idx:03d}", cid, "Home Loan", sanctioned, round(sanctioned * 0.72, 2),
                                       round(sanctioned * 0.0087, 2), 8.6,
                                       (now + timedelta(days=rng.randint(2, 25))).date().isoformat(), 168))

    # ------------------------------------------------------------ read-only
    def customer(self, customer_id: str) -> dict | None:
        row = self.conn.execute("SELECT * FROM customers WHERE id=?", (customer_id,)).fetchone()
        return dict(row) if row else None

    def list_customers(self) -> list[dict]:
        return [dict(r) for r in self.conn.execute("SELECT id, name, segment FROM customers ORDER BY id")]

    def get_balance(self, customer_id: str) -> list[dict]:
        rows = self.conn.execute("SELECT type, last4, balance, currency FROM accounts WHERE customer_id=?",
                                 (customer_id,)).fetchall()
        return [{"account": f"{r['type']} XX{r['last4']}", "balance": r["balance"], "currency": r["currency"]}
                for r in rows]

    def get_transactions(self, customer_id: str, limit: int = 5) -> list[dict]:
        rows = self.conn.execute(
            """SELECT t.id, t.ts, t.description, t.amount, t.direction, t.channel FROM transactions t
               JOIN accounts a ON a.id = t.account_id WHERE a.customer_id=? ORDER BY t.ts DESC LIMIT ?""",
            (customer_id, limit)).fetchall()
        return [dict(r) for r in rows]

    def get_cards(self, customer_id: str) -> list[dict]:
        rows = self.conn.execute("SELECT id, type, network, last4, status, international_enabled FROM cards "
                                 "WHERE customer_id=? ORDER BY type DESC", (customer_id,)).fetchall()
        return [dict(r) for r in rows]

    def get_loans(self, customer_id: str) -> list[dict]:
        rows = self.conn.execute("SELECT id, type, sanctioned, outstanding, emi, annual_rate, next_due, "
                                 "emis_remaining FROM loans WHERE customer_id=?", (customer_id,)).fetchall()
        return [dict(r) for r in rows]

    def get_tickets(self, customer_id: str) -> list[dict]:
        rows = self.conn.execute("SELECT * FROM tickets WHERE customer_id=? ORDER BY created_at DESC",
                                 (customer_id,)).fetchall()
        return [dict(r) for r in rows]

    # ------------------------------------------------------- state-changing
    def _ticket(self, customer_id: str, kind: str, reference: str, summary: str) -> str:
        ticket_id = f"TKT{datetime.now().strftime('%y%m%d%H%M%S')}{random.randint(10, 99)}"
        self.conn.execute("INSERT INTO tickets VALUES (?,?,?,?,?,?,?)",
                          (ticket_id, customer_id, kind, reference, summary, "OPEN",
                           datetime.now().isoformat(timespec="seconds")))
        return ticket_id

    def _own_card(self, customer_id: str, card_id: str) -> sqlite3.Row:
        row = self.conn.execute("SELECT * FROM cards WHERE id=? AND customer_id=?", (card_id, customer_id)).fetchone()
        if not row:
            raise PermissionError("card does not belong to this customer")
        return row

    def block_card(self, customer_id: str, card_id: str, reason: str = "customer request") -> dict:
        with self.lock, self.conn:
            card = self._own_card(customer_id, card_id)
            self.conn.execute("UPDATE cards SET status='BLOCKED' WHERE id=?", (card_id,))
            ticket = self._ticket(customer_id, "CARD_BLOCK", card_id, f"{card['type']} card XX{card['last4']} "
                                  f"blocked: {reason}")
        return {"card": f"{card['type']} XX{card['last4']}", "status": "BLOCKED", "ticket": ticket}

    def set_international_usage(self, customer_id: str, card_id: str, enabled: bool) -> dict:
        with self.lock, self.conn:
            card = self._own_card(customer_id, card_id)
            self.conn.execute("UPDATE cards SET international_enabled=? WHERE id=?", (int(enabled), card_id))
            ticket = self._ticket(customer_id, "CARD_CONTROL", card_id,
                                  f"International usage {'enabled' if enabled else 'disabled'}")
        return {"card": f"{card['type']} XX{card['last4']}", "international_enabled": enabled, "ticket": ticket}

    def raise_dispute(self, customer_id: str, transaction_id: str, reason: str) -> dict:
        with self.lock, self.conn:
            txn = self.conn.execute(
                """SELECT t.* FROM transactions t JOIN accounts a ON a.id=t.account_id
                   WHERE t.id=? AND a.customer_id=?""", (transaction_id, customer_id)).fetchone()
            if not txn:
                raise PermissionError("transaction not found for this customer")
            ticket = self._ticket(customer_id, "DISPUTE", transaction_id,
                                  f"Dispute {txn['description']} ₹{txn['amount']:.2f} on {txn['ts'][:10]}: {reason}")
        return {"transaction": dict(txn), "ticket": ticket}

    def escalate(self, customer_id: str, summary: str) -> dict:
        with self.lock, self.conn:
            ticket = self._ticket(customer_id, "HUMAN_HANDOFF", "-", summary)
        return {"ticket": ticket, "eta": "A support officer will contact you within 4 working hours."}
