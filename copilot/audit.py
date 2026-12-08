"""
Audit trail + feedback store (SQLite). Banks must be able to reconstruct why an
assistant said what it said: query (PII-masked), route, retrieved passages, guardrail
decisions, model, tokens and latency are recorded for every turn.

Only masked text is ever written here.
"""

from __future__ import annotations

import json
import sqlite3
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path

from copilot.config import RUNTIME_DIR

AUDIT_DB = RUNTIME_DIR / "audit.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS interactions (
    id TEXT PRIMARY KEY, ts TEXT, session_id TEXT, customer_id TEXT,
    route TEXT, intent TEXT, route_confidence REAL,
    masked_query TEXT, rewritten_query TEXT,
    retrieved TEXT, top_score REAL,
    answer TEXT, refused INTEGER, blocked_reason TEXT,
    pii_types TEXT, injection_score REAL, output_issues TEXT,
    model TEXT, prompt_tokens INTEGER, completion_tokens INTEGER, latency_ms INTEGER
);
CREATE TABLE IF NOT EXISTS feedback (
    interaction_id TEXT, ts TEXT, rating INTEGER, comment TEXT
);
"""


class AuditLog:
    def __init__(self, path: Path = AUDIT_DB):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.conn = sqlite3.connect(str(path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.executescript(SCHEMA)
        self.lock = threading.Lock()

    def log(self, **record) -> str:
        interaction_id = record.pop("id", None) or uuid.uuid4().hex[:12]
        cols = ["id", "ts", "session_id", "customer_id", "route", "intent", "route_confidence", "masked_query",
                "rewritten_query", "retrieved", "top_score", "answer", "refused", "blocked_reason", "pii_types",
                "injection_score", "output_issues", "model", "prompt_tokens", "completion_tokens", "latency_ms"]
        record["ts"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
        for key in ("retrieved", "pii_types", "output_issues"):
            if not isinstance(record.get(key), (str, type(None))):
                record[key] = json.dumps(record[key])
        values = [interaction_id] + [record.get(c) for c in cols[1:]]
        with self.lock, self.conn:
            self.conn.execute(f"INSERT INTO interactions ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})",
                              values)
        return interaction_id

    def feedback(self, interaction_id: str, rating: int, comment: str = "") -> None:
        with self.lock, self.conn:
            self.conn.execute("INSERT INTO feedback VALUES (?,?,?,?)",
                              (interaction_id, datetime.now(timezone.utc).isoformat(timespec="seconds"),
                               int(rating), comment[:500]))

    def recent(self, limit: int = 50) -> list[dict]:
        rows = self.conn.execute("SELECT * FROM interactions ORDER BY ts DESC LIMIT ?", (limit,)).fetchall()
        return [dict(r) for r in rows]

    def summary(self) -> dict:
        q = self.conn.execute
        total = q("SELECT COUNT(*) FROM interactions").fetchone()[0]
        if not total:
            return {"total": 0}
        by_route = {r[0]: r[1] for r in q("SELECT route, COUNT(*) FROM interactions GROUP BY route")}
        lat = [r[0] for r in q("SELECT latency_ms FROM interactions WHERE latency_ms IS NOT NULL ORDER BY latency_ms")]
        fb = q("SELECT AVG(rating), COUNT(*) FROM feedback").fetchone()
        return {
            "total": total,
            "by_route": by_route,
            "refusal_rate": round(q("SELECT AVG(refused) FROM interactions").fetchone()[0] or 0, 3),
            "blocked": q("SELECT COUNT(*) FROM interactions WHERE blocked_reason IS NOT NULL").fetchone()[0],
            "pii_detected": q("SELECT COUNT(*) FROM interactions WHERE pii_types NOT IN ('[]','') "
                              "AND pii_types IS NOT NULL").fetchone()[0],
            "output_issue_rate": round(q("SELECT AVG(CASE WHEN output_issues NOT IN ('[]','') AND output_issues "
                                         "IS NOT NULL THEN 1.0 ELSE 0 END) FROM interactions").fetchone()[0] or 0, 3),
            "latency_p50_ms": lat[len(lat) // 2] if lat else None,
            "latency_p95_ms": lat[int(0.95 * (len(lat) - 1))] if lat else None,
            "tokens": q("SELECT COALESCE(SUM(prompt_tokens),0)+COALESCE(SUM(completion_tokens),0) "
                        "FROM interactions").fetchone()[0],
            "feedback_avg": round(fb[0], 2) if fb[0] is not None else None,
            "feedback_count": fb[1],
        }
