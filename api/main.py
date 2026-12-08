"""
REST API for Banking Copilot (FastAPI).

    uvicorn api.main:app --port 8000          # docs at http://localhost:8000/docs

Endpoints
  GET  /health                 liveness + model/index info
  GET  /v1/customers           demo customers (stand-in for the bank's login/SSO)
  POST /v1/sessions            start a conversation (optionally authenticated as a customer)
  POST /v1/chat                send a message, get a grounded answer with citations
  POST /v1/feedback            thumbs up/down on an answer (feeds quality monitoring)
  GET  /v1/admin/metrics       audit-log KPIs (route mix, refusal rate, latency, feedback)

Production notes: sessions live in memory here; use Redis (or similar) behind multiple
workers. Authentication would be the bank's OAuth/SSO token, not a static API key.
"""

from __future__ import annotations

import sys
import threading
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from copilot import __version__  # noqa: E402
from copilot.assistant import BankingCopilot, Session  # noqa: E402
from copilot.config import settings  # noqa: E402

STATE: dict = {}
SESSIONS: dict[str, Session] = {}
SESSION_LAST_SEEN: dict[str, float] = {}
SESSION_TTL_S = 30 * 60
RATE_LIMIT = 20            # messages per minute per session
_rate: dict[str, deque] = defaultdict(deque)
_lock = threading.Lock()


@asynccontextmanager
async def lifespan(app: FastAPI):
    STATE["bot"] = BankingCopilot()
    yield
    STATE.clear()


app = FastAPI(title="Banking Copilot API", version=__version__, lifespan=lifespan,
              description="Grounded, guard-railed GenAI assistant for retail banking (RBI knowledge base).")


def require_api_key(x_api_key: str | None = Header(default=None)) -> None:
    if settings.api_key and x_api_key != settings.api_key:
        raise HTTPException(status_code=401, detail="invalid or missing X-API-Key")


def bot() -> BankingCopilot:
    if "bot" not in STATE:
        raise HTTPException(status_code=503, detail="service starting")
    return STATE["bot"]


# ----------------------------------------------------------------- schemas
class SessionIn(BaseModel):
    customer_id: str | None = Field(None, examples=["CUST001"])


class SessionOut(BaseModel):
    session_id: str
    customer: dict | None = None


class ChatIn(BaseModel):
    session_id: str
    message: str = Field(..., min_length=1, max_length=2000)


class FeedbackIn(BaseModel):
    interaction_id: str
    rating: int = Field(..., ge=-1, le=1, description="1 = helpful, -1 = not helpful")
    comment: str = Field("", max_length=500)


# --------------------------------------------------------------- endpoints
@app.get("/health")
def health() -> dict:
    b = STATE.get("bot")
    return {"status": "ok" if b else "starting", "version": __version__,
            "llm_enabled": bool(b and b.llm), "chunks_indexed": len(b.retriever.chunks) if b else 0,
            "embedding_model": settings.embedding_model, "llm_model": settings.llm_model}


@app.get("/v1/customers", dependencies=[Depends(require_api_key)])
def customers() -> list[dict]:
    return bot().bank.list_customers()


@app.post("/v1/sessions", response_model=SessionOut, dependencies=[Depends(require_api_key)])
def create_session(body: SessionIn) -> SessionOut:
    customer = None
    if body.customer_id:
        customer = bot().bank.customer(body.customer_id)
        if not customer:
            raise HTTPException(404, "unknown customer")
    s = Session(customer_id=body.customer_id)
    with _lock:
        _evict_expired()
        SESSIONS[s.session_id] = s
        SESSION_LAST_SEEN[s.session_id] = time.time()
    return SessionOut(session_id=s.session_id, customer=customer)


@app.post("/v1/chat", dependencies=[Depends(require_api_key)])
def chat(body: ChatIn) -> dict:
    with _lock:
        session = SESSIONS.get(body.session_id)
        if not session:
            raise HTTPException(404, "unknown or expired session")
        window = _rate[body.session_id]
        now = time.time()
        while window and now - window[0] > 60:
            window.popleft()
        if len(window) >= RATE_LIMIT:
            raise HTTPException(429, "rate limit exceeded, slow down")
        window.append(now)
        SESSION_LAST_SEEN[body.session_id] = now
    resp = bot().chat(body.message, session)
    out = resp.to_dict()
    out.pop("context_ids", None)
    return out


@app.post("/v1/feedback", dependencies=[Depends(require_api_key)])
def feedback(body: FeedbackIn) -> dict:
    bot().audit.feedback(body.interaction_id, body.rating, body.comment)
    return {"status": "recorded"}


@app.get("/v1/admin/metrics", dependencies=[Depends(require_api_key)])
def metrics() -> dict:
    return bot().audit.summary()


def _evict_expired() -> None:
    cutoff = time.time() - SESSION_TTL_S
    for sid in [s for s, t in SESSION_LAST_SEEN.items() if t < cutoff]:
        SESSIONS.pop(sid, None)
        SESSION_LAST_SEEN.pop(sid, None)
        _rate.pop(sid, None)
