import pytest
from fastapi.testclient import TestClient

import api.main as api


@pytest.fixture()
def client(make_bot, monkeypatch):
    bot = make_bot()
    monkeypatch.setattr(api, "BankingCopilot", lambda: bot)
    with TestClient(api.app) as c:
        yield c


def test_health(client):
    body = client.get("/health").json()
    assert body["status"] == "ok" and body["chunks_indexed"] == 2


def test_session_and_chat(client):
    sid = client.post("/v1/sessions", json={"customer_id": "CUST001"}).json()["session_id"]
    r = client.post("/v1/chat", json={"session_id": sid, "message": "what is my balance"})
    assert r.status_code == 200 and r.json()["route"] == "action"
    assert "context_ids" not in r.json()


def test_unknown_session(client):
    assert client.post("/v1/chat", json={"session_id": "nope", "message": "hi"}).status_code == 404


def test_validation(client):
    sid = client.post("/v1/sessions", json={}).json()["session_id"]
    assert client.post("/v1/chat", json={"session_id": sid, "message": ""}).status_code == 422


def test_rate_limit(client):
    sid = client.post("/v1/sessions", json={}).json()["session_id"]
    codes = [client.post("/v1/chat", json={"session_id": sid, "message": "hello"}).status_code
             for _ in range(api.RATE_LIMIT + 1)]
    assert codes[-1] == 429


def test_api_key_enforced(client, monkeypatch):
    monkeypatch.setattr(api.settings, "api_key", "secret")
    assert client.post("/v1/sessions", json={}).status_code == 401
    assert client.post("/v1/sessions", json={}, headers={"X-API-Key": "secret"}).status_code == 200


def test_feedback_and_metrics(client):
    sid = client.post("/v1/sessions", json={}).json()["session_id"]
    iid = client.post("/v1/chat", json={"session_id": sid, "message": "hello"}).json()["interaction_id"]
    assert client.post("/v1/feedback", json={"interaction_id": iid, "rating": 1}).status_code == 200
    m = client.get("/v1/admin/metrics").json()
    assert m["total"] >= 1 and m["feedback_count"] == 1
