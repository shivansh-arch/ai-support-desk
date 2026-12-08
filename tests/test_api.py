"""End-to-end through HTTP with the real sample data (docs, orders, tickets)."""
from dataclasses import replace

from fastapi.testclient import TestClient

from app.api import create_app
from app.config import Settings
from tests.fakes import ScriptedModel, text_reply, tool_reply


def _client(model=None, **overrides) -> TestClient:
    return TestClient(create_app(replace(Settings(), **overrides), model=model, embedder=None))


def test_chat_answers_from_the_refund_policy_offline():
    res = _client().post("/api/chat", json={"question": "How long do refunds take?"})

    assert res.status_code == 200
    body = res.json()
    assert body["mode"] == "offline"
    assert body["sources"][0]["doc_id"] == "returns-refunds"


def test_unrelated_question_after_a_refund_question_still_hands_off():
    history = [{"role": "user", "content": "How long do refunds take?"},
               {"role": "assistant", "content": "Refunds arrive within 5–7 business days."}]
    body = _client().post("/api/chat", json={"question": "Do you sell laptops?", "history": history}).json()

    assert body["handoff"] is True


def test_chat_rejects_empty_and_overlong_questions():
    client = _client()
    assert client.post("/api/chat", json={"question": ""}).status_code == 422
    assert client.post("/api/chat", json={"question": "x" * 501}).status_code == 422


def test_chat_is_rate_limited_per_client():
    client = _client(rate_limit_per_minute=2)
    codes = [client.post("/api/chat", json={"question": "refund?"}).status_code for _ in range(3)]
    assert codes == [200, 200, 429]


def test_daily_llm_budget_switches_the_bot_to_offline_answers():
    model = ScriptedModel([text_reply("Refunds take 5–7 business days [1]."), text_reply("unused")])
    client = _client(model=model, llm_daily_call_limit=1)

    first = client.post("/api/chat", json={"question": "How long do refunds take?"}).json()
    second = client.post("/api/chat", json={"question": "Can I return an engraved pen?"}).json()

    assert (first["mode"], second["mode"]) == ("llm", "offline")
    assert len(model.requests) == 1


def test_repeated_question_is_answered_from_cache_without_another_llm_call():
    model = ScriptedModel([text_reply("Refunds take 5–7 business days [1].")])
    client = _client(model=model)

    answers = [client.post("/api/chat", json={"question": q}).json()
               for q in ("How long do refunds take?", "  how long do REFUNDS take?")]

    assert [a["mode"] for a in answers] == ["llm", "llm"]
    assert len(model.requests) == 1


def test_offline_fallback_answers_are_not_cached():
    model = ScriptedModel([RuntimeError("provider down"), text_reply("Refunds take 5–7 business days [1].")])
    client = _client(model=model)

    modes = [client.post("/api/chat", json={"question": "How long do refunds take?"}).json()["mode"] for _ in range(2)]

    assert modes == ["offline", "llm"]


def test_repeated_ticket_is_triaged_from_cache():
    submit = {"category": "general_question", "priority": "low", "sentiment": "neutral", "order_id": "",
              "action": "auto_reply", "reason": "Docs answer it.", "draft_reply": "Express shipping costs $12."}
    model = ScriptedModel([tool_reply(("c1", "submit_triage", submit))])
    client = _client(model=model)
    ticket = {"id": "T-017", "from_email": "ella.j@example.com", "subject": "Express to Canada?",
              "body": "Is express shipping available to Canada?"}

    first = client.post("/api/triage", json=ticket).json()
    second = client.post("/api/triage", json=ticket).json()

    assert first == second
    assert len(model.requests) == 1


def test_triage_escalates_the_sample_chargeback_ticket():
    client = _client()
    ticket = next(t for t in client.get("/api/tickets").json() if t["id"] == "T-011")

    res = client.post("/api/triage", json=ticket)

    assert res.status_code == 200
    assert res.json()["decision"]["action"] == "escalate"


def test_health_reports_what_is_switched_on():
    body = _client().get("/api/health").json()
    assert body["llm"] is False
    assert body["dense_retrieval"] is False
    assert body["chunks"] > 0


def test_demo_pages_and_widget_are_served():
    client = _client()
    assert client.get("/").status_code == 200
    assert client.get("/triage").status_code == 200
    assert client.get("/static/widget.js").status_code == 200
