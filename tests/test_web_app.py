"""Integration tests for the FastAPI + SSE Talent Market Scout web application."""

from __future__ import annotations

import json
from typing import Any

from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver

import web_app
from src.api import create_app


def _parse_sse_events(raw_text: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    for block in raw_text.strip().split("\n\n"):
        if not block.strip():
            continue
        event_name = "message"
        data_lines: list[str] = []
        for line in block.splitlines():
            if line.startswith("event:"):
                event_name = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                data_lines.append(line.split(":", 1)[1].strip())
        if data_lines:
            events.append((event_name, json.loads("\n".join(data_lines))))
    return events


def test_web_app_serves_index_and_config(monkeypatch) -> None:
    monkeypatch.setenv("ADZUNA_DEFAULT_COUNTRY", "in")
    monkeypatch.setenv("SCOUT_MOCK_MODE", "false")

    assert web_app.create_app is create_app
    client = TestClient(create_app(checkpointer=InMemorySaver()))
    home = client.get("/")
    assert home.status_code == 200
    assert "What role are you hiring for?" in home.text
    assert "Scout the market" in home.text
    assert "PAUSED" in home.text
    assert "What this data can't tell you" in home.text
    assert "/static/styles.css" in home.text
    assert "/static/app.js" in home.text

    css_resp = client.get("/static/styles.css")
    assert css_resp.status_code == 200
    assert "--primary:" in css_resp.text

    js_resp = client.get("/static/app.js")
    assert js_resp.status_code == 200
    assert "consumeSseStream" in js_resp.text

    assert client.get("/favicon.ico").status_code == 204

    cfg = client.get("/api/config")
    assert cfg.status_code == 200
    data = cfg.json()
    assert data["country_code"] == "in"
    assert data["country_label"] == "India"
    assert data["data_source_label"] == "Data source: Adzuna India · Live mode"
    assert data["min_postings_threshold"] == 15
    assert data["max_broaden_retries"] == 2


def test_web_app_clear_query_streams_steps_and_completes() -> None:
    client = TestClient(create_app(checkpointer=InMemorySaver()))
    resp = client.post(
        "/api/runs",
        json={"query": "ML engineers in Hyderabad", "mock_mode": True},
    )
    assert resp.status_code == 200
    assert resp.headers["content-type"].startswith("text/event-stream")

    events = _parse_sse_events(resp.text)
    names = [name for name, _ in events]
    assert "started" in names
    assert "interrupt" not in names
    assert names[-1] == "complete"

    done_steps = [
        payload["id"]
        for name, payload in events
        if name == "step" and payload["status"] == "done"
    ]
    assert done_steps == ["intake", "plan", "fetch_0", "analyze", "brief"]

    complete = events[-1][1]
    assert complete["parsed_query"]["country"] == "in"
    assert complete["analytics"]["salary"]["currency"] == "INR"
    assert complete["analytics"]["volume"]["deduped_count"] > 0
    assert complete["brief"]["executive_summary"]
    assert len(complete["analytics"]["volume"]["top_skills"]) > 0
    assert len(complete["analytics"]["sample_postings"]) > 0


def test_web_app_clarify_interrupt_pauses_and_resumes_same_thread() -> None:
    client = TestClient(create_app(checkpointer=InMemorySaver()))

    start_resp = client.post(
        "/api/runs",
        json={"query": "Hire developers", "mock_mode": True},
    )
    assert start_resp.status_code == 200
    start_events = _parse_sse_events(start_resp.text)
    interrupt_events = [payload for name, payload in start_events if name == "interrupt"]
    assert len(interrupt_events) == 1
    assert not any(name == "complete" for name, _ in start_events)

    pause_data = interrupt_events[0]
    thread_id = pause_data["thread_id"]
    assert pause_data["raw_query"] == "Hire developers"
    assert "developer" in pause_data["headline"].lower()
    assert "Developers" in pause_data["detail"]

    resume_resp = client.post(
        f"/api/runs/{thread_id}/resume",
        json={"answer": "Backend developers in Pune"},
    )
    assert resume_resp.status_code == 200
    resume_events = _parse_sse_events(resume_resp.text)
    assert resume_events[-1][0] == "complete"

    complete = resume_events[-1][1]
    assert complete["thread_id"] == thread_id
    assert complete["user_clarification"] == "Backend developers in Pune"
    assert complete["display_title"] == "Backend developers in Pune"
    assert complete["parsed_query"]["country"] == "in"
    assert complete["analytics"]["salary"]["currency"] == "INR"
    assert complete["analytics"]["volume"]["deduped_count"] > 0

    # Completed thread cannot be resumed again; unknown thread returns 404; blank inputs return 400
    assert client.post(f"/api/runs/{thread_id}/resume", json={"answer": "more"}).status_code == 400
    assert client.post("/api/runs/missing-thread/resume", json={"answer": "x"}).status_code == 404
    assert client.post("/api/runs", json={"query": "   ", "mock_mode": True}).status_code == 400
    assert client.post(f"/api/runs/{thread_id}/resume", json={"answer": "  "}).status_code == 400


def test_web_app_broaden_retry_events_and_banner_data(monkeypatch) -> None:
    from src.nodes import search as search_nodes

    monkeypatch.setattr(
        search_nodes,
        "fetch_adzuna_jobs",
        lambda **kwargs: {"count": 0, "jobs": []},
    )

    client = TestClient(create_app(checkpointer=InMemorySaver()))
    resp = client.post(
        "/api/runs",
        json={"query": "Senior Quantum Compiler Engineer in Austin, TX", "mock_mode": True},
    )
    assert resp.status_code == 200
    events = _parse_sse_events(resp.text)

    broaden_done = [
        payload
        for name, payload in events
        if name == "step" and payload["id"].startswith("broaden_") and payload["status"] == "done"
    ]
    assert len(broaden_done) == 2
    assert "retry 1 of 2" in broaden_done[0]["title"]
    assert broaden_done[0]["subtitle"].startswith("Change: ")
    assert "retry 2 of 2" in broaden_done[1]["title"]

    complete = events[-1][1]
    assert complete["retry_count"] == 2
    assert "broadened from Austin, TX" in complete["effective_location"]
    assert complete["broaden_summary"]


def test_web_app_domain_guard_rejects_off_topic_without_fetch(monkeypatch) -> None:
    from src.nodes import search as search_nodes

    monkeypatch.setattr(
        search_nodes,
        "fetch_adzuna_jobs",
        lambda **_kwargs: (_ for _ in ()).throw(AssertionError("should not fetch")),
    )

    client = TestClient(create_app(checkpointer=InMemorySaver()))
    resp = client.post(
        "/api/runs",
        json={"query": "tell me about you?", "mock_mode": True},
    )
    assert resp.status_code == 200
    events = _parse_sse_events(resp.text)

    step_ids = [payload["id"] for name, payload in events if name == "step" and payload["status"] == "done"]
    assert step_ids == ["intake", "reject"]
    assert "interrupt" not in [name for name, _ in events]
    assert events[-1][0] == "complete"

    complete = events[-1][1]
    assert complete["out_of_scope"] is True
    assert complete["display_title"] == "Not a hiring query"
    assert complete["analytics"]["volume"]["deduped_count"] == 0
    assert complete["brief"]["hiring_outlook"] == "Unavailable"


def test_web_app_store_preferences_persist_across_runs() -> None:
    from langgraph.store.memory import InMemoryStore

    store = InMemoryStore()
    client = TestClient(create_app(checkpointer=InMemorySaver(), store=store))

    init_prefs = client.get("/api/preferences", params={"user_id": "web-alice"})
    assert init_prefs.status_code == 200
    assert init_prefs.json()["preferences"]["preferred_currency"] is None

    # Save preference via API into LangGraph Store
    put_resp = client.put(
        "/api/preferences",
        json={"user_id": "web-alice", "preferred_currency": "usd"},
    )
    assert put_resp.status_code == 200
    assert put_resp.json()["preferences"]["preferred_currency"] == "USD"
    assert client.put("/api/preferences", json={"user_id": "web-alice", "preferred_currency": "ZZZ"}).status_code == 400

    # New run for web-alice automatically uses remembered USD preference
    run_alice = client.post(
        "/api/runs",
        json={"query": "ML engineers in Hyderabad", "mock_mode": True, "user_id": "web-alice"},
    )
    assert run_alice.status_code == 200
    alice_complete = _parse_sse_events(run_alice.text)[-1][1]
    assert alice_complete["analytics"]["salary"]["currency"] == "USD"
    assert alice_complete["analytics"]["salary"]["native_currency"] == "INR"
    assert alice_complete["user_preferences"]["preferred_currency"] == "USD"

    # Separate user web-bob gets native INR, then learns GBP from prompt across subsequent runs
    run_bob_1 = client.post(
        "/api/runs",
        json={"query": "ML engineers in Hyderabad", "mock_mode": True, "user_id": "web-bob"},
    )
    bob1_complete = _parse_sse_events(run_bob_1.text)[-1][1]
    assert bob1_complete["analytics"]["salary"]["currency"] == "INR"
    assert bob1_complete["analytics"]["salary"]["native_currency"] is None

    run_bob_2 = client.post(
        "/api/runs",
        json={"query": "Backend engineers in Pune in GBP", "mock_mode": True, "user_id": "web-bob"},
    )
    bob2_complete = _parse_sse_events(run_bob_2.text)[-1][1]
    assert bob2_complete["analytics"]["salary"]["currency"] == "GBP"
    assert client.get("/api/preferences", params={"user_id": "web-bob"}).json()["preferences"]["preferred_currency"] == "GBP"

    # Clearing back to Auto resets preferred_currency to None
    reset_resp = client.put(
        "/api/preferences",
        json={"user_id": "web-bob", "preferred_currency": None},
    )
    assert reset_resp.status_code == 200
    assert reset_resp.json()["preferences"]["preferred_currency"] is None
