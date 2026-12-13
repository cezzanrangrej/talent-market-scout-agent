"""End-to-end AppTest tests for the Streamlit Talent Market Scout UI."""

from __future__ import annotations

from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

STREAMLIT_APP = Path(__file__).resolve().parent.parent / "streamlit_app.py"


@pytest.fixture(autouse=True)
def _stub_streamlit_runtime(stub_adzuna_http) -> None:
    """Reset cached Streamlit runtime and stub Adzuna HTTP for offline AppTest runs."""
    del stub_adzuna_http
    import streamlit_app

    streamlit_app.get_runtime.clear()


def test_streamlit_clear_query_renders_brief_and_metrics() -> None:
    at = AppTest.from_file(STREAMLIT_APP, default_timeout=15)
    at.run()
    assert not at.exception
    assert at.title[0].value == "Talent Market Scout"

    at.text_area(key="query_box").input("ML engineers in Hyderabad")
    at.main.button[0].click().run()

    assert not at.exception
    assert at.session_state["last_result"] is not None
    result = at.session_state["last_result"]
    assert result["parsed_query"]["country"] == "in"
    assert result["analytics"]["volume"]["deduped_count"] > 0
    assert len(at.metric) == 3
    assert any("Postings analysed" in m.label for m in at.metric)


def test_streamlit_hitl_clarify_pause_and_resume_same_thread() -> None:
    at = AppTest.from_file(STREAMLIT_APP, default_timeout=15)
    at.run()

    at.text_area(key="query_box").input("Hire developers")
    at.main.button[0].click().run()

    assert not at.exception
    pending = at.session_state["pending_interrupt"]
    assert pending is not None
    thread_id = pending["thread_id"]
    assert any("PAUSED" in w.value for w in at.warning)

    at.text_input(key="clarify_input").input("Backend developers in Pune")
    at.main.button[0].click().run()

    assert not at.exception
    assert at.session_state["pending_interrupt"] is None
    result = at.session_state["last_result"]
    assert result is not None
    assert result["_thread_id"] == thread_id
    assert result["parsed_query"]["location"] == "Pune"
    assert result["parsed_query"]["country"] == "in"
    assert result["analytics"]["volume"]["deduped_count"] > 0


def test_streamlit_store_currency_persists_across_runs() -> None:
    at = AppTest.from_file(STREAMLIT_APP, default_timeout=15)
    at.run()

    at.text_area(key="query_box").input("Backend engineers in Bengaluru in USD")
    at.main.button[0].click().run()

    assert not at.exception
    r1 = at.session_state["last_result"]
    assert r1["analytics"]["salary"]["currency"] == "USD"
    assert r1["analytics"]["salary"]["native_currency"] == "INR"
    assert at.sidebar.selectbox(key="sidebar_currency").value == "USD"

    at.text_area(key="query_box").input("Data engineers in Hyderabad")
    at.main.button[0].click().run()

    assert not at.exception
    r2 = at.session_state["last_result"]
    assert r2["analytics"]["salary"]["currency"] == "USD"
    assert r2["analytics"]["salary"]["native_currency"] == "INR"


def test_streamlit_out_of_scope_query_rejects_without_fetch(monkeypatch) -> None:
    from src.nodes import search as search_nodes

    monkeypatch.setattr(
        search_nodes,
        "fetch_adzuna_jobs",
        lambda **_kwargs: (_ for _ in ()).throw(AssertionError("should not fetch")),
    )

    at = AppTest.from_file(STREAMLIT_APP, default_timeout=15)
    at.run()

    at.text_area(key="query_box").input("tell me about you?")
    at.main.button[0].click().run()

    assert not at.exception
    result = at.session_state["last_result"]
    assert result["out_of_scope"] is True
    assert any("Out of scope" in w.value for w in at.warning)
