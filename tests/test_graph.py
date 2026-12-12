"""Integration tests for LangGraph StateGraph wiring, clarify interrupts, and CLI runner."""

from __future__ import annotations

from pathlib import Path

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from app import run_scout, save_outputs
from src.graph import build_graph


def test_graph_end_to_end_clear_query_mock_mode() -> None:
    graph = build_graph(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "test-clear-1"}}

    result = graph.invoke(
        {
            "raw_query": "Senior Machine Learning Engineer in Austin, TX",
            "clarification_attempts": 0,
            "mock_mode": True,
            "trace": [],
        },
        config=config,
    )

    assert not result.get("__interrupt__")
    assert result["parsed_query"]["role"] == "Senior Machine Learning Engineer"
    assert result["parsed_query"]["location"] == "Austin, TX"
    assert result["parsed_query"]["country"] == "us"
    assert result["analytics"]["volume"]["deduped_count"] > 0
    assert result["analytics"]["salary"]["median"] is not None
    assert "Talent Market Brief" in result["brief_markdown"]
    assert result["brief_json"]["mode"] == "mock"


def test_graph_clarification_interrupt_and_resume() -> None:
    graph = build_graph(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "test-clarify-1"}}

    first = graph.invoke(
        {
            "raw_query": "jobs in tech",
            "clarification_attempts": 0,
            "mock_mode": True,
            "trace": [],
        },
        config=config,
    )

    assert "__interrupt__" in first
    assert len(first["__interrupt__"]) == 1
    interrupt_payload = first["__interrupt__"][0].value
    assert "clarify" in interrupt_payload["question"].lower()

    resumed = graph.invoke(
        Command(resume="Data Scientist in Toronto, Canada"),
        config=config,
    )

    assert not resumed.get("__interrupt__")
    assert resumed["clarification_attempts"] == 1
    assert resumed["parsed_query"]["country"] == "ca"
    assert "Data Scientist" in resumed["parsed_query"]["role"]
    assert resumed["analytics"]["salary"]["currency"] == "CAD"
    assert resumed["analytics"]["volume"]["deduped_count"] > 0


def test_graph_does_not_loop_if_clarification_still_vague() -> None:
    graph = build_graph(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "test-clarify-max-1"}}

    first = graph.invoke(
        {
            "raw_query": "hiring",
            "clarification_attempts": 0,
            "mock_mode": True,
            "trace": [],
        },
        config=config,
    )
    assert "__interrupt__" in first

    resumed = graph.invoke(Command(resume="jobs"), config=config)
    assert not resumed.get("__interrupt__")
    assert resumed["clarification_attempts"] == 1
    assert resumed["brief_markdown"]


def test_app_run_scout_and_save_outputs(tmp_path: Path) -> None:
    answers = iter(["Backend Engineer in Berlin, Germany"])
    result = run_scout(
        query="roles",
        mock_mode=True,
        thread_id="cli-test-1",
        clarification_provider=lambda _q: next(answers),
    )
    assert result["parsed_query"]["country"] == "de"
    assert result["analytics"]["salary"]["currency"] == "EUR"

    prefix = tmp_path / "sample_out"
    json_path, md_path = save_outputs(result, prefix)
    assert json_path.exists()
    assert md_path.exists()
    assert '"currency": "EUR"' in json_path.read_text(encoding="utf-8")
    assert "# Talent Market Brief:" in md_path.read_text(encoding="utf-8")

def test_graph_broaden_loop_caps_at_two_retries(monkeypatch) -> None:
    from src import nodes
    from src.graph import build_graph

    calls = {"count": 0}

    def fake_empty_fetch(**kwargs):
        calls["count"] += 1
        return {"count": 0, "jobs": []}

    monkeypatch.setattr(nodes, "fetch_adzuna_jobs", fake_empty_fetch)

    graph = build_graph()
    result = graph.invoke(
        {"raw_query": "Senior Quantum Compiler Engineer in Austin, TX", "mock_mode": True},
        config={"configurable": {"thread_id": "test-broaden-cap"}},
    )
    assert result["retry_count"] == 2
    assert len(result["deduped_jobs"]) == 0
    assert any("broaden: retry 1" in t for t in result["trace"])
    assert any("broaden: retry 2" in t for t in result["trace"])