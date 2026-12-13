"""Integration tests for LangGraph StateGraph wiring, clarify interrupts, and CLI runner."""

from __future__ import annotations

from pathlib import Path

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from app import run_scout, save_outputs
from src.graph import build_graph


@pytest.fixture(autouse=True)
def _use_stub_adzuna(stub_adzuna_http) -> None:
    """Stub Adzuna HTTP requests across graph integration tests."""
    del stub_adzuna_http


def test_graph_end_to_end_clear_query() -> None:
    graph = build_graph(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "test-clear-1"}}

    result = graph.invoke(
        {
            "raw_query": "Senior Machine Learning Engineer in Austin, TX",
            "clarification_attempts": 0,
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
    assert result["brief_json"]["mode"] == "live"


def test_graph_clarification_interrupt_and_resume() -> None:
    graph = build_graph(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "test-clarify-1"}}

    first = graph.invoke(
        {
            "raw_query": "jobs in tech",
            "clarification_attempts": 0,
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
    from src.nodes import search as search_nodes
    from src.graph import build_graph

    calls = {"count": 0}

    def fake_empty_fetch(**kwargs):
        calls["count"] += 1
        return {"count": 0, "jobs": []}

    monkeypatch.setattr(search_nodes, "fetch_adzuna_jobs", fake_empty_fetch)

    graph = build_graph()
    result = graph.invoke(
        {"raw_query": "Senior Quantum Compiler Engineer in Austin, TX"},
        config={"configurable": {"thread_id": "test-broaden-cap"}},
    )
    assert result["retry_count"] == 2
    assert len(result["deduped_jobs"]) == 0
    assert result["brief_structured"]["hiring_outlook"] == "Unavailable"
    assert "Highlight on-site/hybrid perks" not in result["brief_markdown"]
    assert "broadened from Austin, TX" in result["effective_location"]
    assert result["effective_location"] in result["brief_markdown"]
    assert any("broaden: retry 1" in t for t in result["trace"])
    assert any("broaden: retry 2" in t for t in result["trace"])


def test_graph_skips_broaden_and_reports_auth_error_on_config_error(monkeypatch) -> None:
    from src.nodes import search as search_nodes
    from src.graph import build_graph
    from src.adzuna import AdzunaConfigError

    calls = {"count": 0}

    def fake_auth_fail(**kwargs):
        calls["count"] += 1
        raise AdzunaConfigError(
            "Adzuna authentication failed (HTTP 401). Check ADZUNA_APP_ID and ADZUNA_APP_KEY."
        )

    monkeypatch.setattr(search_nodes, "fetch_adzuna_jobs", fake_auth_fail)

    graph = build_graph()
    result = graph.invoke(
        {"raw_query": "Backend Engineer in Bengaluru, India"},
        config={"configurable": {"thread_id": "test-auth-fail"}},
    )
    assert calls["count"] == 1
    assert result["fatal_error"] is True
    assert result["retry_count"] == 0
    assert not any("broaden:" in t for t in result["trace"])
    assert result["brief_structured"]["hiring_outlook"] == "Unavailable"
    assert "credentials" in result["brief_markdown"].lower()
    assert "401" in result["brief_markdown"]
    assert "No active postings matched" not in result["brief_markdown"]
    assert "Highlight on-site/hybrid perks" not in result["brief_markdown"]


def test_plan_node_uses_bind_tools_and_fetch_invokes_tool(monkeypatch) -> None:
    from langchain_core.messages import AIMessage
    from langchain_core.runnables import RunnableLambda

    from src import nodes
    from src import llm as llm_client
    from src.adzuna import search_adzuna_jobs

    bound_Record: dict[str, object] = {}

    class FakeToolLLM:
        model_name = "fake-gpt"

        def bind_tools(self, tools, **kwargs):
            bound_Record["tools"] = [t.name for t in tools]
            bound_Record["tool_choice"] = kwargs.get("tool_choice")
            return RunnableLambda(
                lambda _msgs: AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "id": "call_1",
                            "name": "search_adzuna_jobs",
                            "args": {
                                "what": "Backend Engineer",
                                "where": "Bengaluru",
                                "country": "in",
                                "results_per_page": 20,
                                "page": 1,
                            },
                        },
                        {
                            "id": "call_2",
                            "name": "search_adzuna_jobs",
                            "args": {
                                "what": "Backend Engineer",
                                "country": "in",  # omitted 'where' intentionally
                                "page": 2,
                            },
                        },
                    ],
                )
            )

    monkeypatch.setattr(llm_client, "_get_llm", lambda: FakeToolLLM())

    state = {
        "parsed_query": {
            "role": "Backend Engineer",
            "location": "Bengaluru",
            "country": "in",
            "max_days_old": 30,
        },
    }
    plan_out = nodes.plan_node(state)

    assert bound_Record["tools"] == [search_adzuna_jobs.name]
    assert bound_Record["tool_choice"] == "required"
    assert "bind_tools" in plan_out["trace"][0]
    queries = plan_out["search_plan"]["queries"]
    assert len(queries) == 2
    assert [q["results_per_page"] for q in queries] == [20, 50]
    assert all(q["where"] == "Bengaluru" for q in queries)

    # Also verify fetch_node executes search_adzuna_jobs @tool when not patched
    fetch_out = nodes.fetch_node(
        {
            "search_plan": plan_out["search_plan"],
            "retry_count": 0,
        }
    )
    assert len(fetch_out["deduped_jobs"]) > 0
    assert fetch_out["fetch_errors"] == []


def test_get_fallback_llm_configuration(monkeypatch) -> None:
    from langchain_openai import ChatOpenAI

    from src import llm as llm_client

    monkeypatch.setenv("OPENAI_API_KEY", "sk-test-key")
    monkeypatch.delenv("OPENAI_FALLBACK_MODEL", raising=False)
    monkeypatch.delenv("LLM_FALLBACK_MODEL", raising=False)
    monkeypatch.delenv("OPENAI_FALLBACK_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_FALLBACK_BASE_URL", raising=False)

    primary_custom = ChatOpenAI(model="gpt-6-luna")
    fb_default = llm_client._get_fallback_llm(primary_custom)
    assert fb_default is not None
    assert fb_default.model_name == "gpt-4o-mini"

    primary_mini = ChatOpenAI(model="gpt-4o-mini")
    fb_mini = llm_client._get_fallback_llm(primary_mini)
    assert fb_mini is not None
    assert fb_mini.model_name == "gpt-4o"

    monkeypatch.setenv("OPENAI_FALLBACK_MODEL", "none")
    assert llm_client._get_fallback_llm(primary_custom) is None

    monkeypatch.setenv("OPENAI_FALLBACK_MODEL", "gpt-6-luna")
    assert llm_client._get_fallback_llm(primary_custom) is None

    monkeypatch.setenv("OPENAI_FALLBACK_MODEL", "gpt-4o")
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    assert llm_client._get_fallback_llm(primary_custom) is None


class _ScriptedFakeLLM:
    """Test double supporting scripted structured_output and bind_tools responses."""

    def __init__(
        self,
        model_name: str,
        structured_outcomes: list[object] | None = None,
        tool_outcomes: list[object] | None = None,
    ) -> None:
        self.model_name = model_name
        self.structured_outcomes = list(structured_outcomes or [])
        self.tool_outcomes = list(tool_outcomes or [])
        self.structured_calls = 0
        self.tool_calls = 0

    def _next_runnable(self, outcomes: list[object], counter_attr: str):
        from langchain_core.runnables import RunnableLambda

        def _invoke(_msgs):
            setattr(self, counter_attr, getattr(self, counter_attr) + 1)
            item = outcomes.pop(0)
            if isinstance(item, BaseException):
                raise item
            return item

        return RunnableLambda(_invoke)

    def with_structured_output(self, _schema):
        return self._next_runnable(self.structured_outcomes, "structured_calls")

    def bind_tools(self, _tools, **_kwargs):
        return self._next_runnable(self.tool_outcomes, "tool_calls")


def test_llm_retry_recovers_from_malformed_structured_output(monkeypatch) -> None:
    from src import nodes
    from src import llm as llm_client
    from src.state import ParsedQuery

    valid_parsed = ParsedQuery(
        role="Data Engineer",
        location="Bengaluru",
        country="in",
        results_per_query=50,
        ambiguity_reasons=[],
    )
    primary = _ScriptedFakeLLM("fake-primary", structured_outcomes=[None, valid_parsed])
    fallback = _ScriptedFakeLLM("fake-fallback")

    monkeypatch.setattr(llm_client, "_get_llm", lambda: primary)
    monkeypatch.setattr(llm_client, "_get_fallback_llm", lambda _p: fallback)

    out = nodes.intake_node({"raw_query": "Data Engineer in Bengaluru"})
    assert primary.structured_calls == 2
    assert fallback.structured_calls == 0
    assert out["parsed_query"]["role"] == "Data Engineer"
    assert "source=llm(fake-primary)" in out["trace"][0]


def test_llm_falls_back_to_secondary_model_across_intake_plan_and_brief(monkeypatch) -> None:
    from langchain_core.messages import AIMessage

    from src import nodes
    from src.analytics import run_market_analytics
    from src import llm as llm_client
    from src.state import MarketBrief, ParsedQuery

    valid_parsed = ParsedQuery(
        role="Backend Engineer",
        location="Bengaluru",
        country="in",
        results_per_query=50,
    )
    empty_brief = MarketBrief(
        headline="",
        hiring_outlook="Competitive",
        executive_summary="",
    )
    valid_brief = MarketBrief(
        headline="Fallback Model Market Brief",
        hiring_outlook="Competitive",
        executive_summary="Generated by fallback model after primary failure.",
    )
    valid_tool_msg = AIMessage(
        content="Fallback tool plan",
        tool_calls=[
            {
                "id": "fb_1",
                "name": "search_adzuna_jobs",
                "args": {"what": "Backend Engineer", "where": "Bengaluru", "country": "in", "page": 1},
            },
            {
                "id": "fb_2",
                "name": "search_adzuna_jobs",
                "args": {"what": "Backend Engineer", "where": "Bengaluru", "country": "in", "page": 2},
            },
        ],
    )
    bad_tool_msg = AIMessage(content="no tools", tool_calls=[])

    # Intake + Brief use structured_outcomes; Plan uses tool_outcomes
    primary = _ScriptedFakeLLM(
        "fake-primary",
        structured_outcomes=[
            {"unexpected": "bad_dict"},
            ValueError("malformed json"),
            empty_brief,
            None,
        ],
        tool_outcomes=[bad_tool_msg, bad_tool_msg],
    )
    fallback = _ScriptedFakeLLM(
        "fake-fallback",
        structured_outcomes=[valid_parsed, valid_brief],
        tool_outcomes=[valid_tool_msg],
    )

    monkeypatch.setattr(llm_client, "_get_llm", lambda: primary)
    monkeypatch.setattr(llm_client, "_get_fallback_llm", lambda _p: fallback)

    intake_out = nodes.intake_node({"raw_query": "Backend Engineer in Bengaluru"})
    assert primary.structured_calls == 2
    assert fallback.structured_calls == 1
    assert intake_out["parsed_query"]["role"] == "Backend Engineer"
    assert "source=fallback-llm(fake-fallback)" in intake_out["trace"][0]

    plan_out = nodes.plan_node({"parsed_query": valid_parsed.model_dump()})
    assert primary.tool_calls == 2
    assert fallback.tool_calls == 1
    assert len(plan_out["search_plan"]["queries"]) == 2
    assert "source=fallback-llm(fake-fallback, bind_tools)" in plan_out["trace"][0]

    analytics = run_market_analytics(
        jobs=[
            {
                "id": "j1",
                "title": "Backend Engineer",
                "company": "Acme",
                "location": "Bengaluru",
                "country": "in",
                "salary_min": 1800000.0,
                "salary_max": 2400000.0,
                "salary_is_predicted": False,
                "is_remote": False,
                "description": "Python FastAPI AWS",
            }
        ],
        total_api_count=10,
        fetched_count=1,
        country="in",
        target_role="Backend Engineer",
    )
    brief_out = nodes.brief_node(
        {
            "parsed_query": valid_parsed.model_dump(),
            "analytics": analytics.model_dump(),
        }
    )
    assert primary.structured_calls == 4
    assert fallback.structured_calls == 2
    assert brief_out["brief_structured"]["headline"] == "Fallback Model Market Brief"
    assert "source=fallback-llm(fake-fallback)" in brief_out["trace"][0]


def test_llm_non_retryable_error_fails_fast_and_dual_failure_falls_back_deterministically(
    monkeypatch,
) -> None:
    import httpx
    from openai import NotFoundError

    from src import nodes
    from src import llm as llm_client
    from src.state import ParsedQuery

    resp = httpx.Response(status_code=404, request=httpx.Request("POST", "https://api.openai.com/v1/chat"))
    not_found_err = NotFoundError("model not found", response=resp, body=None)

    valid_parsed = ParsedQuery(
        role="Platform Engineer",
        location="Austin, TX",
        country="us",
        results_per_query=50,
    )
    primary_fast_fail = _ScriptedFakeLLM("missing-model", structured_outcomes=[not_found_err])
    fallback_ok = _ScriptedFakeLLM("backup-model", structured_outcomes=[valid_parsed])

    monkeypatch.setattr(llm_client, "_get_llm", lambda: primary_fast_fail)
    monkeypatch.setattr(llm_client, "_get_fallback_llm", lambda _p: fallback_ok)

    out_fast = nodes.intake_node({"raw_query": "Platform Engineer in Austin, TX"})
    assert primary_fast_fail.structured_calls == 1
    assert fallback_ok.structured_calls == 1
    assert "source=fallback-llm(backup-model)" in out_fast["trace"][0]

    # When both primary and fallback keep returning malformed output, node falls back cleanly to heuristic parser
    primary_bad = _ScriptedFakeLLM("bad-1", structured_outcomes=[ValueError("bad1"), ValueError("bad2")])
    fallback_bad = _ScriptedFakeLLM("bad-2", structured_outcomes=[ValueError("bad3"), ValueError("bad4")])

    monkeypatch.setattr(llm_client, "_get_llm", lambda: primary_bad)
    monkeypatch.setattr(llm_client, "_get_fallback_llm", lambda _p: fallback_bad)

    out_det = nodes.intake_node({"raw_query": "Platform Engineer in Austin, TX"})
    assert primary_bad.structured_calls == 2
    assert fallback_bad.structured_calls == 2
    assert out_det["parsed_query"]["role"] == "Platform Engineer"
    assert "source=fallback(" in out_det["trace"][0]


def test_domain_guard_rejects_off_topic_inputs_without_fetching_jobs(monkeypatch) -> None:
    from src.nodes import search as search_nodes

    fetch_calls = {"count": 0}

    def _fail_if_called(**_kwargs):
        fetch_calls["count"] += 1
        raise AssertionError("fetch_adzuna_jobs must not be called for out-of-scope inputs")

    monkeypatch.setattr(search_nodes, "fetch_adzuna_jobs", _fail_if_called)

    graph = build_graph(checkpointer=InMemorySaver())

    for prompt in ("how are you?", "tell me about you?", "what is the weather in Pune?"):
        result = graph.invoke(
            {
                "raw_query": prompt,
                "clarification_attempts": 0,
                "trace": [],
            },
            config={"configurable": {"thread_id": f"offtopic-{hash(prompt)}"}},
        )
        assert not result.get("__interrupt__")
        assert result["out_of_scope"] is True
        assert result["brief_structured"]["hiring_outlook"] == "Unavailable"
        assert "Out of Scope" in result["brief_markdown"]
        assert any(step.startswith("reject:") for step in result["trace"])

    # Clarifying a vague hiring query with off-topic chitchat must ALSO reject cleanly without searching
    cfg = {"configurable": {"thread_id": "clarify-then-offtopic"}}
    paused = graph.invoke(
        {"raw_query": "Hire developers", "clarification_attempts": 0, "trace": []},
        config=cfg,
    )
    assert "__interrupt__" in paused
    resumed = graph.invoke(Command(resume="tell me about you?"), config=cfg)
    assert not resumed.get("__interrupt__")
    assert resumed["out_of_scope"] is True
    assert resumed["brief_structured"]["hiring_outlook"] == "Unavailable"
    assert fetch_calls["count"] == 0


def test_domain_guard_allows_legitimate_titles_with_tricky_words() -> None:
    graph = build_graph(checkpointer=InMemorySaver())
    for query in (
        "Help Desk Analyst in Austin, TX",
        "Technical Writer in Bengaluru",
        "Tell me Python Developer salaries in India",
    ):
        result = graph.invoke(
            {"raw_query": query, "clarification_attempts": 0, "trace": []},
            config={"configurable": {"thread_id": f"valid-{hash(query)}"}},
        )
        assert not result.get("__interrupt__")
        assert result.get("out_of_scope") is False
        assert result["analytics"]["volume"]["deduped_count"] > 0


def test_langgraph_store_remembers_currency_across_threads_and_isolates_users() -> None:
    from langgraph.store.memory import InMemoryStore

    store = InMemoryStore()
    graph = build_graph(checkpointer=InMemorySaver(), store=store)

    # Run 1 (user alice, thread 1): states preference "in USD" -> saved to Store & applied
    r1 = graph.invoke(
        {
            "raw_query": "Backend engineers in Bengaluru in USD",
            "clarification_attempts": 0,
            "trace": [],
        },
        config={"configurable": {"thread_id": "mem-alice-1", "user_id": "alice"}},
    )
    assert r1["parsed_query"]["country"] == "in"
    assert r1["parsed_query"]["location"] == "Bengaluru"
    assert r1["user_preferences"]["preferred_currency"] == "USD"
    assert r1["analytics"]["salary"]["currency"] == "USD"
    assert r1["analytics"]["salary"]["native_currency"] == "INR"
    saved_item = store.get(("users", "alice"), "preferences")
    assert saved_item is not None and saved_item.value["preferred_currency"] == "USD"

    # Run 2 (same user alice, NEW thread 2, NO currency mentioned): loads USD from Store
    r2 = graph.invoke(
        {
            "raw_query": "Data engineers in Hyderabad",
            "clarification_attempts": 0,
            "trace": [],
        },
        config={"configurable": {"thread_id": "mem-alice-2", "user_id": "alice"}},
    )
    assert r2["analytics"]["salary"]["currency"] == "USD"
    assert r2["analytics"]["salary"]["native_currency"] == "INR"
    assert any("loaded preferred_currency='USD'" in t for t in r2["trace"])

    # Run 3 (different user bob): isolated namespace, remains native INR
    r3 = graph.invoke(
        {
            "raw_query": "Data engineers in Hyderabad",
            "clarification_attempts": 0,
            "trace": [],
        },
        config={"configurable": {"thread_id": "mem-bob-1", "user_id": "bob"}},
    )
    assert r3["analytics"]["salary"]["currency"] == "INR"
    assert r3["analytics"]["salary"]["native_currency"] is None

    # Run 4 (user carol): preference-only directive updates Store without Adzuna fetch, recalled on Run 5
    r4 = graph.invoke(
        {
            "raw_query": "Set my currency to EUR",
            "clarification_attempts": 0,
            "trace": [],
        },
        config={"configurable": {"thread_id": "mem-carol-1", "user_id": "carol"}},
    )
    assert r4["out_of_scope"] is True
    assert r4["brief_json"]["preference_updated"] is True
    assert "Preferences Updated" in r4["brief_markdown"]

    r5 = graph.invoke(
        {
            "raw_query": "Backend engineers in Bengaluru",
            "clarification_attempts": 0,
            "trace": [],
        },
        config={"configurable": {"thread_id": "mem-carol-2", "user_id": "carol"}},
    )
    assert r5["analytics"]["salary"]["currency"] == "EUR"
    assert r5["analytics"]["salary"]["native_currency"] == "INR"

    # Also verify CLI run_scout supports shared store + preferred_currency
    cli_store = InMemoryStore()
    cli_out = run_scout(
        query="ML engineers in Hyderabad",
        thread_id="cli-mem-1",
        user_id="cli-user",
        preferred_currency="GBP",
        store=cli_store,
    )
    assert cli_out["analytics"]["salary"]["currency"] == "GBP"
    assert cli_out["analytics"]["salary"]["native_currency"] == "INR"


def test_ambiguous_missing_location_pauses_and_resumes_without_guessing() -> None:
    graph = build_graph(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "test-missing-loc-1"}}

    first = graph.invoke(
        {"raw_query": "Senior Backend Engineer", "clarification_attempts": 0, "trace": []},
        config=config,
    )
    assert "__interrupt__" in first
    question = first["__interrupt__"][0].value["question"]
    assert "clarify" in question.lower()
    assert "Senior Backend Engineer" in question

    resumed = graph.invoke(Command(resume="Austin, TX"), config=config)
    assert not resumed.get("__interrupt__")
    assert resumed["parsed_query"]["role"] == "Senior Backend Engineer"
    assert resumed["parsed_query"]["location"] == "Austin, TX"
    assert resumed["parsed_query"]["country"] == "us"
    assert resumed["analytics"]["salary"]["currency"] == "USD"
    assert resumed["analytics"]["volume"]["deduped_count"] > 0


def test_ambiguous_broad_role_pauses_and_resumes() -> None:
    graph = build_graph(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "test-broad-role-1"}}

    first = graph.invoke(
        {"raw_query": "Engineer in India", "clarification_attempts": 0, "trace": []},
        config=config,
    )
    assert "__interrupt__" in first

    resumed = graph.invoke(Command(resume="AI Engineer in Bengaluru"), config=config)
    assert not resumed.get("__interrupt__")
    assert resumed["parsed_query"]["country"] == "in"
    assert resumed["parsed_query"]["location"] == "Bengaluru"
    assert "AI Engineer" in resumed["parsed_query"]["role"]


def test_unresolved_missing_role_or_location_rejects_without_guessing() -> None:
    graph = build_graph(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": "test-no-guess-after-clarify"}}

    first = graph.invoke(
        {"raw_query": "hiring", "clarification_attempts": 0, "trace": []},
        config=config,
    )
    assert "__interrupt__" in first

    resumed = graph.invoke(Command(resume="jobs"), config=config)
    assert not resumed.get("__interrupt__")
    assert resumed["clarification_attempts"] == 1
    assert resumed["out_of_scope"] is True
    assert resumed["parsed_query"]["role"] == ""
    assert resumed["brief_structured"]["hiring_outlook"] == "Unavailable"
    assert "no guess was made" in resumed["brief_markdown"].lower()


def test_zero_results_end_to_end_sets_unavailable_and_states_zero_sample(monkeypatch) -> None:
    import src.adzuna as adzuna_mod

    monkeypatch.setattr(adzuna_mod, "_http_get_adzuna", lambda url, params, timeout=15.0: {"count": 0, "results": []})

    graph = build_graph(checkpointer=InMemorySaver())
    result = graph.invoke(
        {"raw_query": "Rust Compiler Engineer in Bengaluru", "clarification_attempts": 0, "trace": []},
        config={"configurable": {"thread_id": "test-zero-results"}},
    )
    assert result["retry_count"] == 2
    assert result["analytics"]["volume"]["deduped_count"] == 0
    assert result["analytics"]["confidence"]["score"] == 0.0
    assert result["analytics"]["confidence"]["level"] == "low"
    assert result["brief_structured"]["hiring_outlook"] == "Unavailable"
    assert "No active postings matched" in result["brief_markdown"]


def test_missing_salaries_end_to_end_withholds_median_and_states_data_gap(monkeypatch) -> None:
    import src.adzuna as adzuna_mod

    def _no_salary_payload(url: str, params: dict, timeout: float = 15.0):
        return {
            "count": 20,
            "results": [
                {
                    "id": f"nosal-{i}",
                    "title": "Rust Engineer",
                    "company": {"display_name": f"Company {i}"},
                    "location": {"display_name": "Bengaluru"},
                    "salary_min": None,
                    "salary_max": None,
                    "salary_is_predicted": "0",
                    "description": "Rust systems engineering role.",
                }
                for i in range(20)
            ],
        }

    monkeypatch.setattr(adzuna_mod, "_http_get_adzuna", _no_salary_payload)

    graph = build_graph(checkpointer=InMemorySaver())
    result = graph.invoke(
        {"raw_query": "Rust Engineer in Bengaluru", "clarification_attempts": 0, "trace": []},
        config={"configurable": {"thread_id": "test-missing-salaries"}},
    )
    assert result["analytics"]["volume"]["deduped_count"] == 20
    assert result["analytics"]["salary"]["total_with_salary"] == 0
    assert result["analytics"]["salary"]["median"] is None
    assert result["analytics"]["confidence"]["level"] == "low"
    assert result["analytics"]["confidence"]["score"] <= 0.40
    assert "withheld" in result["brief_markdown"].lower()
    assert "0 valid role-matched salary" in result["brief_markdown"].lower()


def test_malformed_llm_outputs_across_intake_plan_and_brief_recover_safely(monkeypatch) -> None:
    from langchain_core.messages import AIMessage

    from src import llm as llm_client
    from src import nodes
    from src.analytics import run_market_analytics
    from src.state import MarketBrief, ParsedQuery

    # 1. Malformed intake (invalid country + invalid currency) falls back to heuristic parser
    bad_country = ParsedQuery(role="Data Engineer", location="Bengaluru", country="mars")
    bad_currency = ParsedQuery(role="Data Engineer", location="Bengaluru", country="in", requested_currency="ZZZ")
    intake_llm = _ScriptedFakeLLM("bad-intake", structured_outcomes=[bad_country, bad_currency])
    monkeypatch.setattr(llm_client, "_get_llm", lambda: intake_llm)
    monkeypatch.setattr(llm_client, "_get_fallback_llm", lambda _p: None)

    intake_out = nodes.intake_node({"raw_query": "Data Engineer in Bengaluru"})
    assert intake_llm.structured_calls == 2
    assert intake_out["parsed_query"]["role"] == "Data Engineer"
    assert intake_out["parsed_query"]["country"] == "in"
    assert "source=fallback(" in intake_out["trace"][0]

    # 2. Malformed plan (empty 'what' + drifted 'where') falls back to deterministic plan
    bad_what_msg = AIMessage(
        content="",
        tool_calls=[{"id": "t1", "name": "search_adzuna_jobs", "args": {"what": "", "country": "in"}}],
    )
    bad_where_msg = AIMessage(
        content="",
        tool_calls=[
            {
                "id": "t2",
                "name": "search_adzuna_jobs",
                "args": {"what": "Data Engineer", "where": "London", "country": "in"},
            }
        ],
    )
    plan_llm = _ScriptedFakeLLM("bad-plan", tool_outcomes=[bad_what_msg, bad_where_msg])
    monkeypatch.setattr(llm_client, "_get_llm", lambda: plan_llm)

    parsed_valid = ParsedQuery(role="Data Engineer", location="Bengaluru", country="in")
    plan_out = nodes.plan_node({"parsed_query": parsed_valid.model_dump()})
    assert plan_llm.tool_calls == 2
    assert all(q["where"] == "Bengaluru" for q in plan_out["search_plan"]["queries"])
    assert "source=fallback(" in plan_out["trace"][0]

    # 3. Malformed brief (ungrounded numbers + fabricated salary on 0-salary data) falls back to deterministic brief
    ungrounded_brief = MarketBrief(
        headline="Data Engineer Brief",
        hiring_outlook="Competitive",
        executive_summary="Analyzed 999 postings with a median salary of ₹9,876,543.",
    )
    brief_llm = _ScriptedFakeLLM("bad-brief", structured_outcomes=[ungrounded_brief, ungrounded_brief])
    monkeypatch.setattr(llm_client, "_get_llm", lambda: brief_llm)

    analytics = run_market_analytics(
        jobs=[
            {
                "id": "j1",
                "title": "Data Engineer",
                "company": "Acme",
                "location": "Bengaluru",
                "country": "in",
                "salary_min": 1_800_000.0,
                "salary_max": 2_200_000.0,
                "salary_is_predicted": False,
                "description": "Python SQL AWS",
            }
        ],
        total_api_count=10,
        fetched_count=1,
        country="in",
        target_role="Data Engineer",
    )
    brief_out = nodes.brief_node({"parsed_query": parsed_valid.model_dump(), "analytics": analytics.model_dump()})
    assert brief_llm.structured_calls == 2
    assert "source=fallback(" in brief_out["trace"][0]
    assert "999" not in brief_out["brief_markdown"]
    assert "9,876,543" not in brief_out["brief_markdown"]


def test_cli_main_end_to_end_with_trace_and_output_files(tmp_path: Path, capsys) -> None:
    import app as cli_app

    prefix = tmp_path / "cli_brief"
    exit_code = cli_app.main(
        [
            "-q",
            "Senior Backend Engineer in Bengaluru",
            "--currency",
            "USD",
            "--show-trace",
            "--save-prefix",
            str(prefix),
        ]
    )
    assert exit_code == 0
    captured = capsys.readouterr().out
    assert "Execution Trace" in captured
    assert "Talent Market Brief" in captured
    assert prefix.with_suffix(".json").exists()
    assert prefix.with_suffix(".md").exists()
    assert '"currency": "USD"' in prefix.with_suffix(".json").read_text(encoding="utf-8")


def test_max_results_per_query_env_propagates_across_intake_plan_and_broaden(monkeypatch) -> None:
    from langchain_core.messages import AIMessage

    from src import llm as llm_client
    from src import nodes

    monkeypatch.setenv("SCOUT_MAX_RESULTS_PER_QUERY", "12")

    # 1. Heuristic intake -> deterministic plan -> broaden_node
    intake_out = nodes.intake_node({"raw_query": "Senior Backend Engineer in Raleigh, NC"})
    assert intake_out["parsed_query"]["results_per_query"] == 12

    plan_out = nodes.plan_node({"parsed_query": intake_out["parsed_query"]})
    assert all(q["results_per_page"] == 12 for q in plan_out["search_plan"]["queries"])

    broaden_out = nodes.broaden_node({"parsed_query": intake_out["parsed_query"], "retry_count": 0})
    assert all(q["results_per_page"] == 12 for q in broaden_out["search_plan"]["queries"])

    # 2. LLM intake + LLM plan clamping when model asks for 50 despite SCOUT_MAX_RESULTS_PER_QUERY=12
    from src.state import ParsedQuery

    llm_parsed = ParsedQuery(
        role="Backend Engineer",
        location="Raleigh, NC",
        country="us",
        results_per_query=50,
    )
    tool_msg = AIMessage(
        content="",
        tool_calls=[
            {
                "id": "c1",
                "name": "search_adzuna_jobs",
                "args": {
                    "what": "Backend Engineer",
                    "where": "Raleigh, NC",
                    "country": "us",
                    "results_per_page": 50,
                    "page": 1,
                },
            },
            {
                "id": "c2",
                "name": "search_adzuna_jobs",
                "args": {
                    "what": "Backend Engineer",
                    "where": "Raleigh, NC",
                    "country": "us",
                    "page": 2,
                },
            },
        ],
    )
    fake_llm = _ScriptedFakeLLM(
        "fake-cap",
        structured_outcomes=[llm_parsed],
        tool_outcomes=[tool_msg],
    )
    monkeypatch.setattr(llm_client, "_get_llm", lambda: fake_llm)
    monkeypatch.setattr(llm_client, "_get_fallback_llm", lambda _p: None)

    llm_intake_out = nodes.intake_node({"raw_query": "Backend Engineer in Raleigh, NC"})
    assert llm_intake_out["parsed_query"]["results_per_query"] == 12

    llm_plan_out = nodes.plan_node({"parsed_query": llm_intake_out["parsed_query"]})
    assert all(q["results_per_page"] == 12 for q in llm_plan_out["search_plan"]["queries"])


def test_widen_location_expands_all_us_states_and_dc() -> None:
    from src.nodes.search import US_STATE_NAMES, _widen_location

    assert len(US_STATE_NAMES) == 51
    assert _widen_location("Raleigh, NC") == "North Carolina"
    assert _widen_location("Columbus, OH") == "Ohio"
    assert _widen_location("Washington, DC") == "District of Columbia"
