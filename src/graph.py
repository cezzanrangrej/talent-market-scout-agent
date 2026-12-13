"""LangGraph StateGraph wiring with InMemorySaver checkpointer and bounded retry loop."""

from __future__ import annotations

from typing import Literal

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore

from src.config import MAX_BROADEN_RETRIES, get_min_postings_threshold
from src.nodes import (
    analyze_node,
    brief_node,
    broaden_node,
    clarify_node,
    fetch_node,
    intake_node,
    plan_node,
    reject_node,
)
from src.state import AgentState

MIN_POSTINGS_THRESHOLD = get_min_postings_threshold()


def route_after_intake(state: AgentState) -> Literal["clarify", "plan", "reject"]:
    """Route out-of-scope inputs to reject, ambiguous hiring queries to clarify, else plan."""
    if state.get("out_of_scope"):
        return "reject"
    if state.get("needs_clarification"):
        return "clarify"
    return "plan"


def route_after_fetch(state: AgentState) -> Literal["broaden", "analyze"]:
    """Broaden search and re-fetch if postings are sparse, capped at MAX_BROADEN_RETRIES."""
    if state.get("fatal_error"):
        return "analyze"
    deduped_jobs = state.get("deduped_jobs") or []
    retry_count = int(state.get("retry_count") or 0)
    if len(deduped_jobs) < MIN_POSTINGS_THRESHOLD and retry_count < MAX_BROADEN_RETRIES:
        return "broaden"
    return "analyze"


def build_graph(
    checkpointer: BaseCheckpointSaver | None = None,
    store: BaseStore | None = None,
):
    """Build and compile the Talent Market Scout StateGraph with checkpointer and long-term Store."""
    builder = StateGraph(AgentState)

    builder.add_node("intake", intake_node)
    builder.add_node("clarify", clarify_node)
    builder.add_node("reject", reject_node)
    builder.add_node("plan", plan_node)
    builder.add_node("fetch", fetch_node)
    builder.add_node("broaden", broaden_node)
    builder.add_node("analyze", analyze_node)
    builder.add_node("brief", brief_node)

    builder.add_edge(START, "intake")
    builder.add_conditional_edges(
        "intake",
        route_after_intake,
        {
            "clarify": "clarify",
            "plan": "plan",
            "reject": "reject",
        },
    )
    builder.add_edge("clarify", "intake")
    builder.add_edge("reject", END)
    builder.add_edge("plan", "fetch")
    builder.add_conditional_edges(
        "fetch",
        route_after_fetch,
        {
            "broaden": "broaden",
            "analyze": "analyze",
        },
    )
    builder.add_edge("broaden", "fetch")
    builder.add_edge("analyze", "brief")
    builder.add_edge("brief", END)

    memory = checkpointer if checkpointer is not None else InMemorySaver()
    mem_store = store if store is not None else InMemoryStore()
    return builder.compile(checkpointer=memory, store=mem_store)