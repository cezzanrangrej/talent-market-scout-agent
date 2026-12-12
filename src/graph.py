"""LangGraph StateGraph wiring with InMemorySaver checkpointer and bounded retry loop."""

from __future__ import annotations

import os
from typing import Literal

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from src.nodes import (
    analyze_node,
    brief_node,
    broaden_node,
    clarify_node,
    fetch_node,
    intake_node,
    plan_node,
)
from src.state import AgentState

MIN_POSTINGS_THRESHOLD = int(os.getenv("SCOUT_MIN_POSTINGS", "15") or "15")
MAX_BROADEN_RETRIES = 2


def route_after_intake(state: AgentState) -> Literal["clarify", "plan"]:
    """Route to clarify if the query lacks a clear target role, otherwise plan."""
    if state.get("needs_clarification"):
        return "clarify"
    return "plan"


def route_after_fetch(state: AgentState) -> Literal["broaden", "analyze"]:
    """Broaden search and re-fetch if postings are sparse, capped at MAX_BROADEN_RETRIES."""
    deduped_jobs = state.get("deduped_jobs") or []
    retry_count = int(state.get("retry_count") or 0)
    if len(deduped_jobs) < MIN_POSTINGS_THRESHOLD and retry_count < MAX_BROADEN_RETRIES:
        return "broaden"
    return "analyze"


def build_graph(checkpointer: BaseCheckpointSaver | None = None):
    """Build and compile the Talent Market Scout StateGraph."""
    builder = StateGraph(AgentState)

    builder.add_node("intake", intake_node)
    builder.add_node("clarify", clarify_node)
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
        },
    )
    builder.add_edge("clarify", "intake")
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
    return builder.compile(checkpointer=memory)