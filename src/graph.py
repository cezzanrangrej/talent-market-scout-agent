"""LangGraph StateGraph wiring with InMemorySaver checkpointer."""

from __future__ import annotations

from typing import Literal

from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from src.nodes import (
    analyze_node,
    brief_node,
    clarify_node,
    fetch_node,
    intake_node,
    plan_node,
)
from src.state import AgentState


def route_after_intake(state: AgentState) -> Literal["clarify", "plan"]:
    """Route to clarify if the query lacks a clear target role, otherwise plan."""
    if state.get("needs_clarification"):
        return "clarify"
    return "plan"


def build_graph(checkpointer: BaseCheckpointSaver | None = None):
    """Build and compile the Talent Market Scout StateGraph."""
    builder = StateGraph(AgentState)

    builder.add_node("intake", intake_node)
    builder.add_node("clarify", clarify_node)
    builder.add_node("plan", plan_node)
    builder.add_node("fetch", fetch_node)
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
    builder.add_edge("fetch", "analyze")
    builder.add_edge("analyze", "brief")
    builder.add_edge("brief", END)

    memory = checkpointer if checkpointer is not None else InMemorySaver()
    return builder.compile(checkpointer=memory)
