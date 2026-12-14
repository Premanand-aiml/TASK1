"""LangGraph wiring.

A real ``StateGraph`` (not a linear chain) with two explicit conditional edges:

  1. parse_request --(Request clear?)--> search_jobs | request_clarification
  2. evaluate_postings --(Enough postings?)--> analyze_market | search_jobs

``request_clarification`` pauses via ``interrupt()`` and resumes with
``Command(resume=...)`` on the same ``thread_id`` (thanks to ``MemorySaver``).
The retry loop is bounded by ``MAX_SEARCH_RETRIES`` inside ``evaluate_postings``.
"""

from __future__ import annotations

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.store.base import BaseStore
from langgraph.store.memory import InMemoryStore

from app.nodes import (
    analyze_market,
    evaluate_postings,
    generate_report,
    parse_request,
    request_clarification,
    route_after_evaluate,
    route_after_parse,
    search_jobs,
)
from app.state import AgentState


def build_graph(
    checkpointer: MemorySaver | None = None,
    store: BaseStore | None = None,
):
    """Compile the agent graph with checkpointer and long-term Store."""
    builder = StateGraph(AgentState)

    builder.add_node("parse_request", parse_request)
    builder.add_node("request_clarification", request_clarification)
    builder.add_node("search_jobs", search_jobs)
    builder.add_node("evaluate_postings", evaluate_postings)
    builder.add_node("analyze_market", analyze_market)
    builder.add_node("generate_report", generate_report)

    builder.add_edge(START, "parse_request")

    # Conditional edge 1: Request clear?
    builder.add_conditional_edges(
        "parse_request",
        route_after_parse,
        {"search_jobs": "search_jobs", "request_clarification": "request_clarification"},
    )
    builder.add_edge("request_clarification", "search_jobs")

    builder.add_edge("search_jobs", "evaluate_postings")

    # Conditional edge 2: Enough postings?
    builder.add_conditional_edges(
        "evaluate_postings",
        route_after_evaluate,
        {"analyze_market": "analyze_market", "search_jobs": "search_jobs"},
    )

    builder.add_edge("analyze_market", "generate_report")
    builder.add_edge("generate_report", END)

    return builder.compile(
        checkpointer=checkpointer or MemorySaver(),
        store=store or InMemoryStore(),
    )


# Default compiled graph with an in-memory checkpointer + Store.
default_store = InMemoryStore()
graph = build_graph(store=default_store)
