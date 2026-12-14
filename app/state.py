"""LangGraph state schema.

``AgentState`` is the single source of truth that flows through every node.
Using ``TypedDict`` (with ``total=False``) keeps node return values partial:
each node only returns the keys it actually changes, and LangGraph merges them
into the shared state.

Field groups:
  * Request understanding  -> user_request, job_title, location, is_clear, *questions*
  * Retrieval              -> search_params, raw_postings, deduped_postings, search_retries, enough_postings
  * Analysis / output      -> analysis, brief, run_notes, error, final_message
"""

from __future__ import annotations

from typing import Any, TypedDict


class AgentState(TypedDict, total=False):
    # --- Request understanding -------------------------------------------
    user_request: str            # raw text the user typed
    job_title: str               # normalised title, e.g. "Data Analyst"
    location: str                # normalised location, e.g. "Bangalore"
    seniority: str               # optional detail, e.g. "Senior", "Junior"
    work_mode: str               # optional detail, e.g. "remote", "on-site", "hybrid"
    preferred_currency: str      # optional requested currency, e.g. "INR", "USD"
    is_clear: bool               # True when title + location are unambiguous
    clarification_questions: list[str]  # 1-3 targeted questions when ambiguous
    user_answers: list[str]      # answers returned by Command(resume=...)

    # --- Retrieval --------------------------------------------------------
    search_plan: dict[str, Any]        # drafted plan (title variants, location, dates, target)
    search_params: dict[str, Any]      # current Adzuna query (what/where/country/...)
    raw_postings: list[dict[str, Any]]
    deduped_postings: list[dict[str, Any]]
    search_retries: int          # how many broadening retries have happened
    enough_postings: bool        # decision result for conditional edge 2

    # --- Analysis / output ------------------------------------------------
    analysis: dict[str, Any]     # merged demand/compensation/skills stats
    brief: dict[str, Any]        # validated MarketBrief (as dict)
    run_notes: dict[str, Any]    # questions, answers, counts, assumptions
    error: str                   # non-fatal error surface
    final_message: str           # short human-readable status for the CLI
    output_dir: str              # where brief.json / brief.md are written
