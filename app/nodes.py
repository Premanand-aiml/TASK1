"""LangGraph nodes.

Each node is a small, testable function ``(state) -> partial_state``. Risk is
contained: retrieval/LLM failures become an ``error`` string, never a crash.

Flow:
  parse_request → (clear?) → search_jobs → evaluate_postings → (enough?)
                                                   ↑                 │ no (retry ≤2)
                                                   └─────────────────┘
  request_clarification (interrupt) → search_jobs
  analyze_market → generate_report
"""

from __future__ import annotations

import json
import re
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.types import interrupt

from app.config import Settings, get_settings, infer_country
from app.analysis import analyze_postings, dedupe_postings
from app.llm import get_llm
from app.report import build_brief, save_brief
from app.schemas import ParsedRequest
from app.state import AgentState
from app.tools import adzuna_search, build_adzuna_tool

# Titles that are too generic to search without clarification.
VAGUE_TITLES = {
    "engineer", "developer", "analyst", "manager", "designer", "consultant",
    "specialist", "scientist", "architect", "administrator", "technician",
    "accountant", "recruiter", "marketer", "executive", "officer", "lead",
    "director", "coordinator", "assistant", "clerk", "operator", "agent",
}

COUNTRY_LABELS = {
    "in": "India", "us": "United States", "gb": "United Kingdom", "ca": "Canada",
    "au": "Australia", "de": "Germany", "fr": "France", "nl": "Netherlands",
    "sg": "Singapore", "za": "South Africa", "nz": "New Zealand", "br": "Brazil",
}

_SENIORITY_WORDS = {
    "senior", "junior", "lead", "principal", "staff", "head", "chief",
    "remote", "contract", "full-time", "fulltime", "part-time", "intern",
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def _tokens(text: str) -> list[str]:
    return [t for t in re.split(r"[^A-Za-z0-9+#\.]+", text or "") if t]


def heuristic_parse(request: str) -> ParsedRequest:
    """Rule-based fallback parser used when no LLM is configured."""
    text = (request or "").strip()
    title, location = text, ""
    if "," in text:
        title, location = [p.strip() for p in text.split(",", 1)]
    elif re.search(r"\s+in\s+", text, re.IGNORECASE):
        title, location = re.split(r"\s+in\s+", text, maxsplit=1, flags=re.IGNORECASE)
        title, location = title.strip(), location.strip()

    title = title.strip()
    location = location.strip()
    lowered = title.lower()
    is_vague = lowered in VAGUE_TITLES or len(_tokens(title)) <= 1

    is_clear = (not is_vague) and bool(location)

    questions: list[str] = []
    if is_vague:
        questions.append(f"What type of {title or 'role'} are you targeting (e.g. software, data, mechanical)?")
    if not location:
        questions.append("Which city, region or country should I search in?")
    if not questions and not is_clear:
        questions.append("What seniority level and location should I focus on?")

    return ParsedRequest(
        job_title=title or request,
        location=location,
        is_clear=is_clear,
        clarifying_questions=questions[:3],
    )


_PARSE_SYSTEM = (
    "You extract structured job-search intent from a user's request. "
    "Return a normalised job title and a location, and decide whether the request "
    "is clear enough to search immediately. A request is clear only when it names a "
    "SPECIFIC role (e.g. 'Data Analyst', 'Backend Engineer') AND a usable location. "
    "Vague roles such as 'Engineer' or 'Manager' without a domain, or a missing "
    "location, are NOT clear. When not clear, ask 1-3 short, targeted questions that "
    "would most improve the search. Never ask more than 3."
)

_REFINE_SYSTEM = (
    "You are refining a job search after clarification. Given the original request "
    "and the user's answers, return the best normalised job title and location to "
    "search. Set is_clear to True if you now have a specific role and location."
)


def _coerce_answers(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value]
    if isinstance(value, dict):
        # Accept {"answers": [...]} or {"0": "..."}.
        if "answers" in value:
            return _coerce_answers(value["answers"])
        return [str(v) for v in value.values() if str(v).strip()]
    if isinstance(value, (list, tuple)):
        return [str(v).strip() for v in value if str(v).strip()]
    return [str(value)]


# ---------------------------------------------------------------------------
# Node 1 — understand the request
# ---------------------------------------------------------------------------
def parse_request(state: AgentState) -> dict[str, Any]:
    request = (state.get("user_request") or "").strip()
    fallback = heuristic_parse(request)
    parsed = fallback

    llm = get_llm()
    if llm is not None:
        try:
            structured = llm.with_structured_output(ParsedRequest)
            result = structured.invoke([SystemMessage(content=_PARSE_SYSTEM), HumanMessage(content=request)])
            if isinstance(result, ParsedRequest) and result.job_title.strip():
                parsed = result
        except Exception:  # LLM/tool/schema failure -> deterministic fallback
            parsed = fallback

    # Guard rails: enforce the shape the graph relies on.
    job_title = (parsed.job_title or request).strip()
    location = (parsed.location or "").strip()
    is_clear = bool(parsed.is_clear) and bool(location) and job_title.lower() not in VAGUE_TITLES
    questions = [q.strip() for q in (parsed.clarifying_questions or []) if str(q).strip()][:3]
    if not is_clear and not questions:
        questions = heuristic_parse(f"{job_title}, {location}").clarifying_questions[:3] or [
            "Which specific role and location should I focus on?"
        ]

    return {
        "job_title": job_title,
        "location": location,
        "is_clear": is_clear,
        "clarification_questions": questions if not is_clear else [],
    }


# ---------------------------------------------------------------------------
# Node 2 — ask for clarification (interrupt + resume)
# ---------------------------------------------------------------------------
def request_clarification(state: AgentState) -> dict[str, Any]:
    questions = state.get("clarification_questions") or [
        "Which specific role and location should I focus on?"
    ]
    # Execution pauses here. On resume, ``answers`` is the value passed to
    # Command(resume=...); the node re-runs and this call returns it.
    answers = _coerce_answers(interrupt({"questions": questions}))

    job_title = state.get("job_title") or ""
    location = state.get("location") or ""

    # Prefer an LLM re-parse that uses the answers; fall back to light heuristics.
    llm = get_llm()
    refined = None
    if llm is not None and answers:
        try:
            structured = llm.with_structured_output(ParsedRequest)
            qa = "; ".join(f"Q{i+1}: {a}" for i, a in enumerate(answers))
            refined = structured.invoke(
                [
                    SystemMessage(content=_REFINE_SYSTEM),
                    HumanMessage(content=f"Original request: {state.get('user_request', '')}\nAnswers: {qa}"),
                ]
            )
        except Exception:
            refined = None

    if isinstance(refined, ParsedRequest):
        job_title = refined.job_title or job_title
        location = refined.location or location
    else:
        if job_title.lower() in VAGUE_TITLES and answers:
            job_title = answers[0]
        if not location and len(answers) > 1:
            location = answers[1]

    return {
        "user_answers": answers,
        "job_title": job_title,
        "location": location,
        "is_clear": True,
    }


# ---------------------------------------------------------------------------
# Node 3 — retrieve postings (real tool calling, with safe fallback)
# ---------------------------------------------------------------------------
def _search_params(state: AgentState) -> dict[str, Any]:
    params = state.get("search_params") or {}
    if params.get("what"):
        return params
    return {
        "what": state.get("job_title") or state.get("user_request", ""),
        "where": state.get("location") or "",
        "max_pages": 2,
    }


_SEARCH_SYSTEM = (
    "You are a job-search agent. Call the 'search_adzuna_jobs' tool exactly once "
    "to retrieve live postings for the user's role and location. Use the provided "
    "'what' and 'where' values."
)


def search_jobs(state: AgentState) -> dict[str, Any]:
    params = _search_params(state)
    tool = build_adzuna_tool()
    postings: list[dict[str, Any]] = []
    error = ""
    used_tool = False

    llm = get_llm()
    if llm is not None:
        try:
            bound = llm.bind_tools([tool])
            response = bound.invoke(
                [
                    SystemMessage(content=_SEARCH_SYSTEM),
                    HumanMessage(
                        content=(
                            f"Find postings. what='{params['what']}' "
                            f"where='{params.get('where', '')}' max_pages={params.get('max_pages', 2)}"
                        )
                    ),
                ]
            )
            for call in getattr(response, "tool_calls", []) or []:
                raw = tool.invoke(call.get("args") or {})
                parsed = json.loads(raw) if isinstance(raw, str) else raw
                postings.extend(parsed.get("postings", []))
                error = parsed.get("error") or error
                used_tool = True
        except Exception as exc:
            error = f"LLM tool-calling failed, used direct search: {exc.__class__.__name__}"

    if not used_tool:
        result = adzuna_search(
            what=params["what"],
            where=params.get("where", ""),
            max_pages=params.get("max_pages", 2),
        )
        postings = result["postings"]
        error = result["error"] or error
        params["country"] = result.get("country", "")
        params["currency"] = result.get("currency", "")

    deduped = dedupe_postings(postings)
    return {
        "search_params": params,
        "raw_postings": postings,
        "deduped_postings": deduped,
        "error": error,
    }


# ---------------------------------------------------------------------------
# Node 4 — enough postings? (conditional edge 2)
# ---------------------------------------------------------------------------
def _broaden(params: dict[str, Any], attempt: int) -> dict[str, Any]:
    country = params.get("country") or infer_country(params.get("where", ""))[0]
    label = COUNTRY_LABELS.get(country, "")
    what = params.get("what", "")
    if attempt == 1:
        return {"what": what, "where": label, "max_pages": 3, "country": country, "broadened": "widened location to country"}
    # attempt 2: also simplify the title by dropping seniority/contract words
    simplified = " ".join(w for w in what.split() if w.lower() not in _SENIORITY_WORDS) or what
    return {"what": simplified, "where": label, "max_pages": 3, "country": country, "broadened": "widened location and simplified title"}


def evaluate_postings(state: AgentState) -> dict[str, Any]:
    settings = get_settings()
    deduped = state.get("deduped_postings") or []
    retries = int(state.get("search_retries") or 0)
    enough = len(deduped) >= settings.min_postings

    if enough or retries >= settings.max_search_retries:
        return {"enough_postings": True, "search_retries": retries}

    new_params = _broaden(state.get("search_params") or {}, retries + 1)
    return {
        "enough_postings": False,
        "search_retries": retries + 1,
        "search_params": new_params,
    }


# ---------------------------------------------------------------------------
# Node 5 — batched analysis
# ---------------------------------------------------------------------------
def analyze_market(state: AgentState) -> dict[str, Any]:
    settings = get_settings()
    postings = state.get("deduped_postings") or []
    analysis = analyze_postings(postings, batch_size=settings.batch_size)
    return {"analysis": analysis}


# ---------------------------------------------------------------------------
# Node 6 — structured report
# ---------------------------------------------------------------------------
def generate_report(state: AgentState) -> dict[str, Any]:
    analysis = state.get("analysis") or analyze_postings(state.get("deduped_postings") or [])
    brief = build_brief(state, analysis)
    output_dir = state.get("output_dir") or "outputs"
    json_path, md_path = save_brief(brief, output_dir)

    total = analysis.get("total_postings", 0)
    return {
        "brief": brief.model_dump(mode="json"),
        "run_notes": brief.run_notes.model_dump(mode="json"),
        "final_message": f"Brief ready: {total} postings analysed -> {json_path} and {md_path}",
    }


# ---------------------------------------------------------------------------
# Conditional edge routers
# ---------------------------------------------------------------------------
def route_after_parse(state: AgentState) -> str:
    """Conditional edge 1: is the request clear?"""
    return "search_jobs" if state.get("is_clear") else "request_clarification"


def route_after_evaluate(state: AgentState) -> str:
    """Conditional edge 2: are there enough postings (or retries exhausted)?"""
    return "analyze_market" if state.get("enough_postings") else "search_jobs"
