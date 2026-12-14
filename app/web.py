"""Standalone FastAPI web UI for the Talent Market Scout Agent.

Run with:
    python -m app.web

Opens http://127.0.0.1:8000 in your default browser and serves a focused
dashboard that handles LangGraph ``interrupt()`` pauses, ``Command(resume=...)``
resumptions, ``InMemoryStore`` currency memory, and traceable posting evidence.
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
import uuid
import webbrowser
from pathlib import Path
from typing import Any

# Allow running directly as `python app/web.py` as well as `python -m app.web`.
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from langgraph.store.memory import InMemoryStore
from langgraph.types import Command
from pydantic import BaseModel, Field

from app.analysis import extract_skills, normalize_salary
from app.config import CURRENCY_SYMBOLS, REPORTING_CURRENCY, from_usd, get_settings, normalize_currency
from app.graph import build_graph
from app.report import render_markdown
from app.schemas import MarketBrief

STATIC_DIR = Path(__file__).resolve().parent / "static"
SAMPLES_DIR = _ROOT / "samples"

app = FastAPI(title="Talent Market Scout Agent", version="1.0.0")
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# Compiled graph with MemorySaver (per-thread pause/resume) + InMemoryStore (preferences).
_store = InMemoryStore()
_graph = build_graph(store=_store)


class RunRequest(BaseModel):
    request: str = Field(..., min_length=1, description="Hiring request, e.g. 'Data Analyst, Bangalore'")
    seniority: str = Field(default="", description="Optional seniority: Junior, Mid, Senior, Lead")
    work_mode: str = Field(default="", description="Optional work mode: remote, hybrid, on-site")
    currency: str = Field(default="", description="Optional target currency (empty = use remembered/auto)")


class ResumeRequest(BaseModel):
    thread_id: str = Field(..., min_length=1)
    answers: list[str] = Field(default_factory=list)


def _remembered_currency() -> str:
    item = _store.get(("preferences", "default"), "currency")
    raw = (item.value or {}).get("currency") if item else None
    return normalize_currency(raw)


def _build_trace(result: dict[str, Any], interrupted: bool) -> dict[str, Any]:
    """Summarise which LangGraph nodes, routing decisions, and tool calls ran."""
    clarified = bool(result.get("clarification_questions")) or bool(result.get("user_answers"))
    retries = int(result.get("search_retries") or 0)
    search_params = result.get("search_params") or {}
    analysis = result.get("analysis") or {}
    if interrupted:
        active_node = "request_clarification"
        visited = ["parse_request", "request_clarification"]
    else:
        active_node = "generate_report"
        visited = ["parse_request"]
        if clarified:
            visited.append("request_clarification")
        visited.extend(["search_jobs", "evaluate_postings", "analyze_market", "generate_report"])
    return {
        "visited": visited,
        "active_node": active_node,
        "interrupted": interrupted,
        "clarified": clarified,
        "search_retries": retries,
        "used_tool": bool(search_params.get("used_tool")),
        "tool_args": search_params.get("tool_args") or {
            "what": search_params.get("what", ""),
            "where": search_params.get("where", ""),
        },
        "country": search_params.get("country", ""),
        "location_fallback_note": search_params.get("location_fallback_note", ""),
        "broadened": search_params.get("broadened", ""),
        "batches": analysis.get("batches", 0),
        "llm_batches": (analysis.get("llm_batch_analysis") or {}).get("llm_batches", 0),
    }


def _evidence_postings(postings: list[dict[str, Any]], target_currency: str, limit: int = 15) -> list[dict[str, Any]]:
    ccy = normalize_currency(target_currency)
    sym = CURRENCY_SYMBOLS.get(ccy, f"{ccy} ")
    rows: list[dict[str, Any]] = []
    for p in postings[:limit]:
        sal = normalize_salary(p)
        if sal["disclosed"] and sal["low_usd"] is not None and sal["high_usd"] is not None:
            lo = from_usd(sal["low_usd"], ccy)
            hi = from_usd(sal["high_usd"], ccy)
            sal_text = f"{sym}{lo:,.0f}" if round(lo) == round(hi) else f"{sym}{lo:,.0f} – {sym}{hi:,.0f}"
        else:
            sal_text = "Not disclosed"
        skills = sorted(extract_skills(f"{p.get('title') or ''} {p.get('description') or ''}"))
        rows.append(
            {
                "title": p.get("title") or "Untitled role",
                "company": p.get("company") or "Unknown employer",
                "location": p.get("location") or "",
                "created": (p.get("created") or "")[:10],
                "salary_display": sal_text,
                "salary_is_predicted": bool(p.get("salary_is_predicted")),
                "skills": skills[:5],
                "redirect_url": p.get("redirect_url") or "",
            }
        )
    return rows


def _format_graph_response(thread_id: str, result: dict[str, Any]) -> dict[str, Any]:
    currency = normalize_currency(result.get("preferred_currency") or _remembered_currency())
    interrupts = result.get("__interrupt__")
    if interrupts:
        raw_val = interrupts[0].value
        questions = raw_val.get("questions", []) if isinstance(raw_val, dict) else []
        return {
            "status": "interrupted",
            "thread_id": thread_id,
            "questions": questions,
            "remembered_currency": currency,
            "trace": _build_trace(result, interrupted=True),
        }

    brief_dict = result.get("brief")
    markdown = ""
    if brief_dict:
        brief = MarketBrief.model_validate(brief_dict)
        markdown = render_markdown(brief)

    deduped = result.get("deduped_postings") or []
    return {
        "status": "completed",
        "thread_id": thread_id,
        "brief": brief_dict,
        "markdown": markdown,
        "analysis": result.get("analysis") or {},
        "search_plan": result.get("search_plan") or {},
        "remembered_currency": currency,
        "evidence_postings": _evidence_postings(deduped, currency),
        "error": result.get("error") or "",
        "final_message": result.get("final_message") or "",
        "trace": _build_trace(result, interrupted=False),
    }


@app.get("/", include_in_schema=False)
def index() -> FileResponse:
    page = STATIC_DIR / "index.html"
    if not page.exists():
        raise HTTPException(status_code=404, detail="UI frontend not found.")
    return FileResponse(page)


@app.get("/api/health")
def health() -> dict[str, Any]:
    settings = get_settings()
    return {
        "status": "ok",
        "adzuna_enabled": settings.adzuna_enabled,
        "llm_enabled": settings.llm_enabled,
        "llm_model": settings.llm_model if settings.llm_enabled else None,
        "remembered_currency": _remembered_currency(),
        "min_postings": settings.min_postings,
        "batch_size": settings.batch_size,
        "max_search_retries": settings.max_search_retries,
    }


@app.get("/api/samples")
def list_samples() -> dict[str, Any]:
    items: list[dict[str, Any]] = []
    if not SAMPLES_DIR.exists():
        return {"samples": items}

    for folder in sorted(SAMPLES_DIR.iterdir()):
        brief_path = folder / "brief.json"
        if not folder.is_dir() or not brief_path.exists():
            continue
        try:
            brief_data = json.loads(brief_path.read_text(encoding="utf-8"))
            brief = MarketBrief.model_validate(brief_data)
            items.append(
                {
                    "id": folder.name,
                    "title": brief.run_notes.original_request,
                    "brief": brief.model_dump(mode="json"),
                    "markdown": render_markdown(brief),
                }
            )
        except Exception:
            continue
    return {"samples": items}


@app.post("/api/run")
def run_agent(payload: RunRequest) -> dict[str, Any]:
    settings = get_settings()
    if not settings.adzuna_enabled:
        raise HTTPException(
            status_code=400,
            detail="Adzuna API credentials (ADZUNA_APP_ID / ADZUNA_APP_KEY) are missing in .env.",
        )

    thread_id = f"web-{uuid.uuid4().hex[:8]}"
    config = {"configurable": {"thread_id": thread_id}}
    initial: dict[str, Any] = {
        "user_request": payload.request.strip(),
        "search_retries": 0,
        "output_dir": f"outputs/web/{thread_id}",
    }
    if payload.seniority.strip():
        initial["seniority"] = payload.seniority.strip()
    if payload.work_mode.strip():
        initial["work_mode"] = payload.work_mode.strip()
    if payload.currency.strip():
        initial["preferred_currency"] = normalize_currency(payload.currency)

    result = _graph.invoke(initial, config)
    return _format_graph_response(thread_id, result)


@app.post("/api/resume")
def resume_agent(payload: ResumeRequest) -> dict[str, Any]:
    config = {"configurable": {"thread_id": payload.thread_id}}
    cleaned = [a.strip() for a in payload.answers]
    result = _graph.invoke(Command(resume=cleaned), config)
    return _format_graph_response(payload.thread_id, result)


def main(argv: list[str] | None = None) -> int:
    import uvicorn

    parser = argparse.ArgumentParser(description="Talent Market Scout Web UI")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8000, help="Port (default 8000)")
    parser.add_argument("--no-browser", action="store_true", help="Do not auto-open browser")
    args = parser.parse_args(argv)

    url = f"http://{args.host}:{args.port}"
    if not args.no_browser:
        def _open() -> None:
            time.sleep(1.0)
            webbrowser.open(url)
        threading.Thread(target=_open, daemon=True).start()

    print(f"Starting Talent Market Scout Web UI at {url}")
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
