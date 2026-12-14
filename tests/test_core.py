"""Core tests — mocked, so they never depend on live APIs or an LLM key.

Run:  pytest -q
"""

from __future__ import annotations

import json

import pytest

from app.analysis import (
    analyze_postings,
    dedupe_postings,
    extract_skills,
    normalize_salary,
    percentile,
)
from app.config import Settings
from app.nodes import evaluate_postings, heuristic_parse, route_after_parse
from app.report import build_brief, render_markdown, save_brief
from app.schemas import Insight, MarketBrief, Recommendation, RunNotes, Outlook, HiringOutlook
from app.tools import adzuna_search


# ---------------------------------------------------------------------------
# Request parsing + routing (conditional edge 1)
# ---------------------------------------------------------------------------
def test_parse_clear_request():
    parsed = heuristic_parse("Data Analyst, Bangalore")
    assert parsed.job_title == "Data Analyst"
    assert parsed.location == "Bangalore"
    assert parsed.is_clear is True
    assert parsed.clarifying_questions == []


def test_parse_ambiguous_request():
    parsed = heuristic_parse("Engineer, Texas")
    assert parsed.is_clear is False
    assert 1 <= len(parsed.clarifying_questions) <= 3


def test_parse_missing_location():
    parsed = heuristic_parse("Data Analyst")
    assert parsed.is_clear is False
    assert parsed.clarifying_questions


def test_route_after_parse():
    assert route_after_parse({"is_clear": True}) == "search_jobs"
    assert route_after_parse({"is_clear": False}) == "request_clarification"


# ---------------------------------------------------------------------------
# Deduplication
# ---------------------------------------------------------------------------
def test_dedupe_by_id():
    postings = [{"id": "1", "title": "A"}, {"id": "1", "title": "A"}, {"id": "2", "title": "B"}]
    assert len(dedupe_postings(postings)) == 2


def test_dedupe_fallback_key():
    p = {"id": "", "title": "Data Analyst", "company": "X", "location": "Y", "created": "2026-01-01"}
    assert len(dedupe_postings([p, dict(p)])) == 1


# ---------------------------------------------------------------------------
# Salary normalisation
# ---------------------------------------------------------------------------
def test_salary_annual():
    out = normalize_salary({"salary_min": 60000, "salary_max": 80000, "currency": "USD"})
    assert out["disclosed"] is True
    assert out["mid_usd"] == 70000


def test_salary_hourly_raw_is_annualised():
    out = normalize_salary(
        {"salary_min": 30, "salary_max": 40, "currency": "USD", "description": "Pay is 30-40 per hour"}
    )
    assert out["period"] == "hour"
    assert out["low_usd"] == pytest.approx(30 * 40 * 52)


def test_salary_missing_is_not_guessed():
    out = normalize_salary({"currency": "INR"})
    assert out["disclosed"] is False


# ---------------------------------------------------------------------------
# Skills (variants merged, counted once per posting)
# ---------------------------------------------------------------------------
def test_skill_variant_merge():
    skills = extract_skills("Postgres / PostgreSQL and JS / JavaScript")
    assert "PostgreSQL" in skills
    assert "JavaScript" in skills


def test_skill_counted_once_per_posting():
    postings = [
        {"id": "1", "description": "Python python PYTHON"},
        {"id": "2", "description": "Python and SQL"},
    ]
    analysis = analyze_postings(postings)
    python = next(s for s in analysis["skills"] if s["skill"] == "Python")
    assert python["count"] == 2


# ---------------------------------------------------------------------------
# Batching (>200) and empty input
# ---------------------------------------------------------------------------
def _make_postings(n: int) -> list[dict]:
    return [
        {
            "id": str(i),
            "title": "Data Analyst",
            "company": f"Co{i % 20}",
            "location": "X",
            "created": "2026-12-01T00:00:00Z",
            "description": "Python SQL Tableau",
            "salary_min": 50000,
            "salary_max": 70000,
            "currency": "USD",
        }
        for i in range(n)
    ]


def test_more_than_200_postings_batched():
    analysis = analyze_postings(_make_postings(450), batch_size=200)
    assert analysis["total_postings"] == 450
    assert analysis["batches"] == 3


def test_empty_postings():
    analysis = analyze_postings([])
    assert analysis["total_postings"] == 0
    assert analysis["compensation"]["median"] is None
    assert analysis["skills"] == []


def test_percentile():
    assert percentile([1, 2, 3, 4], 50) == pytest.approx(2.5)


# ---------------------------------------------------------------------------
# Retry limit (conditional edge 2)
# ---------------------------------------------------------------------------
def _settings() -> Settings:
    return Settings(
        llm_api_key="", llm_base_url="", llm_model="",
        adzuna_app_id="x", adzuna_app_key="y",
        min_postings=10, batch_size=200, max_search_retries=2,
    )


def test_enough_postings_goes_to_analysis(monkeypatch):
    monkeypatch.setattr("app.nodes.get_settings", lambda: _settings())
    out = evaluate_postings({"deduped_postings": _make_postings(15), "search_retries": 0})
    assert out["enough_postings"] is True


def test_not_enough_triggers_broaden(monkeypatch):
    monkeypatch.setattr("app.nodes.get_settings", lambda: _settings())
    out = evaluate_postings(
        {"deduped_postings": _make_postings(2), "search_retries": 0,
         "search_params": {"what": "Engineer", "where": "Texas", "country": "us"}}
    )
    assert out["enough_postings"] is False
    assert out["search_retries"] == 1
    assert "broadened" in out["search_params"]


def test_retry_limit_stops_after_two(monkeypatch):
    monkeypatch.setattr("app.nodes.get_settings", lambda: _settings())
    out = evaluate_postings(
        {"deduped_postings": _make_postings(2), "search_retries": 2,
         "search_params": {"what": "Engineer", "where": "Texas", "country": "us"}}
    )
    assert out["enough_postings"] is True  # proceed with what we have


# ---------------------------------------------------------------------------
# Adzuna handling (mocked HTTP)
# ---------------------------------------------------------------------------
class _FakeResponse:
    def __init__(self, payload, status=200):
        self._payload = payload
        self.status_code = status

    def json(self):
        return self._payload


def test_adzuna_success(monkeypatch):
    payload = {
        "count": 1,
        "results": [
            {"id": "abc", "title": "Data Analyst", "company": {"display_name": "Acme"},
             "location": {"display_name": "Bangalore"}, "salary_min": 800000, "salary_max": 1000000,
             "description": "SQL Python", "created": "2026-12-01T00:00:00Z"}
        ],
    }
    monkeypatch.setattr("app.tools.requests.get", lambda *a, **k: _FakeResponse(payload))
    result = adzuna_search("Data Analyst", "Bangalore", settings=_settings())
    assert result["count"] == 1
    assert result["postings"][0]["company"] == "Acme"
    assert result["error"] is None


def test_adzuna_rate_limit(monkeypatch):
    monkeypatch.setattr("app.tools.requests.get", lambda *a, **k: _FakeResponse({}, status=429))
    result = adzuna_search("X", "Y", settings=_settings())
    assert "429" in result["error"]
    assert result["postings"] == []


def test_adzuna_missing_credentials(monkeypatch):
    s = Settings("", "", "", "", "", 10, 200, 2)
    result = adzuna_search("X", "Y", settings=s)
    assert "credentials" in result["error"].lower()


# ---------------------------------------------------------------------------
# Pydantic validation + report generation
# ---------------------------------------------------------------------------
def test_pydantic_rejects_negative_count():
    with pytest.raises(Exception):
        Insight(description="bad", confidence="High", posting_count=-1)


def test_build_brief_and_save(tmp_path):
    analysis = analyze_postings(_make_postings(30), batch_size=200)
    state = {
        "user_request": "Data Analyst, Bangalore",
        "job_title": "Data Analyst",
        "location": "Bangalore",
        "search_retries": 0,
    }
    brief = build_brief(state, analysis)
    assert isinstance(brief, MarketBrief)
    assert brief.run_notes.total_postings_analyzed == 30

    json_path, md_path = save_brief(brief, tmp_path)
    assert json_path.exists() and md_path.exists()
    saved = json.loads(json_path.read_text(encoding="utf-8"))
    assert saved["summary"]
    assert saved["recommendation"]["suggested_title"] == "Data Analyst"
    assert "## Hiring Outlook" in md_path.read_text(encoding="utf-8")
