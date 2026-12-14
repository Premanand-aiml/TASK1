"""Tests for the FastAPI web UI, LangGraph Store currency memory, and edge cases."""

from __future__ import annotations

from fastapi.testclient import TestClient
from langgraph.store.memory import InMemoryStore

from app.analysis import analyze_postings, extract_skills, summarize_batches_with_llm
from app.config import Settings, infer_country_with_status
from app.graph import build_graph
from app.nodes import heuristic_parse
from app.report import _sanitise, build_brief, deterministic_draft
from app.schemas import BatchInsight, BriefDraft, Confidence, HiringOutlook, Insight, Outlook, Recommendation
from app.web import app


def _mock_settings() -> Settings:
    return Settings(
        llm_api_key="",
        llm_base_url="",
        llm_model="",
        adzuna_app_id="test_id",
        adzuna_app_key="test_key",
        min_postings=2,
        batch_size=200,
        max_search_retries=2,
    )


def test_heuristic_parse_optional_fields():
    parsed = heuristic_parse("Senior Data Analyst, Bangalore remote INR")
    assert parsed.seniority == "senior"
    assert parsed.work_mode == "remote"
    assert parsed.preferred_currency == "INR"
    assert parsed.location == "Bangalore"
    assert parsed.is_clear is True


def test_remote_india_routing_and_ambiguous_role():
    country, currency, matched = infer_country_with_status("Remote, India")
    assert (country, currency, matched) == ("in", "INR", True)
    parsed = heuristic_parse("Remote, India")
    assert parsed.location == "India"
    assert parsed.work_mode == "remote"
    assert parsed.is_clear is False


def test_unsupported_location_reports_fallback():
    country, currency, matched = infer_country_with_status("Dubai")
    assert (country, currency, matched) == ("us", "USD", False)


def test_llm_batch_analysis_splits_over_200(monkeypatch):
    calls = []

    class _FakeStructured:
        def invoke(self, prompt):
            calls.append(prompt)
            return BatchInsight(
                key_themes=[f"Theme {len(calls)}"],
                additional_skills=["Looker"],
                salary_notes="Mostly annualised pay.",
            )

    class _FakeLLM:
        def with_structured_output(self, schema):
            return _FakeStructured()

    monkeypatch.setattr("app.llm.get_llm", lambda: _FakeLLM())
    postings = [
        {"id": str(i), "title": "Data Analyst", "company": "Acme", "location": "Austin", "description": "SQL"}
        for i in range(450)
    ]
    out = summarize_batches_with_llm(postings, batch_size=200)
    assert out["llm_batches"] == 3
    assert len(calls) == 3
    assert "Looker" in out["extra_skills"]


def test_non_tech_skills_detected():
    skills = extract_skills("Registered Nurse with strong Patient Care, Communication and Compliance")
    assert {"Nursing", "Healthcare", "Communication", "Compliance"}.issubset(skills)


def test_sanitise_enforces_confidence_thresholds():
    postings = [
        {
            "id": str(i),
            "title": "Data Analyst",
            "company": f"Co{i}",
            "location": "Bangalore",
            "created": "2026-12-01T00:00:00Z",
            "description": "Python SQL",
            "salary_min": 50000,
            "salary_max": 60000,
            "currency": "USD",
        }
        for i in range(15)
    ]
    analysis = analyze_postings(postings)
    base = deterministic_draft({"job_title": "Data Analyst", "location": "Bangalore"}, analysis, _mock_settings())
    llm_draft = BriefDraft(
        summary="A clear summary of at least twenty characters.",
        insights=[Insight(description="15 postings mention SQL.", confidence=Confidence.HIGH, posting_count=15)],
        recommendation=Recommendation(suggested_title="Data Analyst", salary_band="$55k", top_skills=["SQL"]),
        hiring_outlook=Outlook(verdict=HiringOutlook.FAVOURABLE, reason="Healthy demand."),
    )
    cleaned = _sanitise(llm_draft, base, analysis)
    assert cleaned.insights[0].confidence == Confidence.MEDIUM


def test_predicted_salary_limitation_recorded():
    postings = [
        {
            "id": "1",
            "title": "Data Analyst",
            "company": "Acme",
            "location": "Austin",
            "created": "2026-12-01T00:00:00Z",
            "description": "SQL",
            "salary_min": 70000,
            "salary_max": 80000,
            "salary_is_predicted": True,
            "currency": "USD",
        }
    ]
    analysis = analyze_postings(postings)
    brief = build_brief({"user_request": "Data Analyst, Austin", "job_title": "Data Analyst", "location": "Austin"}, analysis)
    assert any("predicted" in lim.lower() for lim in brief.run_notes.limitations)


def test_web_endpoints_hitl_evidence_and_store_memory(monkeypatch, tmp_path):
    monkeypatch.setattr("app.web.get_settings", _mock_settings)
    monkeypatch.setattr("app.nodes.get_settings", _mock_settings)
    monkeypatch.setattr("app.report.get_settings", _mock_settings)
    monkeypatch.setattr("app.nodes.get_llm", lambda: None)
    monkeypatch.setattr("app.llm.get_llm", lambda: None)

    def _fake_adzuna(what, where="", max_pages=2, **kwargs):
        return {
            "postings": [
                {
                    "id": f"p-{i}",
                    "title": what,
                    "company": f"Co{i}",
                    "location": where or "Austin",
                    "created": "2026-12-01T00:00:00Z",
                    "description": "Python SQL PostgreSQL",
                    "salary_min": 60000,
                    "salary_max": 60000,
                    "salary_is_predicted": False,
                    "redirect_url": f"https://example.com/job/{i}",
                    "currency": "USD",
                }
                for i in range(5)
            ],
            "count": 5,
            "error": None,
            "country": "us",
            "currency": "USD",
        }

    monkeypatch.setattr("app.nodes.adzuna_search", _fake_adzuna)
    store = InMemoryStore()
    monkeypatch.setattr("app.web._store", store)
    monkeypatch.setattr("app.web._graph", build_graph(store=store))

    client = TestClient(app)

    assert client.get("/").status_code == 200
    assert client.get("/api/health").json()["remembered_currency"] == "USD"
    assert "samples" in client.get("/api/samples").json()

    # Run 1: select INR + Senior + remote -> cleanly passed to search without polluting where
    r_inr = client.post(
        "/api/run",
        json={"request": "Data Analyst, Dubai", "seniority": "Senior", "work_mode": "remote", "currency": "INR"},
    )
    assert r_inr.status_code == 200
    d_inr = r_inr.json()
    assert d_inr["status"] == "completed"
    assert d_inr["analysis"]["compensation"]["reporting_currency"] == "INR"
    assert d_inr["analysis"]["compensation"]["median"] == 5_000_000
    assert "₹" in d_inr["brief"]["recommendation"]["salary_band"]
    assert len(d_inr["evidence_postings"]) == 5
    assert d_inr["evidence_postings"][0]["redirect_url"].startswith("https://")
    assert "Senior" in d_inr["trace"]["tool_args"]["what"]
    assert "remote" in d_inr["trace"]["tool_args"]["what"]
    assert d_inr["trace"]["tool_args"]["where"] == "Dubai"

    # Run 2: ambiguous request WITHOUT currency -> remembers INR from Store, pauses & resumes
    r1 = client.post("/api/run", json={"request": "Engineer, Texas"})
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["status"] == "interrupted"
    assert d1["remembered_currency"] == "INR"

    r2 = client.post("/api/resume", json={"thread_id": d1["thread_id"], "answers": ["Software Engineer", "Austin"]})
    assert r2.status_code == 200
    d2 = r2.json()
    assert d2["status"] == "completed"
    assert d2["analysis"]["compensation"]["reporting_currency"] == "INR"
    assert d2["trace"]["clarified"] is True
