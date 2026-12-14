"""Adzuna Jobs API integration.

The network call is wrapped in a LangChain ``@tool`` so it can be *bound to the
LLM* and invoked through real tool calling. The underlying :func:`adzuna_search`
is a plain function so tests can call it directly with mocked HTTP responses.

Design goals:
  * never crash a run — every failure returns an ``error`` string plus whatever
    postings were collected so far;
  * handle pagination, timeouts, HTTP errors and rate limits (429);
  * normalise provider JSON into a small, stable posting schema.
"""

from __future__ import annotations

import json
from typing import Any

import requests
from langchain_core.tools import tool

from app.config import Settings, get_settings, infer_country_with_status

ADZUNA_BASE = "https://api.adzuna.com/v1/api/jobs"
DEFAULT_TIMEOUT = 15
MAX_RESULTS_PER_PAGE = 50  # Adzuna hard limit


def normalize_posting(raw: dict[str, Any], country: str, currency: str) -> dict[str, Any]:
    """Convert one Adzuna result into our stable posting schema."""
    company = (raw.get("company") or {}).get("display_name") or "Unknown employer"
    location = (raw.get("location") or {}).get("display_name") or ""
    category = (raw.get("category") or {}).get("label") or ""
    return {
        "id": str(raw.get("id") or ""),
        "title": (raw.get("title") or "").strip(),
        "company": company.strip(),
        "location": location.strip(),
        "created": raw.get("created"),  # ISO-8601 timestamp
        "description": raw.get("description") or "",
        "salary_min": raw.get("salary_min"),
        "salary_max": raw.get("salary_max"),
        "salary_is_predicted": bool(raw.get("salary_is_predicted", 0)),
        "contract_time": raw.get("contract_time"),
        "contract_type": raw.get("contract_type"),
        "category": category,
        "redirect_url": raw.get("redirect_url") or "",
        "country": country,
        "currency": currency,
    }


def adzuna_search(
    what: str,
    where: str = "",
    max_pages: int = 2,
    results_per_page: int = MAX_RESULTS_PER_PAGE,
    max_days_old: int | None = None,
    settings: Settings | None = None,
    timeout: int = DEFAULT_TIMEOUT,
) -> dict[str, Any]:
    """Query Adzuna and return ``{postings, count, error, country, currency}``.

    Never raises for expected failures; inspect ``error`` instead.
    """
    settings = settings or get_settings()
    if not settings.adzuna_enabled:
        return {
            "postings": [],
            "count": 0,
            "error": "Adzuna credentials are missing (ADZUNA_APP_ID / ADZUNA_APP_KEY).",
            "country": "",
            "currency": "",
        }

    country, currency, country_matched = infer_country_with_status(where or what)
    results_per_page = max(1, min(int(results_per_page), MAX_RESULTS_PER_PAGE))
    max_pages = max(1, int(max_pages))

    postings: list[dict[str, Any]] = []
    total_count = 0
    error: str | None = None

    for page in range(1, max_pages + 1):
        params: dict[str, Any] = {
            "app_id": settings.adzuna_app_id,
            "app_key": settings.adzuna_app_key,
            "what": what,
            "results_per_page": results_per_page,
            "content-type": "application/json",
        }
        if where:
            params["where"] = where
        if max_days_old:
            params["max_days_old"] = int(max_days_old)

        try:
            resp = requests.get(
                f"{ADZUNA_BASE}/{country}/search/{page}",
                params=params,
                timeout=timeout,
            )
        except requests.Timeout:
            error = "Adzuna request timed out."
            break
        except requests.RequestException as exc:  # DNS, connection reset, etc.
            error = f"Adzuna request failed: {exc.__class__.__name__}."
            break

        if resp.status_code == 429:
            error = "Adzuna rate limit hit (HTTP 429)."
            break
        if resp.status_code >= 400:
            error = f"Adzuna returned HTTP {resp.status_code}."
            break

        try:
            data = resp.json()
        except ValueError:
            error = "Adzuna returned a non-JSON response."
            break

        results = data.get("results") or []
        total_count = int(data.get("count") or total_count or 0)
        if not results:
            break

        postings.extend(normalize_posting(r, country, currency) for r in results)
        if len(results) < results_per_page:
            break  # last page reached

    return {
        "postings": postings,
        "count": total_count or len(postings),
        "error": error,
        "country": country,
        "currency": currency,
        "country_matched": country_matched,
    }


def build_adzuna_tool(settings: Settings | None = None):
    """Return a LangChain tool bound to the configured Adzuna credentials."""
    settings = settings or get_settings()

    @tool("search_adzuna_jobs")
    def search_adzuna_jobs(what: str, where: str = "", max_pages: int = 2) -> str:
        """Search the live Adzuna Jobs API for real job postings.

        Args:
            what: Job title or keywords to search for, e.g. "Data Analyst".
            where: Location to search in, e.g. "Bangalore" or "Texas".
            max_pages: How many result pages to fetch (<=50 postings per page).

        Returns:
            JSON with ``postings`` (list), ``count`` (int), ``error`` (str or
            null), ``country`` and ``currency``.
        """
        result = adzuna_search(what=what, where=where, max_pages=max_pages, settings=settings)
        return json.dumps(result, ensure_ascii=False, default=str)

    return search_adzuna_jobs
