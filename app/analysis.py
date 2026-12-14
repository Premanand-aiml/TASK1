"""Deterministic market analysis.

Python does the maths; the LLM only writes prose later. Everything here is a
pure function over plain dicts so it is easy to unit-test and impossible to
"hallucinate" a statistic.

Three dimensions:
  1. Demand & volume  -> counts, recency, top employers
  2. Compensation     -> disclosed %, median, middle-50% band, one currency
  3. Skills           -> counted once per posting, spelling variants merged

Batching: postings are processed in chunks of ``BATCH_SIZE`` (<= 200) and the
partial results are merged, so memory/context usage stays flat as volume grows.
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from datetime import datetime, timezone
from typing import Any, Iterable

from app.config import (
    DAYS_PER_YEAR,
    FX_TO_USD,
    HOURS_PER_WEEK,
    MONTHS_PER_YEAR,
    REPORTING_CURRENCY,
    WEEKS_PER_YEAR,
    from_usd,
    normalize_currency,
)

# ---------------------------------------------------------------------------
# Deduplication
# ---------------------------------------------------------------------------
def _dedupe_key(posting: dict[str, Any]) -> str:
    pid = (posting.get("id") or "").strip()
    if pid:
        return f"id:{pid}"
    basis = "|".join(
        [
            str(posting.get("title", "")).strip().lower(),
            str(posting.get("company", "")).strip().lower(),
            str(posting.get("location", "")).strip().lower(),
            str(posting.get("created", "")).strip(),
        ]
    )
    return "hash:" + hashlib.sha1(basis.encode("utf-8")).hexdigest()


def dedupe_postings(postings: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return unique postings, preserving first-seen order."""
    seen: set[str] = set()
    unique: list[dict[str, Any]] = []
    for posting in postings:
        key = _dedupe_key(posting)
        if key in seen:
            continue
        seen.add(key)
        unique.append(posting)
    return unique


# ---------------------------------------------------------------------------
# Salary normalisation
# ---------------------------------------------------------------------------
# Strong period signals only. A bare word "annual" is too weak (often appears in
# "annual bonus") and Adzuna already annualises its numeric salary fields.
_PERIOD_PATTERNS: list[tuple[str, list[str]]] = [
    ("hour", [r"per\s+hour", r"an\s+hour", r"/\s*hr\b", r"/\s*hour\b", r"\bhourly\b"]),
    ("day", [r"per\s+day", r"/\s*day\b", r"\bdaily\b"]),
    ("month", [r"per\s+month", r"/\s*month\b", r"\bmonthly\b"]),
    ("year", [r"per\s+annum", r"per\s+year", r"/\s*year\b", r"\bannually\b", r"\blpa\b", r"\bp\.?a\.?\b"]),
]

_HARD_CURRENCIES = {"USD", "GBP", "EUR", "CAD", "AUD", "SGD", "NZD", "CHF"}

# If a posting's numeric salary is *small*, an explicit period word probably
# refers to the raw rate rather than an already-annualised figure.
_RAW_RATE_CEILING = {
    "hour": {"hard": 1_000, "other": 10_000},
    "day": {"hard": 5_000, "other": 50_000},
    "month": {"hard": 20_000, "other": 200_000},
}

_ANNUALISE = {
    "hour": HOURS_PER_WEEK * WEEKS_PER_YEAR,
    "day": DAYS_PER_YEAR,
    "month": MONTHS_PER_YEAR,
    "year": 1,
}


def detect_period(text: str) -> str | None:
    """Return an explicit salary period found in text, else ``None``."""
    lowered = (text or "").lower()
    for period, patterns in _PERIOD_PATTERNS:
        if any(re.search(p, lowered) for p in patterns):
            return period
    return None


def _looks_like_raw_rate(amount: float, currency: str, period: str) -> bool:
    ceiling = _RAW_RATE_CEILING.get(period, {})
    if not ceiling:
        return False
    limit = ceiling["hard"] if currency in _HARD_CURRENCIES else ceiling["other"]
    return amount < limit


def _annualise(amount: float, period: str) -> float:
    return amount * _ANNUALISE.get(period, 1)


def _to_usd(amount: float, currency: str) -> float:
    rate = FX_TO_USD.get((currency or "").upper(), 1.0)
    return amount * rate


# Values above this are almost certainly data-entry errors (e.g. 12,00,00,000
# meant as 12,00,000) and would wreck the percentiles.
_MAX_PLAUSIBLE_USD = 10_000_000


def normalize_salary(posting: dict[str, Any]) -> dict[str, Any]:
    """Return annualised USD low/high for one posting.

    Keys: ``disclosed``, ``low_usd``, ``high_usd``, ``mid_usd``, ``period``.
    """
    currency = (posting.get("currency") or "USD").upper()
    raw_low = posting.get("salary_min")
    raw_high = posting.get("salary_max")

    if raw_low in (None, "") and raw_high in (None, ""):
        return {"disclosed": False, "low_usd": None, "high_usd": None, "mid_usd": None, "period": None}

    low = float(raw_low) if raw_low not in (None, "") else None
    high = float(raw_high) if raw_high not in (None, "") else None
    if low is None:
        low = high
    if high is None:
        high = low

    text = posting.get("description") or ""
    explicit = detect_period(text)
    period = "year"
    if explicit and explicit != "year":
        # Only annualise raw-looking rates; otherwise trust Adzuna's annual figure.
        if _looks_like_raw_rate(min(low, high), currency, explicit):
            period = explicit

    low_usd = _to_usd(_annualise(low, period), currency)
    high_usd = _to_usd(_annualise(high, period), currency)
    if low_usd > high_usd:
        low_usd, high_usd = high_usd, low_usd

    if high_usd > _MAX_PLAUSIBLE_USD:
        return {"disclosed": False, "low_usd": None, "high_usd": None, "mid_usd": None, "period": None}

    return {
        "disclosed": True,
        "low_usd": round(low_usd, 2),
        "high_usd": round(high_usd, 2),
        "mid_usd": round((low_usd + high_usd) / 2, 2),
        "period": period,
    }


def percentile(values: list[float], pct: float) -> float | None:
    """Linear-interpolated percentile (0-100). Returns None for empty input."""
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    k = (len(ordered) - 1) * (pct / 100.0)
    lo, hi = math.floor(k), math.ceil(k)
    if lo == hi:
        return ordered[int(k)]
    return ordered[lo] + (ordered[hi] - ordered[lo]) * (k - lo)


def median(values: list[float]) -> float | None:
    return percentile(values, 50)


# ---------------------------------------------------------------------------
# Skills
# ---------------------------------------------------------------------------
SKILL_PATTERNS: dict[str, list[str]] = {
    "Python": [r"\bpython\b"],
    "SQL": [r"\bsql\b"],
    "Excel": [r"\bexcel\b"],
    "Tableau": [r"\btableau\b"],
    "Power BI": [r"\bpower\s*bi\b", r"\bpowerbi\b"],
    "PostgreSQL": [r"\bpostgres(?:ql)?\b"],
    "MySQL": [r"\bmysql\b"],
    "MongoDB": [r"\bmongo(?:db)?\b"],
    "AWS": [r"\baws\b", r"\bamazon\s+web\s+services\b"],
    "Azure": [r"\bazure\b"],
    "GCP": [r"\bgcp\b", r"\bgoogle\s+cloud\b"],
    "Docker": [r"\bdocker\b"],
    "Kubernetes": [r"\bkubernetes\b", r"\bk8s\b"],
    "Git": [r"\bgit\b"],
    "Java": [r"\bjava\b"],
    "JavaScript": [r"\bjavascript\b", r"\bjs\b"],
    "TypeScript": [r"\btypescript\b"],
    "React": [r"\breact(?:\.js)?\b"],
    "Node.js": [r"\bnode(?:\.js)?\b"],
    "C++": [r"c\+\+"],
    "C#": [r"c#"],
    "Machine Learning": [r"\bmachine\s+learning\b", r"\bml\b"],
    "Deep Learning": [r"\bdeep\s+learning\b"],
    "NLP": [r"\bnlp\b", r"\bnatural\s+language\s+processing\b"],
    "TensorFlow": [r"\btensorflow\b"],
    "PyTorch": [r"\bpytorch\b"],
    "Pandas": [r"\bpandas\b"],
    "NumPy": [r"\bnumpy\b"],
    "Spark": [r"\bspark\b", r"\bapache\s+spark\b"],
    "Hadoop": [r"\bhadoop\b"],
    "Airflow": [r"\bairflow\b"],
    "dbt": [r"\bdbt\b"],
    "Snowflake": [r"\bsnowflake\b"],
    "Salesforce": [r"\bsalesforce\b"],
    "SAP": [r"\bsap\b"],
    "Statistics": [r"\bstatistic(?:s|al)\b"],
    "Data Visualization": [r"\bdata\s+visuali[sz]ation\b"],
    "ETL": [r"\betl\b"],
    "Kafka": [r"\bkafka\b"],
    "Redis": [r"\bredis\b"],
    "REST API": [r"\brest(?:ful)?\s+api\b"],
    "GraphQL": [r"\bgraphql\b"],
    "Linux": [r"\blinux\b"],
    "Agile": [r"\bagile\b"],
    # Cross-domain / non-tech skills for broader role coverage
    "Project Management": [r"\bproject\s+management\b"],
    "Communication": [r"\bcommunication\b"],
    "Leadership": [r"\bleadership\b"],
    "Customer Service": [r"\bcustomer\s+service\b", r"\bcustomer\s+support\b"],
    "Sales": [r"\bsales\b", r"\bbusiness\s+development\b"],
    "Marketing": [r"\bmarketing\b", r"\bdigital\s+marketing\b"],
    "CRM": [r"\bcrm\b"],
    "Financial Analysis": [r"\bfinancial\s+analysis\b", r"\bfinancial\s+modeling\b"],
    "Accounting": [r"\baccounting\b", r"\bbookkeeping\b"],
    "Operations": [r"\boperations\b"],
    "Supply Chain": [r"\bsupply\s+chain\b"],
    "Healthcare": [r"\bhealthcare\b", r"\bpatient\s+care\b"],
    "Nursing": [r"\bnursing\b", r"\bregistered\s+nurse\b"],
    "Compliance": [r"\bcompliance\b"],
}
_COMPILED_SKILLS: dict[str, re.Pattern[str]] = {
    skill: re.compile("|".join(patterns), re.IGNORECASE)
    for skill, patterns in SKILL_PATTERNS.items()
}


def extract_skills(text: str) -> set[str]:
    """Return the set of canonical skills mentioned in one posting."""
    if not text:
        return set()
    return {skill for skill, rx in _COMPILED_SKILLS.items() if rx.search(text)}


# ---------------------------------------------------------------------------
# Batching + merging
# ---------------------------------------------------------------------------
def _parse_iso(value: Any) -> datetime | None:
    if not value:
        return None
    try:
        text = str(value).replace("Z", "+00:00")
        dt = datetime.fromisoformat(text)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt
    except ValueError:
        return None


def _empty_accumulator() -> dict[str, Any]:
    return {
        "count": 0,
        "employers": Counter(),
        "dated_days_old": [],   # days between posting date and now
        "undated": 0,
        "salary_mids": [],
        "disclosed": 0,
        "predicted_salaries": 0,
        "skills": Counter(),
        "sources": Counter(),
    }


def _accumulate(postings: list[dict[str, Any]], now: datetime) -> dict[str, Any]:
    acc = _empty_accumulator()
    acc["sources"].update(p.get("company") or "Unknown employer" for p in postings)
    for posting in postings:
        acc["count"] += 1
        acc["employers"].update([posting.get("company") or "Unknown employer"])

        created = _parse_iso(posting.get("created"))
        if created:
            acc["dated_days_old"].append(max(0.0, (now - created).total_seconds() / 86400.0))
        else:
            acc["undated"] += 1

        salary = normalize_salary(posting)
        if salary["disclosed"]:
            acc["disclosed"] += 1
            acc["salary_mids"].append(salary["mid_usd"])
            if posting.get("salary_is_predicted"):
                acc["predicted_salaries"] += 1

        skill_text = f"{posting.get('title') or ''} {posting.get('description') or ''}"
        for skill in extract_skills(skill_text):
            acc["skills"][skill] += 1
    return acc


def _merge(accumulators: list[dict[str, Any]]) -> dict[str, Any]:
    merged = _empty_accumulator()
    for acc in accumulators:
        merged["count"] += acc["count"]
        merged["employers"].update(acc["employers"])
        merged["dated_days_old"].extend(acc["dated_days_old"])
        merged["undated"] += acc["undated"]
        merged["salary_mids"].extend(acc["salary_mids"])
        merged["disclosed"] += acc["disclosed"]
        merged["predicted_salaries"] += acc["predicted_salaries"]
        merged["skills"].update(acc["skills"])
        merged["sources"].update(acc["sources"])
    return merged


def analyze_postings(
    postings: list[dict[str, Any]],
    batch_size: int = 200,
    now: datetime | None = None,
    target_currency: str = REPORTING_CURRENCY,
) -> dict[str, Any]:
    """Analyse any number of postings and return a merged, JSON-safe dict."""
    now = now or datetime.now(timezone.utc)
    currency = normalize_currency(target_currency)
    unique = dedupe_postings(postings)
    batch_size = max(1, int(batch_size))
    batches = [unique[i : i + batch_size] for i in range(0, len(unique), batch_size)]

    accumulators = [_accumulate(batch, now) for batch in batches]
    merged = _merge(accumulators)

    total = merged["count"]
    dated = merged["dated_days_old"]
    mids = [from_usd(val, currency) for val in merged["salary_mids"]]

    top_employers = [
        {"name": name, "count": count}
        for name, count in merged["employers"].most_common(10)
    ]
    skills = [
        {"skill": skill, "count": count, "pct": round(100.0 * count / total, 1) if total else 0.0}
        for skill, count in merged["skills"].most_common(15)
    ]

    return {
        "total_postings": total,
        "batches": len(batches),
        "batch_size": batch_size,
        "unique_employers": len(merged["employers"]),
        "demand": {
            "top_employers": top_employers,
            "posted_within_7_days": sum(1 for d in dated if d <= 7),
            "posted_within_30_days": sum(1 for d in dated if d <= 30),
            "median_days_old": round(median(dated), 1) if dated else None,
            "undated_postings": merged["undated"],
        },
        "compensation": {
            "reporting_currency": currency,
            "period": "year",
            "disclosed_count": len(mids),
            "disclosed_pct": round(100.0 * merged["disclosed"] / total, 1) if total else 0.0,
            "predicted_count": merged["predicted_salaries"],
            "median": round(median(mids), 0) if mids else None,
            "p25": round(percentile(mids, 25), 0) if mids else None,
            "p75": round(percentile(mids, 75), 0) if mids else None,
            "sample_size": len(mids),
        },
        "skills": skills,
    }


def _format_posting_for_llm(posting: dict[str, Any]) -> str:
    title = (posting.get("title") or "").strip()
    company = (posting.get("company") or "Unknown").strip()
    location = (posting.get("location") or "").strip()
    s_min = posting.get("salary_min")
    s_max = posting.get("salary_max")
    sal = f"{s_min}-{s_max} {posting.get('currency', '')}".strip() if (s_min or s_max) else "undisclosed"
    desc = " ".join((posting.get("description") or "").split())[:180]
    return f"- {title} | {company} | {location} | pay: {sal} | {desc}"


def summarize_batches_with_llm(
    postings: list[dict[str, Any]],
    batch_size: int = 200,
) -> dict[str, Any]:
    """Pass deduplicated postings to the LLM in <=200-item batches and merge observations.

    Gracefully returns empty observations when no LLM key is configured or on LLM error.
    """
    unique = dedupe_postings(postings)
    if not unique:
        return {"llm_batches": 0, "themes": [], "extra_skills": [], "salary_notes": []}

    from app.llm import get_llm
    from app.schemas import BatchInsight

    llm = get_llm()
    if llm is None:
        return {"llm_batches": 0, "themes": [], "extra_skills": [], "salary_notes": []}

    batch_size = max(1, int(batch_size))
    batches = [unique[i : i + batch_size] for i in range(0, len(unique), batch_size)]

    themes: list[str] = []
    extra_skills: list[str] = []
    salary_notes: list[str] = []
    completed_batches = 0

    try:
        structured = llm.with_structured_output(BatchInsight)
    except Exception:
        return {"llm_batches": 0, "themes": [], "extra_skills": [], "salary_notes": []}

    for idx, batch in enumerate(batches, start=1):
        lines = "\n".join(_format_posting_for_llm(p) for p in batch)
        prompt = (
            f"Analyze batch {idx}/{len(batches)} ({len(batch)} job postings). "
            "Extract 2-4 concise market themes, any notable skills/tools beyond basic coding, "
            "and a short salary disclosure observation.\n\n"
            f"Postings:\n{lines}"
        )
        try:
            out = structured.invoke(prompt)
            if isinstance(out, BatchInsight):
                completed_batches += 1
                for item in out.key_themes:
                    clean = item.strip()
                    if clean and clean not in themes:
                        themes.append(clean)
                for sk in out.additional_skills:
                    clean = sk.strip()
                    if clean and clean not in extra_skills:
                        extra_skills.append(clean)
                if out.salary_notes and out.salary_notes.strip():
                    salary_notes.append(out.salary_notes.strip())
        except Exception:
            continue

    return {
        "llm_batches": completed_batches,
        "themes": themes[:8],
        "extra_skills": extra_skills[:12],
        "salary_notes": salary_notes[:4],
    }
