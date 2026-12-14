"""Pydantic contracts.

Two layers of structure:

1. ``ParsedRequest`` — what the LLM returns when reading the user's request.
2. The final market brief models (``MarketBrief`` and friends) — the ONLY way
   the report is produced. We never free-text a report and parse it afterwards.

Pydantic validation is the guard-rail: any LLM output that does not match these
models is rejected and replaced by the deterministic fallback builder.
"""

from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field


# ---------------------------------------------------------------------------
# Request parsing
# ---------------------------------------------------------------------------
class ParsedRequest(BaseModel):
    """Structured view of the user's raw request."""

    job_title: str = Field(description="Normalised job title, e.g. 'Data Analyst'.")
    location: str = Field(description="City/region/country, e.g. 'Bangalore' or 'Texas'.")
    seniority: str = Field(default="", description="Optional seniority level if stated, e.g. 'Senior'.")
    work_mode: str = Field(default="", description="Optional work mode if stated: remote, on-site, or hybrid.")
    preferred_currency: str = Field(default="", description="Optional currency code if stated, e.g. 'INR', 'USD'.")
    is_clear: bool = Field(
        description=(
            "True only when BOTH a specific job title and a usable location are present. "
            "Vague titles like 'Engineer' or missing locations must be False."
        )
    )
    clarifying_questions: list[str] = Field(
        default_factory=list,
        description="1-3 targeted questions, only when is_clear is False.",
    )


# ---------------------------------------------------------------------------
# Final market brief
# ---------------------------------------------------------------------------
class Confidence(str, Enum):
    HIGH = "High"
    MEDIUM = "Medium"
    LOW = "Low"


class HiringOutlook(str, Enum):
    FAVOURABLE = "Favourable"
    COMPETITIVE = "Competitive"
    HARD_TO_FILL = "Hard to fill"


class Insight(BaseModel):
    """One finding, always traceable to a posting count."""

    description: str = Field(description="A clear, specific market observation.")
    confidence: Confidence = Field(description="High / Medium / Low evidence strength.")
    posting_count: int = Field(ge=0, description="Exact number of postings supporting this insight.")


class Recommendation(BaseModel):
    suggested_title: str = Field(description="A job title the client should advertise.")
    salary_band: str = Field(description="Suggested annual salary band in the reporting currency.")
    top_skills: list[str] = Field(default_factory=list, description="Most in-demand skills to require.")


class Outlook(BaseModel):
    verdict: HiringOutlook
    reason: str = Field(description="One-line justification for the verdict.")


class RunNotes(BaseModel):
    original_request: str
    clarification_questions: list[str] = Field(default_factory=list)
    user_answers: list[str] = Field(default_factory=list)
    total_postings_analyzed: int = Field(ge=0)
    search_retries: int = Field(ge=0)
    assumptions: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)


class MarketBrief(BaseModel):
    """The single, validated output object saved as JSON and Markdown."""

    summary: str = Field(description="2-3 sentence executive summary.")
    insights: list[Insight] = Field(default_factory=list)
    recommendation: Recommendation
    hiring_outlook: Outlook
    run_notes: RunNotes


class BriefDraft(BaseModel):
    """Subset the LLM is allowed to author; RunNotes are assembled deterministically."""

    summary: str
    insights: list[Insight] = Field(default_factory=list)
    recommendation: Recommendation
    hiring_outlook: Outlook


class BatchInsight(BaseModel):
    """Structured LLM observations extracted from one <=200-posting batch."""

    key_themes: list[str] = Field(
        default_factory=list,
        description="2-4 recurring market patterns across titles, employers, or requirements.",
    )
    additional_skills: list[str] = Field(
        default_factory=list,
        description="Notable domain skills or tools mentioned in this batch.",
    )
    salary_notes: str = Field(
        default="",
        description="Brief observation on pay structure or disclosure in this batch.",
    )


# Convenience literals for type hints / docs.
ConfidenceLabel = Literal["High", "Medium", "Low"]
