"""Market brief construction and persistence.

The brief is *always* a validated :class:`MarketBrief`. Statistics come from
``analysis.py``; the LLM may enrich the prose, but every number it cites is
checked against the set of real counts computed in Python. If the LLM is absent
or produces anything invalid, a high-quality deterministic brief is used.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from app.analysis import analyze_postings  # noqa: F401  (re-exported for callers)
from app.config import CURRENCY_SYMBOLS, REPORTING_CURRENCY, Settings, get_settings
from app.schemas import (
    BriefDraft,
    Confidence,
    HiringOutlook,
    Insight,
    MarketBrief,
    Outlook,
    Recommendation,
    RunNotes,
)


# ---------------------------------------------------------------------------
# Small formatting helpers
# ---------------------------------------------------------------------------
def _money(value: float | int | None, currency: str = REPORTING_CURRENCY) -> str:
    if value is None:
        return "n/a"
    symbol = CURRENCY_SYMBOLS.get((currency or REPORTING_CURRENCY).upper(), f"{currency} ")
    return f"{symbol}{value:,.0f}"


def _confidence(n: int) -> Confidence:
    if n >= 30:
        return Confidence.HIGH
    if n >= 10:
        return Confidence.MEDIUM
    return Confidence.LOW


def _salary_band(comp: dict[str, Any]) -> str:
    ccy = comp.get("reporting_currency") or REPORTING_CURRENCY
    p25, p75, median = comp.get("p25"), comp.get("p75"), comp.get("median")
    if median is None:
        return "Insufficient salary data to recommend a band"
    if p25 is not None and p75 is not None:
        return f"{_money(p25, ccy)} – {_money(p75, ccy)} per year ({ccy}; median {_money(median, ccy)})"
    return f"around {_money(median, ccy)} per year ({ccy})"


def _outlook(total: int, comp: dict[str, Any], unique_employers: int, settings: Settings) -> Outlook:
    if total == 0:
        return Outlook(
            verdict=HiringOutlook.HARD_TO_FILL,
            reason="No relevant postings were returned, suggesting a very thin or highly specialised market.",
        )
    if total < settings.min_postings:
        return Outlook(
            verdict=HiringOutlook.HARD_TO_FILL,
            reason=f"Only {total} relevant postings were found, indicating a hard-to-fill niche.",
        )
    if total >= 100 or unique_employers >= 20:
        return Outlook(
            verdict=HiringOutlook.COMPETITIVE,
            reason=f"High posting volume ({total} ads, {unique_employers} employers) signals strong competition for talent.",
        )
    return Outlook(
        verdict=HiringOutlook.FAVOURABLE,
        reason=f"A moderate volume of {total} postings suggests reasonable hiring conditions.",
    )


# ---------------------------------------------------------------------------
# Deterministic draft (the ground truth)
# ---------------------------------------------------------------------------
def deterministic_draft(state: dict[str, Any], analysis: dict[str, Any], settings: Settings) -> BriefDraft:
    title = state.get("job_title") or "the role"
    location = state.get("location") or "the target market"
    total = analysis.get("total_postings", 0)
    comp = analysis.get("compensation", {})
    demand = analysis.get("demand", {})
    skills = analysis.get("skills", [])

    insights: list[Insight] = []

    # 1) Volume
    insights.append(
        Insight(
            description=f"{total} unique postings were found for {title} in {location}.",
            confidence=_confidence(total),
            posting_count=total,
        )
    )

    # 2) Recency
    within_30 = demand.get("posted_within_30_days", 0)
    dated_total = total - demand.get("undated_postings", 0)
    if dated_total > 0:
        pct = round(100.0 * within_30 / dated_total, 1)
        insights.append(
            Insight(
                description=(
                    f"{within_30} of {dated_total} dated postings ({pct}%) were published in the last 30 days "
                    f"(median age {demand.get('median_days_old', 'n/a')} days)."
                ),
                confidence=_confidence(dated_total),
                posting_count=within_30,
            )
        )

    # 3) Employers
    top = demand.get("top_employers", [])
    if top:
        top3 = top[:3]
        names = ", ".join(f"{e['name']} ({e['count']})" for e in top3)
        insights.append(
            Insight(
                description=f"Top hiring employers: {names}.",
                confidence=_confidence(sum(e["count"] for e in top3)),
                posting_count=sum(e["count"] for e in top3),
            )
        )

    # 4) Compensation
    disclosed = comp.get("disclosed_count", 0)
    ccy = comp.get("reporting_currency") or REPORTING_CURRENCY
    if comp.get("median") is not None:
        insights.append(
            Insight(
                description=(
                    f"Median advertised pay is {_money(comp['median'], ccy)} per year ({ccy}) "
                    f"(middle 50%: {_money(comp.get('p25'), ccy)}–{_money(comp.get('p75'), ccy)}), "
                    f"based on {disclosed} postings that disclose salary "
                    f"({comp.get('disclosed_pct', 0)}% of all postings)."
                ),
                confidence=_confidence(disclosed),
                posting_count=disclosed,
            )
        )
    else:
        insights.append(
            Insight(
                description="Too few postings disclose salary to report a reliable compensation band.",
                confidence=Confidence.LOW,
                posting_count=0,
            )
        )

    # 5) Skills
    if skills:
        top5 = skills[:5]
        text = ", ".join(f"{s['skill']} ({s['count']})" for s in top5)
        insights.append(
            Insight(
                description=f"Most requested skills: {text}.",
                confidence=_confidence(top5[0]["count"]),
                posting_count=top5[0]["count"],
            )
        )

    summary = (
        f"Analysed {total} unique {title} postings in {location}. "
        f"Demand is driven by {demand.get('top_employers', [{}])[0].get('name', 'a range of employers') if demand.get('top_employers') else 'a range of employers'}"
        f" and the most requested skill is {skills[0]['skill'] if skills else 'not clearly stated'}. "
        f"{'Salary data is available for ' + str(disclosed) + ' postings.' if comp.get('median') is not None else 'Salary disclosure is too sparse for a reliable band.'}"
    )

    return BriefDraft(
        summary=summary,
        insights=insights,
        recommendation=Recommendation(
            suggested_title=title,
            salary_band=_salary_band(comp),
            top_skills=[s["skill"] for s in skills[:5]],
        ),
        hiring_outlook=_outlook(total, comp, analysis.get("unique_employers", 0), settings),
    )


# ---------------------------------------------------------------------------
# LLM enrichment (optional, guarded)
# ---------------------------------------------------------------------------
def _allowed_counts(analysis: dict[str, Any]) -> set[int]:
    counts: set[int] = {0, analysis.get("total_postings", 0)}
    comp = analysis.get("compensation", {})
    counts.update({comp.get("disclosed_count", 0), comp.get("sample_size", 0)})
    demand = analysis.get("demand", {})
    counts.update({demand.get("posted_within_7_days", 0), demand.get("posted_within_30_days", 0)})
    counts.update(e["count"] for e in demand.get("top_employers", []))
    counts.update(s["count"] for s in analysis.get("skills", []))
    counts.add(analysis.get("unique_employers", 0))
    return counts


def _llm_draft(state: dict[str, Any], analysis: dict[str, Any]) -> BriefDraft | None:
    from app.llm import get_llm  # local import keeps report.py importable without an LLM

    llm = get_llm()
    if llm is None:
        return None

    allowed = _allowed_counts(analysis)
    digest = {
        "role": state.get("job_title"),
        "location": state.get("location"),
        "total_postings": analysis.get("total_postings"),
        "demand": analysis.get("demand"),
        "compensation": analysis.get("compensation"),
        "skills": analysis.get("skills", [])[:10],
        "llm_batch_observations": analysis.get("llm_batch_analysis", {}),
        "allowed_posting_counts": sorted(allowed),
    }
    prompt = (
        "You are a labour-market analyst. Using ONLY the JSON digest below, write a concise "
        "market brief draft. Rules:\n"
        "- summary: 2-3 sentences.\n"
        "- Use the exact currency in compensation.reporting_currency when mentioning salary figures.\n"
        "- insights: 3-6 findings. Each 'posting_count' MUST be copied from "
        "'allowed_posting_counts' — never invent a number. Mark confidence using: "
        "High (>=30 postings), Medium (10-29 postings), Low (<10 postings).\n"
        "- recommendation: suggested job title, salary band, top skills.\n"
        "- hiring_outlook.verdict must be one of: Favourable, Competitive, Hard to fill. "
        "Give a one-line reason.\n"
        f"Digest:\n{json.dumps(digest, ensure_ascii=False, default=str)}"
    )
    try:
        structured = llm.with_structured_output(BriefDraft)
        draft = structured.invoke(prompt)
        return draft if isinstance(draft, BriefDraft) else None
    except Exception:
        return None


def _sanitise(draft: BriefDraft, base: BriefDraft, analysis: dict[str, Any]) -> BriefDraft:
    """Keep LLM prose only when its numbers are real; otherwise use the fallback."""
    allowed = _allowed_counts(analysis)
    total = analysis.get("total_postings", 0)

    insights_ok = bool(draft.insights) and all(
        0 <= i.posting_count <= total and i.posting_count in allowed for i in draft.insights
    )
    normalized_insights = (
        [
            Insight(
                description=i.description,
                confidence=_confidence(i.posting_count),
                posting_count=i.posting_count,
            )
            for i in draft.insights
        ]
        if insights_ok
        else base.insights
    )
    summary_ok = bool(draft.summary and len(draft.summary.strip()) >= 20)

    return BriefDraft(
        summary=draft.summary if summary_ok else base.summary,
        insights=normalized_insights,
        # Recommendation numbers must stay grounded, so always take the base.
        recommendation=base.recommendation,
        hiring_outlook=draft.hiring_outlook,
    )


# ---------------------------------------------------------------------------
# Run notes
# ---------------------------------------------------------------------------
def build_run_notes(state: dict[str, Any], analysis: dict[str, Any], settings: Settings) -> RunNotes:
    total = analysis.get("total_postings", 0)
    comp = analysis.get("compensation", {})
    demand = analysis.get("demand", {})
    retries = state.get("search_retries", 0)

    limitations: list[str] = []
    if total < settings.min_postings:
        limitations.append(
            f"Only {total} relevant postings were found after {retries} broadening attempt(s); "
            "findings are indicative rather than statistically robust."
        )
    if total and comp.get("disclosed_pct", 0) < 50:
        limitations.append(
            f"Only {comp.get('disclosed_pct', 0)}% of postings disclose compensation, so the salary band is partial."
        )
    if comp.get("predicted_count"):
        limitations.append(
            f"{comp['predicted_count']} salary figure(s) are Adzuna-predicted estimates rather than employer-disclosed pay."
        )
    if demand.get("undated_postings"):
        limitations.append(f"{demand['undated_postings']} postings had no usable publish date and were excluded from recency stats.")
    fallback_note = (state.get("search_params") or {}).get("location_fallback_note")
    if fallback_note:
        limitations.append(fallback_note)
    if state.get("error"):
        limitations.append(f"Data-source note: {state['error']}")

    ccy = comp.get("reporting_currency") or REPORTING_CURRENCY
    llm_batches = (analysis.get("llm_batch_analysis") or {}).get("llm_batches", 0)
    assumptions = [
        "Confidence thresholds: High (>=30 supporting postings), Medium (10-29), Low (<10).",
        "Adzuna numeric salary fields are treated as annual unless the description indicates a raw hourly/daily/monthly rate.",
        "Hourly rates are annualised as 40h/week × 52 weeks; daily at 260 days; monthly at 12 months.",
        f"Salaries are normalised to annual {ccy} using static approximate FX rates, not live market rates.",
        "Skills are detected by keyword/regex matching and merged across spelling variants (e.g. Postgres/PostgreSQL).",
        "Each posting contributes at most once per skill.",
    ]
    if llm_batches:
        assumptions.append(
            f"Raw postings were also analysed by the LLM in {llm_batches} batch(es) of <=200 for qualitative themes and additional skills."
        )

    return RunNotes(
        original_request=state.get("user_request", ""),
        clarification_questions=state.get("clarification_questions", []) or [],
        user_answers=state.get("user_answers", []) or [],
        total_postings_analyzed=total,
        search_retries=retries,
        assumptions=assumptions,
        limitations=limitations,
    )


# ---------------------------------------------------------------------------
# Public builder + persistence
# ---------------------------------------------------------------------------
def build_brief(state: dict[str, Any], analysis: dict[str, Any]) -> MarketBrief:
    settings = get_settings()
    base = deterministic_draft(state, analysis, settings)

    draft = _llm_draft(state, analysis)
    if draft is not None:
        draft = _sanitise(draft, base, analysis)
    else:
        draft = base

    return MarketBrief(
        summary=draft.summary,
        insights=draft.insights,
        recommendation=draft.recommendation,
        hiring_outlook=draft.hiring_outlook,
        run_notes=build_run_notes(state, analysis, settings),
    )


def render_markdown(brief: MarketBrief) -> str:
    notes = brief.run_notes
    lines: list[str] = []
    lines.append(f"# Talent Market Brief — {notes.original_request}")
    lines.append("")
    lines.append("## Summary")
    lines.append(brief.summary)
    lines.append("")
    lines.append("## Key Insights")
    for insight in brief.insights:
        lines.append(f"- **[{insight.confidence.value} · {insight.posting_count} postings]** {insight.description}")
    lines.append("")
    lines.append("## Recommendation")
    lines.append(f"- **Suggested title:** {brief.recommendation.suggested_title}")
    lines.append(f"- **Salary band:** {brief.recommendation.salary_band}")
    lines.append(f"- **Top skills:** {', '.join(brief.recommendation.top_skills) or 'n/a'}")
    lines.append("")
    lines.append("## Hiring Outlook")
    lines.append(f"**{brief.hiring_outlook.verdict.value}** — {brief.hiring_outlook.reason}")
    lines.append("")
    lines.append("## Run Notes")
    lines.append(f"- **Original request:** {notes.original_request}")
    lines.append(f"- **Clarification questions:** {'; '.join(notes.clarification_questions) or 'none'}")
    lines.append(f"- **User answers:** {'; '.join(notes.user_answers) or 'none'}")
    lines.append(f"- **Total postings analyzed:** {notes.total_postings_analyzed}")
    lines.append(f"- **Search retries:** {notes.search_retries}")
    lines.append("- **Assumptions:**")
    lines.extend(f"  - {a}" for a in notes.assumptions)
    lines.append("- **Limitations:**")
    lines.extend(f"  - {l}" for l in notes.limitations) if notes.limitations else lines.append("  - None recorded.")
    lines.append("")
    return "\n".join(lines)


def save_brief(brief: MarketBrief, output_dir: str | Path) -> tuple[Path, Path]:
    """Write ``brief.json`` and ``brief.md``; return both paths."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / "brief.json"
    md_path = out / "brief.md"
    json_path.write_text(brief.model_dump_json(indent=2), encoding="utf-8")
    md_path.write_text(render_markdown(brief), encoding="utf-8")
    return json_path, md_path
