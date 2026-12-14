# Talent Market Scout Agent — Design Write-Up

## 1. Architecture

The agent is built as an explicit **LangGraph `StateGraph`** (`app/graph.py`) backed by a typed `AgentState` (`TypedDict`, `app/state.py`), an in-memory `MemorySaver` checkpointer for per-thread pause/resume, and an `InMemoryStore` for cross-run user preferences (preferred reporting currency).

```
START → parse_request ─(is_clear?)─┬─yes→ search_jobs → evaluate_postings ─(enough?)─┬─yes→ analyze_market → generate_report → END
                                   └─no→ request_clarification (interrupt) ─┘         └─no (retries < 2)→ search_jobs
```

**Why this structure?**
- **State over message soup:** Keeping `job_title`, `location`, optional facets (`seniority`, `work_mode`, `preferred_currency`), `search_plan`, `deduped_postings`, `search_retries`, `analysis`, and `brief` as typed fields makes every node pure, testable, and inspectable in the Web UI.
- **Tool calling + bounded cycle:** `search_jobs` binds the Adzuna API as a LangChain `@tool` (`search_adzuna_jobs`) to the LLM, with a deterministic direct-call fallback if a model fails to emit tool calls. `evaluate_postings` deduplicates results (by Adzuna ID, then SHA-1 hash) and enforces a hard retry cap (`MAX_SEARCH_RETRIES = 2`), broadening location (`city → country`) and dropping seniority modifiers before proceeding with whatever data exists.
- **Python for maths, LLM for language (both batched <= 200):** `analysis.py` computes demand, annualised compensation percentiles (median, p25–p75 in one reporting currency), and deduplicated skill counts deterministically in batches of `<= 200` postings, AND passes each `<= 200`-posting batch through a structured LLM pass (`summarize_batches_with_llm` -> `BatchInsight`) to extract qualitative themes and extra domain skills before merging. `report.py` passes the combined digest to `with_structured_output(BriefDraft)` and validates every `posting_count` against `_allowed_counts` while enforcing confidence thresholds (`High >= 30`, `Medium 10–29`, `Low < 10`).

## 2. Human-in-the-Loop

When `parse_request` detects an ambiguous role (e.g., `"Engineer"`) or missing location, `route_after_parse` routes to `request_clarification`. That node calls LangGraph's `interrupt({"questions": questions})`, suspending execution and persisting the checkpoint on the active `thread_id`. When the user submits answers in the CLI or Web UI, the host invokes `graph.invoke(Command(resume=answers), config)` on the same `thread_id`. The node resumes from the exact checkpoint, refines `job_title` and `location`, records `user_answers` in `RunNotes`, and enters `search_jobs` without restarting the graph.

## 3. Failure Modes (Honest Assessment)

1. **Keyword skill dictionary limits:** `SKILL_PATTERNS` covers 58 tech and cross-industry skills. Highly specialised domain terms outside that list are not matched unless paired with LLM extraction.
2. **Adzuna `salary_is_predicted` noise:** Adzuna often populates `salary_min`/`salary_max` with estimated figures (`salary_is_predicted: 1`). We now count and disclose predicted salaries in `RunNotes.limitations`, but they still enter the median/IQR calculation when true employer pay is sparse.
3. **Static FX & annualisation heuristics:** Currency conversion uses static rates in `config.py`, and period detection relies on description regexes paired with rate-ceiling checks. Unusual pay formats (e.g., commission-heavy OTE) can still skew bands.
4. **In-memory checkpointer & single-turn clarification:** `MemorySaver` does not survive server restarts, and `request_clarification` proceeds after one clarification round even if the user supplies a vague answer, trading perfection for guaranteed completion.

## 4. What's Next

- **Parallel LLM batch extraction via LangGraph `Send`:** Run per-batch LLM extraction (`<= 200` postings) for non-tech skills, seniority, and benefits, then merge deterministically.
- **Persistent checkpointer & Store backend:** Swap `MemorySaver` and `InMemoryStore` for `SqliteSaver`/`PostgresSaver` so threads and currency preferences survive server restarts.
- **Live FX rates & separate actual vs. predicted pay bands:** Query daily FX rates and compute compensation bands separately for employer-disclosed vs. Adzuna-predicted postings.

