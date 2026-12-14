# Talent Market Scout Agent

An agentic AI workflow that turns a one-line hiring request (e.g. *"Data Analyst, Bangalore"*) into a grounded, structured **Talent Market Brief** built from **live Adzuna job postings**.

Built with **LangGraph**, **LangChain**, **Pydantic** and an **OpenAI-compatible LLM API**. Python does the statistics; the LLM does the interpretation and tool calling.

---

## Problem statement

Recruiters and hiring managers need a fast, evidence-based read on a talent market: how many roles exist, who is hiring, what they pay, and which skills are in demand. Manually searching job boards is slow and inconsistent. This agent automates the loop end-to-end while staying honest about data gaps.

---

## Key features

- **Real jobs data** via the free Adzuna Jobs API, wrapped as a LangChain `@tool` and bound to the LLM for genuine tool calling.
- **Explicit LangGraph `StateGraph`** with a typed `TypedDict` state and two conditional edges.
- **Human-in-the-loop clarification** using `interrupt()` + `Command(resume=...)` and an in-memory `MemorySaver` checkpointer on a stable `thread_id`.
- **Bounded broadening**: if too few postings are found, the search widens automatically — at most **2 retries** — then proceeds and discloses the limitation.
- **Batched, three-dimensional analysis**: demand & volume, compensation, and skills. Postings are processed in batches of ≤ 200 and merged.
- **Structured output only**: the final brief is a validated Pydantic model, saved as both `brief.json` and `brief.md`.
- **Graceful degradation**: works without an LLM key (deterministic analysis), and never crashes on empty results, rate limits, timeouts, malformed responses, or missing salaries.

---

## Demo (sample runs included)

| Scenario | Request | Behaviour |
|---|---|---|
| Clear | `Data Analyst, Bangalore` | No interruption → search → analysis → brief |
| Ambiguous | `Engineer, Texas` | Pauses, asks 1 targeted question → resumes as *Software Engineer* → brief |

Outputs live in `samples/data_analyst_bangalore/` and `samples/engineer_texas/` (each with `brief.json`, `brief.md`; the ambiguous run also has `clarification.json` / `clarification.md`).

---

## Tech stack

`Python 3.11` · `LangGraph` · `LangChain` · `langchain-openai` · `Pydantic v2` · `FastAPI` · `Uvicorn` · `python-dotenv` · `requests` · `pytest`

---

## Architecture

```mermaid
flowchart TD
    START([START]) --> P[parse_request]
    P -->|Request clear?| C{is_clear?}
    C -->|yes| S[search_jobs]
    C -->|no| Q[request_clarification\ninterrupt + resume]
    Q --> S
    S --> E[evaluate_postings\ndedupe + count]
    E -->|Enough postings?| D{enough?}
    D -->|no, retries < 2| S
    D -->|yes / retries exhausted| A[analyze_market\nbatch + merge]
    A --> R[generate_report\nPydantic + save]
    R --> END([END])
```

ASCII equivalent:

```
START → parse_request ──(clear?)──┬─yes→ search_jobs ─→ evaluate_postings ─(enough?)─┬─yes→ analyze_market → generate_report → END
                                 └─no→ clarify(interrupt) ─┘                        └─no (≤2)→ search_jobs
```

### State (`app/state.py`)

`user_request`, `job_title`, `location`, `is_clear`, `clarification_questions`, `user_answers`, `search_params`, `raw_postings`, `deduped_postings`, `search_retries`, `enough_postings`, `analysis`, `brief`, `run_notes`, `error`, `final_message`, `output_dir`.

### The two conditional edges

1. **Request clear?** — `route_after_parse` sends a specific request straight to search; an ambiguous one to `request_clarification`, which pauses.
2. **Enough postings?** — `route_after_evaluate` sends results to analysis when there are at least `MIN_POSTINGS`, otherwise back to search with a broadened query; after `MAX_SEARCH_RETRIES` it continues anyway and records the limitation.

### Why LangGraph instead of a chain?

A chain is linear. This task needs **branching** (clarify or not), **cycles with a hard retry cap** (broaden → retry), **paused state** (human answers), and **resumability** on the same thread. LangGraph models all of that explicitly, and the graph is easy to reason about and demo.

---

## Project structure

```
.
├── app/
│   ├── __init__.py
│   ├── config.py        # env + Adzuna country/currency + FX assumptions
│   ├── state.py         # TypedDict AgentState
│   ├── schemas.py       # Pydantic models (ParsedRequest, MarketBrief, ...)
│   ├── llm.py           # OpenAI-compatible LLM factory (returns None w/o key)
│   ├── tools.py         # Adzuna search + LangChain @tool
│   ├── analysis.py      # dedupe, salary normalisation, skills, batching
│   ├── nodes.py         # graph nodes + conditional routers
│   ├── graph.py         # StateGraph + MemorySaver
│   ├── report.py        # Pydantic brief build + JSON/Markdown save
│   ├── main.py          # CLI (interactive + scripted answers)
│   ├── web.py           # FastAPI Web UI server + browser launcher
│   ├── ui.py            # Optional legacy Streamlit UI
│   └── static/
│       └── index.html   # Single-page Web UI dashboard
├── tests/
│   ├── conftest.py      # Ensures repo root is on sys.path for pytest
│   ├── test_core.py     # 22 mocked core tests
│   └── test_web_and_polish.py  # Web API + edge-case tests
├── samples/
│   ├── data_analyst_bangalore/
│   └── engineer_texas/
├── requirements.txt
├── requirements-ui.txt
├── run_ui.bat           # Windows one-click Web UI launcher
├── WRITEUP.md           # 1-page architecture & design write-up
├── .env.example
├── .gitignore
└── README.md
```

---

## Setup

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS/Linux
source .venv/bin/activate

pip install -r requirements.txt
```

### Environment variables

Copy `.env.example` to `.env` and fill it in:

| Variable | Purpose |
|---|---|
| `ADZUNA_APP_ID` | Free Adzuna app id — https://developer.adzuna.com/ |
| `ADZUNA_APP_KEY` | Free Adzuna app key |
| `LLM_API_KEY` | API key for any OpenAI-compatible endpoint |
| `LLM_BASE_URL` | e.g. `https://openrouter.ai/api/v1` |
| `LLM_MODEL` | a tool-capable free TEXT model, e.g. `meta/muse-ember-1.1:free` |
| `MIN_POSTINGS` | Default `10` — "enough" threshold |
| `BATCH_SIZE` | Default `200` |
| `MAX_SEARCH_RETRIES` | Default `2` |

The LLM layer is provider-agnostic: OpenCode, OpenRouter, OpenAI, or Gemini's OpenAI bridge all work by changing those three `LLM_*` values. **No code changes required.**

> **Free-model tip:** OpenRouter's free models share an upstream pool and are sometimes rate-limited (HTTP 429). If a run seems to ignore the LLM, swap `LLM_MODEL` to another tool-capable free text model (e.g. `recursive/flint-v1.1:free`, `nvidia/nemotron-3-ultra-550b-a55b:free`, `openrouter/free`) and re-run. The agent always falls back to deterministic analysis rather than crashing.

> Without `LLM_API_KEY` the agent still runs end-to-end using real Adzuna data and deterministic analysis. The LLM adds request parsing/tool-calling and narrative interpretation when a key is present.

Quick LLM connectivity check (after adding your key):

```bash
python -c "from app.llm import get_llm; m=get_llm(); print(m.invoke('Reply OK').content if m else 'No LLM key set')"
```

---

## Run

### Web UI (Recommended — FastAPI + Single-Page Dashboard)

```bash
pip install -r requirements-ui.txt
python -m app.web
```

Or on Windows, double-click **`run_ui.bat`**. This starts the local server at `http://127.0.0.1:8000`, opens it in your browser, visualises the LangGraph routing path, pauses cleanly on `interrupt()` for clarification answers, displays interactive skill/employer charts, and lets you download `brief.json` / `brief.md`.

### Clear request (CLI)

```bash
python -m app.main --request "Data Analyst, Bangalore" --thread clear-1 \
  --output-dir samples/data_analyst_bangalore
```

### Ambiguous request (interactive)

```bash
python -m app.main --request "Engineer, Texas" --thread amb-1 \
  --output-dir samples/engineer_texas
```

The CLI prints the clarification question(s); type answers; it resumes on the same `thread_id` and writes the brief.

### Ambiguous request (non-interactive / repeatable)

```bash
python -m app.main --request "Engineer, Texas" --thread amb-1 \
  --output-dir samples/engineer_texas --answers "Software Engineer"
```

`MemorySaver` is in-memory by design, so the pause/resume happens inside a single process. The CLI handles this loop automatically.

### Outputs

Each run writes to `--output-dir`:

- `brief.json` — the validated `MarketBrief`
- `brief.md` — a human-readable version

---

## Tests

```bash
pytest -q
```

The suite is fully mocked (no live API, no LLM key needed) and covers: parsing (including optional seniority/work-mode/currency), routing, deduplication, salary normalisation (hourly/annual/missing/predicted), skill-variant merging, >200-posting batching, the retry cap, Adzuna success/rate-limit/missing-credential handling, Pydantic validation, confidence threshold enforcement, JSON + Markdown generation, and the FastAPI Web UI endpoints.

---

## How the analysis works

**1. Demand & volume** — unique postings, recency (7/30-day counts, median age), top employers.

**2. Compensation** — `%` disclosing pay, median, middle 50% (p25–p75). Every value is normalised to **annual USD**:
- explicit hourly/daily/monthly rates are annualised (40h × 52w, 260d, 12m);
- raw-looking small rates are annualised, large values are trusted as already annualised (Adzuna annualises its fields);
- currencies are converted with a documented static FX table.

**3. Skills** — keyword/regex detection with a synonym map (`Postgres`/`PostgreSQL`, `JS`/`JavaScript`, …), counted **once per posting**, merged across batches.

Postings are processed in batches of ≤ 200 and merged, so memory stays flat and no raw postings are ever sent to the LLM — only a compact aggregate digest.

---

## Edge cases handled

> 200 postings (batched) · 0/very few postings (proceed + disclose) · duplicates (dedupe by id, then hash fallback) · vague titles / missing locations (clarify) · incomplete answers (fallback refinement) · missing salaries (excluded, % disclosed reported) · mixed hourly/annual (annualised) · mixed currencies (FX to USD) · API rate limits (429), timeouts, connection errors, malformed JSON (captured as `error`, run continues) · invalid LLM output (validated, falls back to deterministic).

---

## Design decisions (interview notes)

- **LangGraph over a chain**: branching, a capped retry loop, and pause/resume are first-class.
- **`interrupt()` + `Command(resume=...)` + `MemorySaver`**: the graph genuinely stops mid-run and continues on the same `thread_id`; no re-fetch, no lost answers.
- **Tool calling**: the Adzuna call is a bound `@tool`; the LLM decides the arguments. A direct-call fallback keeps the run alive if the model can't call tools.
- **Python for maths, LLM for language**: counts/percentiles are computed deterministically, and every number the LLM cites is checked against the real count set — the report can't invent statistics.
- **Structured output**: `with_structured_output(PydanticModel)` plus a final `MarketBrief` validation; free-text parsing is never used.
- **Confidence thresholds (`app/report.py`)**: `High` (>= 30 supporting postings), `Medium` (10–29 postings), and `Low` (< 10 postings), enforced deterministically even when the LLM writes the narrative.
- **Graceful degradation**: missing key/API/LLM errors reduce capability, never crash the run.

---

## Known limitations

- Free Adzuna tier has call quotas; heavy use may hit rate limits.
- Adzuna salary coverage is partial in some markets; the band is only as good as disclosed data.
- FX rates are static approximations, not live.
- Skill detection is keyword/regex based (fast and transparent, but not semantic).
- `MemorySaver` is in-process; cross-process resume would need a persistent checkpointer (e.g. SQLite).
- "Enough postings" and hiring-outlook heuristics are simple thresholds, not a trained model.

---

## Future improvements

Persistent checkpointer · live FX feed · semantic skill extraction / embeddings · LLM-authored per-batch summaries · caching · a scheduled market-drift monitor · multi-country comparison · authentication for the UI.

---

## Security

`.gitignore` excludes `.env`, `*.pdf`, virtualenvs, caches and generated outputs. **No credentials are committed.** Never share your `.env` or the assessment PDF.

---

## Optional Legacy UI (Streamlit)

```bash
pip install -r requirements-ui.txt
streamlit run app/ui.py
```

The recommended UI is `python -m app.web` (FastAPI), while `app/ui.py` remains available as a minimal Streamlit fallback.
