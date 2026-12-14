"""Command-line entry point.

Examples
--------
Clear request (no interruption)::

    python -m app.main --request "Data Analyst, Bangalore" --thread clear-1 \
        --output-dir samples/data_analyst_bangalore

Ambiguous request (interrupts, then resumes in the same process)::

    python -m app.main --request "Engineer, Texas" --thread amb-1 \
        --output-dir samples/engineer_texas \
        --answers "Software Engineer;Austin"

``--answers`` is optional; without it the CLI prompts interactively. Because the
graph uses an in-memory ``MemorySaver``, the pause/resume happens inside this one
process on the same ``thread_id``.
"""

from __future__ import annotations

import argparse
import sys
from typing import Any

from langgraph.types import Command

from app.config import get_settings
from app.graph import graph


def _configure_stdout() -> None:
    """Make Windows consoles safe for non-ASCII output."""
    try:
        sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    except Exception:
        pass


def _collect_answers(questions: list[str], preset: list[str] | None) -> list[str]:
    answers: list[str] = []
    print("\nClarification needed:")
    for idx, question in enumerate(questions):
        print(f"  {idx + 1}. {question}")
        if preset is not None and idx < len(preset) and preset[idx]:
            answer = preset[idx]
            print(f"     > {answer}")
        else:
            try:
                answer = input("     > ").strip()
            except (EOFError, KeyboardInterrupt):
                answer = ""
        answers.append(answer)
    return answers


def run(
    request: str,
    thread_id: str,
    output_dir: str,
    preset_answers: list[str] | None = None,
) -> dict[str, Any]:
    """Run the agent to completion, handling any clarification interrupts."""
    config = {"configurable": {"thread_id": thread_id}}
    initial = {"user_request": request, "search_retries": 0, "output_dir": output_dir}

    result = graph.invoke(initial, config)

    guard = 0
    first_interrupt = True
    while "__interrupt__" in result:
        guard += 1
        if guard > 5:  # defensive: never loop forever on unexpected interrupts
            print("Too many clarification rounds; proceeding with available information.")
            break
        payload = result["__interrupt__"][0].value
        questions = payload.get("questions", []) if isinstance(payload, dict) else []
        answers = _collect_answers(questions, preset_answers if first_interrupt else None)
        first_interrupt = False
        result = graph.invoke(Command(resume=answers), config)

    print("\n" + (result.get("final_message") or "Run finished."))
    if result.get("error"):
        print(f"Note: {result['error']}")
    return result


def main(argv: list[str] | None = None) -> int:
    _configure_stdout()
    parser = argparse.ArgumentParser(description="Talent Market Scout Agent")
    parser.add_argument("--request", required=True, help='e.g. "Data Analyst, Bangalore"')
    parser.add_argument("--thread", default="default", help="Stable thread id for checkpointing")
    parser.add_argument("--output-dir", default="outputs", help="Where brief.json/brief.md are written")
    parser.add_argument(
        "--answers",
        default="",
        help="Semicolon-separated clarification answers for non-interactive runs",
    )
    args = parser.parse_args(argv)

    settings = get_settings()
    if not settings.llm_enabled:
        print("Note: LLM_API_KEY not set — running with deterministic analysis (tool calling disabled).")
    if not settings.adzuna_enabled:
        print("Error: ADZUNA_APP_ID / ADZUNA_APP_KEY are not set. Cannot fetch job data.")
        return 2

    preset = [a.strip() for a in args.answers.split(";")] if args.answers else None
    run(args.request, args.thread, args.output_dir, preset)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
