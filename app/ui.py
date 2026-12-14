"""Optional Streamlit UI.

Run with:  streamlit run app/ui.py

The graph and thread id live in ``st.session_state`` so a clarification pause
survives Streamlit's reruns and resumes on the same ``thread_id``.
"""

from __future__ import annotations

import sys
import uuid
from pathlib import Path

# Ensure project root is importable when launched via `streamlit run app/ui.py`.
_ROOT = Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

import streamlit as st
from langgraph.types import Command

from app.graph import build_graph
from app.report import render_markdown
from app.schemas import MarketBrief

st.set_page_config(page_title="Talent Market Scout Agent", page_icon="🔎", layout="wide")
st.title("🔎 Talent Market Scout Agent")
st.caption("Live market briefs from Adzuna postings, orchestrated with LangGraph.")

if "graph" not in st.session_state:
    st.session_state.graph = build_graph()
    st.session_state.thread_id = f"ui-{uuid.uuid4().hex[:8]}"
    st.session_state.result = None
    st.session_state.interrupt = None


def _config() -> dict:
    return {"configurable": {"thread_id": st.session_state.thread_id}}


request = st.text_input("Hiring request", value="Data Analyst, Bangalore")
output_dir = st.text_input("Output folder", value="outputs/ui")

if st.button("Run analysis", type="primary"):
    st.session_state.thread_id = f"ui-{uuid.uuid4().hex[:8]}"
    with st.spinner("Fetching live postings and analysing..."):
        st.session_state.result = st.session_state.graph.invoke(
            {"user_request": request, "search_retries": 0, "output_dir": output_dir},
            _config(),
        )
        st.session_state.interrupt = st.session_state.result.get("__interrupt__")

# --- Clarification (interrupt) --------------------------------------------
interrupt = st.session_state.get("interrupt")
if interrupt:
    payload = interrupt[0].value
    questions = payload.get("questions", []) if isinstance(payload, dict) else []
    st.warning("I need a little more detail before searching accurately.")
    with st.form("clarify_form"):
        answers = [st.text_input(q, key=f"q{i}") for i, q in enumerate(questions)]
        submitted = st.form_submit_button("Submit answers")
    if submitted:
        with st.spinner("Resuming and analysing..."):
            st.session_state.result = st.session_state.graph.invoke(
                Command(resume=answers), _config()
            )
            st.session_state.interrupt = st.session_state.result.get("__interrupt__")
        st.rerun()

# --- Result ----------------------------------------------------------------
result = st.session_state.get("result")
if result and not st.session_state.get("interrupt"):
    if result.get("error"):
        st.info(f"Note: {result['error']}")
    brief_dict = result.get("brief")
    if brief_dict:
        brief = MarketBrief.model_validate(brief_dict)
        markdown = render_markdown(brief)
        st.markdown(markdown)
        col1, col2 = st.columns(2)
        col1.download_button(
            "Download brief.json",
            brief.model_dump_json(indent=2),
            file_name="brief.json",
            mime="application/json",
        )
        col2.download_button(
            "Download brief.md",
            markdown,
            file_name="brief.md",
            mime="text/markdown",
        )
