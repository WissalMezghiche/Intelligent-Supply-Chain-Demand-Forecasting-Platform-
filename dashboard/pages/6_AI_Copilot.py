"""Conversational view over the deterministic copilot."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import streamlit as st

from dashboard.common import get_context, page_header
from dashboard.theme import apply_theme
from src.assistant.copilot import answer_question

apply_theme()
settings, _data = get_context()
page_header(
    "Supply chain copilot",
    "Answers come from the local tables. The assistant cannot place orders or change stock. An API key only rephrases the same facts.",
)
examples = [
    "Which products are at the highest risk of stockout?",
    "What is the expected demand for Organic Whole Milk 1L over the next 28 days?",
    "Why is demand increasing?",
    "Which suppliers have the worst delivery performance?",
    "Which warehouses need replenishment?",
    "Explain the recommended order quantities.",
    "What happens if supplier lead time increases by five days?",
    "Which products have excess inventory?",
]
if "messages" not in st.session_state:
    st.session_state["messages"] = []
for message in st.session_state["messages"]:
    with st.chat_message(message["role"]):
        st.write(message["content"])
        if message.get("sources"):
            with st.expander("Sources and facts"):
                st.write("Sources: " + ", ".join(message["sources"]))
                st.write(f"Mode: {message.get('mode')}")
                st.json(message.get("facts") or [])

pending = None
if not st.session_state["messages"]:
    st.caption("Try one of these")
    columns = st.columns(2)
    for index, example in enumerate(examples):
        if columns[index % 2].button(example, key=f"prompt-{index}"):
            pending = example
question = st.chat_input("Ask about the loaded data") or pending
if question:
    st.session_state["messages"].append({"role": "user", "content": question})
    result = answer_question(question, settings)
    st.session_state["messages"].append(
        {
            "role": "assistant",
            "content": result["answer"],
            "sources": result["sources"],
            "facts": result["facts"],
            "mode": result["mode"],
        }
    )
    st.rerun()
