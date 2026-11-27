"""Streamlit chat UI.  Run:  streamlit run app.py"""
import os

import pandas as pd
import streamlit as st

import kg
import qa
from qa import QAResult

LLM_KEYS = ("LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL")

# On Streamlit Cloud the settings live in st.secrets, locally in .env (loaded by llm.py).
try:
    for k in LLM_KEYS:
        if k in st.secrets:
            os.environ[k] = str(st.secrets[k]).strip()
except Exception:  # no secrets file locally
    pass

st.set_page_config(page_title="Niedersachsen Restaurant KG – Q&A", page_icon="🍽️", layout="wide")
st.title("🍽️ Ask the Niedersachsen restaurant knowledge graph")
st.caption("Your question is turned into SPARQL by an LLM, run on the knowledge graph, and answered from the results only.")

g = kg.load_graph()
key_ok = bool(os.environ.get("LLM_API_KEY")) and "your_key" not in os.environ.get("LLM_API_KEY", "")

with st.sidebar:
    st.metric("Triples in graph", f"{len(g):,}")
    if not key_ok:
        st.warning("No LLM API key found. Set LLM_API_KEY in .env (local) or in the app's Secrets (Streamlit Cloud).")
    with st.expander("Schema the LLM sees"):
        st.code(kg.schema_summary(g), language="text")
    st.markdown("**Try:**")
    for ex in qa.load_examples()[:5]:
        st.markdown(f"- {ex['question']}")

if "history" not in st.session_state:
    st.session_state.history = []


def show(item: QAResult) -> None:
    with st.chat_message("user"):
        st.write(item.question)
    with st.chat_message("assistant"):
        if item.error and not item.sparql:
            st.error(item.answer)
        else:
            st.write(item.answer)
        with st.expander("SPARQL and raw results"):
            st.code(item.sparql or "(no valid query)", language="sparql")
            if item.rows:
                st.dataframe(pd.DataFrame(item.rows, columns=item.columns), width="stretch")
            if len(item.attempts) > 1:
                st.caption(f"Needed {len(item.attempts)} attempts (self-repair).")


for item in st.session_state.history:
    show(item)

question = st.chat_input("e.g. Which vegetarian restaurants are in Göttingen?")
if question:
    with st.chat_message("user"):
        st.write(question)
    with st.spinner("Writing and running SPARQL…"):
        try:
            result = qa.ask(question, g)
        except Exception as e:
            # Keep the error in the history so it survives the rerun instead of vanishing.
            result = QAResult(question, error=str(e),
                              answer=f"LLM call failed: {type(e).__name__}: {e}\n\n"
                                     "Check LLM_BASE_URL / LLM_API_KEY / LLM_MODEL (.env locally, Secrets on Streamlit Cloud).")
    st.session_state.history.append(result)
    st.rerun()
