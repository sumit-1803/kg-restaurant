"""Streamlit chat UI.  Run:  streamlit run app.py"""
import pandas as pd
import streamlit as st

import kg
import qa

st.set_page_config(page_title="Niedersachsen Restaurant KG – Q&A", page_icon="🍽️", layout="wide")
st.title("🍽️ Ask the Niedersachsen restaurant knowledge graph")
st.caption("Your question is turned into SPARQL by an LLM, run on the knowledge graph, and answered from the results only.")

g = kg.load_graph()

with st.sidebar:
    st.metric("Triples in graph", f"{len(g):,}")
    with st.expander("Schema the LLM sees"):
        st.code(kg.schema_summary(g), language="text")
    st.markdown("**Try:**")
    for ex in qa.load_examples()[:5]:
        st.markdown(f"- {ex['question']}")

if "history" not in st.session_state:
    st.session_state.history = []

for item in st.session_state.history:
    with st.chat_message("user"):
        st.write(item.question)
    with st.chat_message("assistant"):
        st.write(item.answer)
        with st.expander("SPARQL and raw results"):
            st.code(item.sparql or "(no valid query)", language="sparql")
            if item.rows:
                st.dataframe(pd.DataFrame(item.rows, columns=item.columns), width="stretch")
            if len(item.attempts) > 1:
                st.caption(f"Needed {len(item.attempts)} attempts (self-repair).")

question = st.chat_input("e.g. Which vegetarian restaurants are in Göttingen?")
if question:
    with st.spinner("Writing and running SPARQL…"):
        try:
            st.session_state.history.append(qa.ask(question, g))
        except Exception as e:
            st.error(f"LLM call failed: {e}. Check LLM_BASE_URL / LLM_API_KEY / LLM_MODEL in .env")
    st.rerun()
