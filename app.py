import json

import streamlit as st

from guards import guard
from rag import answer, article_chunks, window_chunks, FALLBACK, REFUSAL


@st.cache_resource
def load_store():
    with open("outputs/rag_choice.json") as f:
        choice = json.load(f)
    chunks = article_chunks if choice["strategy"] == "article" else window_chunks
    return choice, chunks


choice, chunks = load_store()

if "history" not in st.session_state:
    st.session_state.history = []

st.title("Airtel Care Desk")
question = st.text_input("Ask the care desk", key="question")

if st.button("Ask", key="ask"):
    decision = guard(question)
    if decision != "allow":
        outcome = "Blocked: " + decision
        st.warning(outcome)
    else:
        outcome = answer(question, chunks, choice["k"], choice["threshold"])
        if outcome in (FALLBACK, REFUSAL):
            st.error(outcome)
        else:
            st.success(outcome)
    st.session_state.history.append((question, outcome))

for asked, result in st.session_state.history:
    st.sidebar.markdown(f"**Q:** {asked}\n\n**A:** {result}")
    st.sidebar.divider()