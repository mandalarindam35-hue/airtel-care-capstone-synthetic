import json
from pathlib import Path

import streamlit as st

from guards import guard
from mock_llm import FALLBACK, REFUSAL
from rag import answer_question, build_store

RAG_CHOICE_PATH = Path("outputs/rag_choice.json")


@st.cache_resource
def load_rag_resources():
    with open(RAG_CHOICE_PATH, encoding="utf-8") as f:
        cfg = json.load(f)
    chunks, embeddings = build_store(cfg["strategy"])
    return cfg, chunks, embeddings


def main():
    st.title("Airtel Care Desk Console")

    if "history" not in st.session_state:
        st.session_state.history = []

    cfg, chunks, embeddings = load_rag_resources()

    question = st.text_input("Ask the care desk", key="question")
    if st.button("Ask", key="ask"):
        decision = guard(question)
        if decision != "allow":
            outcome = f"Blocked: {decision}"
            st.warning(outcome)
        else:
            ans = answer_question(
                question,
                chunks,
                embeddings,
                k=cfg["k"],
                threshold=cfg["threshold"],
            )
            outcome = ans
            if ans in (FALLBACK, REFUSAL):
                st.error(ans)
            else:
                st.success(ans)

        st.session_state.history.append({
            "question": question,
            "outcome": outcome,
        })

    st.sidebar.markdown("### Session History")
    for item in st.session_state.history:
        st.sidebar.markdown(f"**Q:** {item['question']}\n\n**A:** {item['outcome']}")
        st.sidebar.divider()


if __name__ == "__main__":
    main()
