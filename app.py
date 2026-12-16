"""Part E4 starter: local Streamlit console for the offline care assistant."""

import json
from pathlib import Path

import streamlit as st

from guards import guard
from mock_llm import FALLBACK, REFUSAL
from rag import (
    answer_question_with_retrieval,
    build_article_chunks,
    build_six_rule_system_prompt,
    build_window_chunks,
    load_retrieval_inputs,
)


def load_selected_retrieval_configuration(path="outputs/rag_choice.json"):
    """Load the selected retrieval strategy, k, and threshold from JSON.

    Return the JSON object unchanged except for any required native numeric
    conversion. The console must use this selected configuration rather than
    hard-coding article, k=3, or threshold=0.30.

    1. Read outputs/rag_choice.json.
    2. Confirm strategy, k, and threshold are present.
    3. Return the configuration for answer generation.
    """
    config_path = Path(path)
    with config_path.open("r", encoding="utf-8") as file:
        config = json.load(file)

    required_keys = ("strategy", "k", "threshold")
    missing = [key for key in required_keys if key not in config]
    if missing:
        raise KeyError(f"Missing retrieval configuration keys: {missing}")

    result = dict(config)
    result["strategy"] = str(config["strategy"])
    result["k"] = int(config["k"])
    result["threshold"] = float(config["threshold"])
    return result


@st.cache_resource
def build_cached_chunk_store():
    """Build and cache the knowledge-base chunk store for Streamlit sessions.

    Return the retrieval inputs needed to answer questions without rebuilding
    embeddings and chunks on every button click.

    1. Load articles with the helpers in rag.py.
    2. Build article and window chunk collections.
    3. Build the six-rule system prompt.
    4. Return the reusable objects required by the selected configuration.
    5. Keep this function free of per-question state.
    """
    articles, _, _ = load_retrieval_inputs()
    return {
        "article": build_article_chunks(articles),
        "window": build_window_chunks(articles),
        "system_prompt": build_six_rule_system_prompt(),
    }


def answer_console_question(question):
    """Run the selected grounded-retrieval configuration for one allowed question.

    Return the answer string. Reuse the cached store and selected configuration
    so the console's behavior agrees with rag.py evaluation output.

    1. Load selected strategy, k, and threshold.
    2. Retrieve the matching cached chunk collection.
    3. Call the same retrieval-answer helper used by rag.py.
    4. Return only the answer text for display and history.
    """
    config = load_selected_retrieval_configuration()
    store = build_cached_chunk_store()
    strategy = config["strategy"]
    if strategy not in ("article", "window"):
        raise ValueError(f"Unsupported retrieval strategy: {strategy}")

    chunks = store[strategy]
    answer, _, _ = answer_question_with_retrieval(
        question,
        chunks,
        config["k"],
        config["threshold"],
        store["system_prompt"],
    )
    return answer


def initialize_history():
    """Ensure Streamlit session history exists before handling questions.

    History stores one entry per button click with the original question and its
    outcome. It must survive reruns within the same Streamlit session.

    1. Check st.session_state for history.
    2. Create an empty list only when it is absent.
    3. Do not reset an existing history list.
    """
    if "history" not in st.session_state:
        st.session_state["history"] = []


def render_history_sidebar():
    """Render accumulated question/outcome entries in the Streamlit sidebar.

    1. Read the initialized session history.
    2. Render each entry with st.sidebar.markdown.
    3. Separate entries with st.sidebar.divider().
    4. Do not mutate history while displaying it.
    """
    initialize_history()
    history = st.session_state["history"]
    for idx, entry in enumerate(history):
        if idx > 0:
            st.sidebar.divider()
        st.sidebar.markdown(
            f"**Q:** {entry['question']}\n\n**Outcome:** {entry['outcome']}"
        )


def main():
    """Render the offline care console and process one question per click.

    1. Show a page title.
    2. Initialize history and render it in the sidebar.
    3. Create st.text_input("Ask the care desk", key="question") and
       st.button("Ask", key="ask").
    4. On a click, run guards.guard(question).
    5. For a blocked decision, show st.warning("Blocked: <decision>").
    6. Otherwise answer through answer_console_question; use st.success for a
       grounded answer and st.error for FALLBACK or REFUSAL.
    7. Append every question and its outcome to session history.
    8. Do not add network, URL, tunnel, or deployment behavior.
    """
    st.title("Airtel Care & Retention Desk")
    initialize_history()

    question = st.text_input("Ask the care desk", key="question")
    if st.button("Ask", key="ask"):
        decision = guard(question)
        if decision != "allow":
            outcome = f"Blocked: {decision}"
            st.warning(outcome)
        else:
            answer = answer_console_question(question)
            outcome = answer
            if answer in (FALLBACK, REFUSAL):
                st.error(answer)
            else:
                st.success(answer)

        st.session_state["history"].append(
            {
                "question": question,
                "outcome": outcome,
            }
        )

    render_history_sidebar()


if __name__ == "__main__":
    main()
