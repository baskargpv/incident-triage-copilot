"""Paste a new ticket, get a suggested cause with the evidence behind it."""

from pathlib import Path

import streamlit as st

from itc.triage import load_index

ROOT = Path(__file__).resolve().parents[2]


@st.cache_resource(show_spinner="Indexing past incidents")
def index():
    return load_index(ROOT / "data" / "synthetic")


st.set_page_config(page_title="Triage", layout="wide")
st.title("Triage a new ticket")
st.caption(
    "Personal prototype on synthetic data. Suggestions are for a person to check. "
    "Do not paste real ticket text."
)
tickets = index()
if tickets.embedder.name == "tfidf":
    st.warning(
        "Running on the TF-IDF fallback because the MiniLM model is not available. "
        "It can treat unrelated text as an IT problem."
    )

with st.form("ticket"):
    title = st.text_input("Short description", placeholder="Screen stays black after I sign in")
    detail = st.text_area("Description (optional)")
    submitted = st.form_submit_button("Triage")

if submitted and not f"{title} {detail}".strip():
    st.error("Enter a short description first.")
elif submitted:
    result = tickets.triage(title, detail)
    if result.decision == "escalate":
        st.warning(f"**Escalate to a person.** {result.reason}")
    else:
        verdict = "Offer self-service" if result.decision == "deflect" else "Route to a team"
        st.success(f"**{verdict}.** {result.reason}")
        one, two, three = st.columns(3)
        one.markdown(f"**Likely root cause**\n\n{result.root_cause}")
        two.markdown(f"**Category**\n\n{result.category}")
        three.markdown(f"**Team**\n\n{result.group}")
        st.markdown(f"**Suggested article {result.kb_id}**")
        st.info(result.kb_snippet)
    st.caption(
        f"Agreement among similar tickets: {result.confidence:.0%}. "
        f"Closest match similarity: {result.similarity:.2f}. Neither is a probability of "
        "being correct."
    )
    heading = "Closest past incidents (weak matches)" if result.decision == "escalate" else (
        "Similar past incidents"
    )
    st.subheader(heading)
    st.dataframe(
        result.similar[
            ["incident_id", "similarity", "short_description", "resolution_notes", "kb_id"]
        ],
        hide_index=True,
    )
