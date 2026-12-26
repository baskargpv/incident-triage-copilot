"""How well does it work, and where does it fail?"""

import json
from pathlib import Path

import streamlit as st

from itc.evaluate_triage import results_table

DATA = Path(__file__).resolve().parents[2] / "data" / "synthetic"


def read(prefix: str) -> dict:
    paths = {b: DATA / f"{prefix}_metrics_{b}.json" for b in ("minilm", "tfidf")}
    return {b: json.loads(p.read_text()) for b, p in paths.items() if p.exists()}


st.set_page_config(page_title="Evaluation", layout="wide")
st.title("Evaluation")
st.caption("Synthetic data. These numbers say nothing about accuracy on real tickets.")

st.subheader("Triage on wordings it has never seen")
triage = read("triage")
st.table(results_table(triage))
first = next(iter(triage.values()))
rows = first["short_only"]["test_rows"]["mean"]
st.caption(
    f"Mean over {len(first['split_seeds'])} splits, lowest and highest split in brackets. "
    f"Whole wordings are held out, about {rows:,.0f} tickets per split."
)
st.markdown(
    """
**Read this first**
- **Title only is the strict test.** A keyword match on article titles is still right more often
  than triage, although triage is more reliable when it answers and escalates the rest.
- **Title plus description looks much better, but is optimistic.** Description sentences are
  shared between the training and held-out wordings of a cause.
"""
)

st.subheader("Clustering")
for backend, report in read("cluster").items():
    held = report["held_out_wordings_short_only"]["mean"]
    full = report["all_rows_short_and_description"]
    short = report["all_rows_short_only"]
    st.markdown(f"**{backend}**")
    st.table(
        {
            "Evaluation": [
                "All tickets, short + description",
                "All tickets, short only",
                "Held-out wordings, short only",
            ],
            "Adjusted Rand index": [f"{r['ari']:.2f}" for r in (full, short, held)],
            "Purity": [f"{r['purity']:.2f}" for r in (full, short, held)],
        }
    )
