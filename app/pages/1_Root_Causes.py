"""Which fixes would remove the most tickets?"""

from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

from itc.label import CACHE, get_labels
from itc.rootcause import (
    MIXED_BELOW,
    RECENT_DAYS,
    join_clusters,
    monthly_trend,
    sample_tickets,
    summarise,
    top_fixes,
)

ROOT = Path(__file__).resolve().parents[2]
BLUE = "#2a78d6"
RANKINGS = {"Resolution hours (tickets x average time)": "resolution_hours", "Tickets": "tickets"}


@st.cache_data
def load():
    data = ROOT / "data" / "synthetic"
    df = join_clusters(
        pd.read_csv(data / "incidents.csv"), pd.read_csv(data / "clusters.csv")
    )
    return df, get_labels(df, ROOT / CACHE)


st.set_page_config(page_title="Root causes", layout="wide")
df, labels = load()
summary = summarise(df)
summary["mixed"] |= summary["cluster"].map(lambda c: bool(labels[c].get("mixed")))
summary["name"] = summary["cluster"].map(lambda c: f"{labels[c]['label']} (#{c})")

st.title("Root causes")
st.caption(
    f"Synthetic data. {len(df):,} incidents, {df['opened_at'].min():%b %Y} to "
    f"{df['opened_at'].max():%b %Y}, grouped into {len(summary)} clusters with "
    f"{df['backend'].iloc[0]} embeddings. Clusters are approximate."
)

by = RANKINGS[st.radio("Rank by", list(RANKINGS), horizontal=True)]

st.subheader("Three fixes that would cover the most")
for column, row in zip(st.columns(3), top_fixes(summary, by).itertuples(), strict=True):
    label = labels[row.cluster]
    with column.container(border=True):
        st.markdown(f"**{row.name}**")
        st.metric("Tickets in the year", f"{row.tickets:,}", help=f"{row.share:.0%} of all")
        st.write(f"{row.resolution_hours:,.0f} resolution hours")
        st.write(f"{row.recent_tickets:,.0f} in the last {RECENT_DAYS} days")
        st.caption(label.get("suggested_fix") or f"Key words: {label['keywords']}")
st.caption(
    "These are the tickets in each cluster, an upper bound on what a fix could remove. "
    "Resolution hours are calendar time from open to resolve, including waiting. "
    "They are not agent effort."
)

skipped = summary[summary["mixed"]]
if not skipped.empty:
    st.warning(
        "Left out of the top three because they look like several problems in one: "
        + "; ".join(f"{r.name}, {r.tickets:,} tickets" for r in skipped.itertuples())
    )

st.subheader("All clusters")
ranked = summary.sort_values(by, ascending=False)
fig = px.bar(ranked, x=by, y="name", orientation="h", color_discrete_sequence=[BLUE])
fig.update_yaxes(autorange="reversed", title=None)
fig.update_xaxes(title="Resolution hours" if by == "resolution_hours" else "Tickets")
fig.update_layout(height=520, margin={"l": 0, "r": 0, "t": 10, "b": 0})
st.plotly_chart(fig)
st.dataframe(
    ranked[
        ["name", "tickets", "avg_minutes", "resolution_hours", "recent_tickets", "consistency",
         "mixed"]
    ],
    hide_index=True,
    column_config={
        "name": "Cluster",
        "tickets": "Tickets",
        "avg_minutes": st.column_config.NumberColumn("Avg minutes to resolve", format="%.0f"),
        "resolution_hours": st.column_config.NumberColumn("Resolution hours", format="%.0f"),
        "recent_tickets": f"Last {RECENT_DAYS} days",
        "consistency": st.column_config.NumberColumn("Fix consistency", format="percent"),
        "mixed": "Needs review",
    },
)
st.caption(
    "Fix consistency: share of tickets closed with one of the cluster's three most common "
    f"actions. Below {MIXED_BELOW:.0%} a cluster is marked for review."
)

st.subheader("One cluster in detail")
names = dict(zip(ranked["cluster"], ranked["name"], strict=True))
chosen = st.selectbox("Cluster", list(names), format_func=names.get)
label = labels[chosen]
if label.get("root_cause_summary"):
    st.write(label["root_cause_summary"])
    st.caption(f"Written by {label['source']} from sample tickets. Check it against them.")
else:
    st.caption(
        f"Offline label: the most common ticket title. Key words: {label['keywords']}."
    )

trend = monthly_trend(df)
line = px.line(
    trend[trend["cluster"] == chosen],
    x="month",
    y="tickets",
    markers=True,
    color_discrete_sequence=[BLUE],
)
line.update_yaxes(rangemode="tozero", title="Tickets per month")
line.update_xaxes(title=None)
line.update_layout(height=300, margin={"l": 0, "r": 0, "t": 10, "b": 0})
st.plotly_chart(line)

st.markdown("**Sample tickets** (the most typical first, then a spread across the cluster)")
st.dataframe(
    sample_tickets(df, chosen)[
        ["incident_id", "short_description", "description", "resolution_notes"]
    ],
    hide_index=True,
)
