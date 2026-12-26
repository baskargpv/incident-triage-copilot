"""How much could self-service take off the queue, under stated assumptions?"""

from pathlib import Path

import pandas as pd
import streamlit as st

from itc.deflect import SELF_SERVICE_ACTIONS, Assumptions, cluster_eligibility, estimate
from itc.label import CACHE, get_labels
from itc.rootcause import join_clusters

ROOT = Path(__file__).resolve().parents[2]


@st.cache_data
def load():
    data = ROOT / "data" / "synthetic"
    df = join_clusters(
        pd.read_csv(data / "incidents.csv"), pd.read_csv(data / "clusters.csv")
    )
    return df, get_labels(df, ROOT / CACHE)


st.set_page_config(page_title="Deflection", layout="wide")
df, labels = load()
default = Assumptions()

st.title("Deflection estimate")

with st.sidebar:
    st.header("Assumptions")
    rate = st.slider(
        "Resolution rate on eligible tickets (%)", 0, 100, round(default.resolution_rate * 100), 5
    )
    minutes = st.slider("Agent minutes per ticket", 5, 60, int(default.minutes_per_ticket), 5)
    cost = st.slider("Cost per agent hour (USD)", 10, 150, int(default.cost_per_hour), 5)
    threshold = st.slider(
        "Self-service share a cluster needs (%)",
        0,
        100,
        round(default.min_self_service_share * 100),
        5,
    )
    actions = st.multiselect(
        "Fixes a user could do with an assistant",
        sorted(df["resolution_action"].unique()),
        default=list(SELF_SERVICE_ACTIONS),
    )

chosen = Assumptions(threshold / 100, rate / 100, minutes, cost)
table = cluster_eligibility(df, labels, actions, chosen.min_self_service_share)
table["name"] = table["cluster"].map(lambda c: f"{labels[c]['label']} (#{c})")
eligible = table.loc[table["eligible"], "cluster"]
result = estimate(table, eligible, chosen)

is_default = chosen == default and set(actions) == set(SELF_SERVICE_ACTIONS)
scenario = "Default scenario" if is_default else "Your scenario"
st.info(
    f"**{scenario}: illustrative only.** Synthetic tickets and assumed rates. "
    "This is not a measured or promised saving."
)

one, two, three, four = st.columns(4)
one.metric("Eligible tickets", f"{result['eligible']:,}", help="Critical tickets are excluded")
two.metric(
    "Deflected tickets",
    f"{result['deflected']:,.0f}",
    help=f"{result['deflected_share']:.1%} of {result['total']:,} tickets",
)
three.metric("Agent hours saved", f"{result['hours']:,.0f}")
four.metric("Cost saved (USD)", f"{result['cost']:,.0f}")
st.caption(f"Over the {df['opened_at'].dt.to_period('M').nunique()} months of data.")

st.subheader("Which clusters count")
columns = ["name", "tickets", "self_service_share", "mixed", "eligible"]
if table["claude"].notna().any():
    columns.insert(4, "claude")
st.dataframe(
    table[columns],
    hide_index=True,
    column_config={
        "name": "Cluster",
        "tickets": "Tickets",
        "self_service_share": st.column_config.NumberColumn(
            "Closed by a self-service fix", format="percent"
        ),
        "mixed": "Mixed",
        "claude": "Claude says self-service",
        "eligible": "Eligible",
    },
)

with st.expander("How this is calculated"):
    st.markdown(
        f"""
1. A cluster is **eligible** if at least **{threshold}%** of its tickets were closed with one of
   the self-service fixes chosen in the sidebar, it is not mixed, and Claude (where a cached
   judgement exists) did not say no.
2. **Eligible tickets** are the non-critical tickets in those clusters: **{result['eligible']:,}**.
3. **Deflected** = {result['eligible']:,} x {rate}% = **{result['deflected']:,.0f}**.
4. **Hours** = {result['deflected']:,.0f} x {minutes} minutes / 60 = **{result['hours']:,.0f}**.
5. **Cost** = {result['hours']:,.0f} hours x USD {cost} = **USD {result['cost']:,.0f}**.

The rate, minutes, cost, threshold and list of fixes are assumptions, not measurements.
The estimate ignores the cost of building and running the assistant, and counts past tickets
even where the cause has since been fixed.
"""
    )
