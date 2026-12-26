"""Streamlit entry point. Run: streamlit run app/Home.py"""

import streamlit as st

st.set_page_config(page_title="Incident triage copilot", layout="wide")
st.title("Incident triage and root-cause copilot")
st.info("Personal portfolio prototype on synthetic data. Not a production system.")
st.markdown(
    "Support teams drown in repeat incidents. This prototype groups a year of synthetic tickets "
    "to find the repeat problems worth fixing once."
)
st.page_link("pages/1_Root_Causes.py", label="Open the root-cause view")
st.page_link("pages/2_Deflection.py", label="Open the deflection estimate")
st.page_link("pages/3_Triage.py", label="Triage a new ticket")
st.page_link("pages/4_Evaluation.py", label="See how well it works")
