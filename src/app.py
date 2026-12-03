import streamlit as st
import json
from src.compliance_agent import CupertinoComplianceAgent

st.set_page_config(page_title="Cupertino Zoning Compliance Assistant", layout="wide")

st.title("Cupertino Permit Compliance Assistant")
st.subheader("Deterministic Zoning Rules + Local Deletion-Tuned Model")

# Initialize Agent
@st.cache_resource
def get_agent():
    return CupertinoComplianceAgent()

agent = get_agent()

col1, col2 = st.columns([1, 2])

with col1:
    st.header("1. Project Parameters")
    district = st.selectbox("Base Zoning District", ["R1"])

    overlays = st.multiselect(
        "Overlays",
        ["Hillside_Overlay"],
        default=["Hillside_Overlay"]
    )

    specific_plans = st.multiselect(
        "Specific Plans",
        ["Heart_of_the_City"],
        default=["Heart_of_the_City"]
    )

    st.subheader("Proposed Dimensions")
    height = st.number_input("Max Building Height (ft)", min_value=0.0, max_value=100.0, value=40.0, step=1.0)
    setback = st.number_input("Front Setback (ft)", min_value=0.0, max_value=100.0, value=25.0, step=1.0)
    coverage = st.number_input("Max Lot Coverage (%)", min_value=0.0, max_value=100.0, value=38.0, step=1.0)

    run_audit = st.button("Run Compliance Audit", type="primary")

with col2:
    st.header("2. Structured Audit Report")
    if run_audit:
        proposal = {
            "max_building_height_ft": height,
            "front_setback_ft": setback,
            "max_lot_coverage_percent": coverage
        }

        with st.spinner("Checking zoning rules, retrieving precedents, and running the local model..."):
            report = agent.run_compliance_audit(
                district_code=district,
                proposal=proposal,
                overlays=overlays,
                specific_plans=specific_plans
            )

        st.markdown(report)
    else:
        st.info("Click 'Run Compliance Audit' to generate the report.")
