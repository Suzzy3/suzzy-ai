from typing import TypedDict
from langgraph.graph import StateGraph, START, END
import streamlit as st


class SwarmState(TypedDict):
    market_focus: str
    macro_note: str
    proposed_action: str
    approved: bool


def macro_surveillance_node(state: SwarmState) -> SwarmState:
    focus = state["market_focus"]
    return {
        "macro_note": f"Surveillance scan active for {focus}: monitoring liquidity, rates, and volatility regimes.",
        "proposed_action": f"Flag {focus} for deeper risk review before any position change.",
    }


graph_builder = StateGraph(SwarmState)
graph_builder.add_node("surveillance", macro_surveillance_node)
graph_builder.add_edge(START, "surveillance")
graph_builder.add_edge("surveillance", END)
swarm_app = graph_builder.compile()

st.set_page_config(page_title="SuzzyAI", layout="wide")
st.title("SuzzyAI — Trading Surveillance & Macro Advisor")

focus = st.text_input("Market or macro focus", value="USD / Global Rates & Equities")

if st.button("Run Swarm Scan"):
    result = swarm_app.invoke(
        {
            "market_focus": focus,
            "macro_note": "",
            "proposed_action": "",
            "approved": False,
        }
    )
    st.session_state["swarm_result"] = result

if "swarm_result" in st.session_state:
    res = st.session_state["swarm_result"]
    st.subheader("Swarm Output")
    st.write(res["macro_note"])
    st.info(f"Proposed Action: {res['proposed_action']}")

    st.subheader("Human-in-the-Loop Gate")
    col1, col2 = st.columns(2)
    with col1:
        if st.button("Approve Action"):
            st.success("Action approved by human operator.")
    with col2:
        if st.button("Reject Action"):
            st.warning("Action rejected by human operator.")