from typing import TypedDict
from langgraph.graph import StateGraph, START, END
import streamlit as st


class SwarmState(TypedDict):
    market_focus: str
    macro_note: str
    surveillance_note: str
    proposed_action: str
    approved: bool


def macro_node(state: SwarmState) -> SwarmState:
    focus = state["market_focus"]
    return {
        "macro_note": f"Macro scan for {focus}: tracking rates, liquidity, and session risk regime."
    }


def surveillance_node(state: SwarmState) -> SwarmState:
    focus = state["market_focus"]
    return {
        "surveillance_note": f"Surveillance active on {focus}: monitoring price levels, volume spikes, and volatility."
    }


def risk_strategist_node(state: SwarmState) -> SwarmState:
    focus = state["market_focus"]
    return {
        "proposed_action": f"Risk/Strategist review for {focus}: define invalidation & position cap before execution."
    }


graph_builder = StateGraph(SwarmState)
graph_builder.add_node("macro", macro_node)
graph_builder.add_node("surveillance", surveillance_node)
graph_builder.add_node("risk_strategist", risk_strategist_node)

graph_builder.add_edge(START, "macro")
graph_builder.add_edge("macro", "surveillance")
graph_builder.add_edge("surveillance", "risk_strategist")
graph_builder.add_edge("risk_strategist", END)

swarm_app = graph_builder.compile()

st.set_page_config(page_title="SuzzyAI", layout="wide")
st.title("SuzzyAI — Trinity Trading Surveillance & Macro Swarm")

market_focus = st.text_input("Market / Asset Focus", value="XAUUSD / NAS100")
approved = st.checkbox("Human-in-the-Loop Approval for Action", value=False)

if st.button("Run Trinity Swarm"):
    result = swarm_app.invoke({
        "market_focus": market_focus,
        "macro_note": "",
        "surveillance_note": "",
        "proposed_action": "",
        "approved": approved,
    })

    st.subheader("1. Macro Agent")
    st.write(result["macro_note"])

    st.subheader("2. Surveillance Agent")
    st.write(result["surveillance_note"])

    st.subheader("3. Risk & Strategist Agent")
    st.write(result["proposed_action"])
    st.write("Execution Approved:", "Yes" if result["approved"] else "No (Held for Review)")