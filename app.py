import os
import json
import urllib.request
import urllib.error
from datetime import datetime
from typing import TypedDict, Optional

import streamlit as st
from langgraph.graph import StateGraph, END


# ==========================================
# 1. Typed LangGraph Swarm State
# ==========================================
class SwarmState(TypedDict):
    asset: str
    timeframe: str
    session: str
    account_balance: float
    risk_pct: float
    stop_pips_or_pts: float
    human_approved: bool
    use_llm: bool
    macro_report: dict
    surveillance_report: dict
    risk_report: dict
    execution_status: str
    final_brief: str
    engine_mode: str


# ==========================================
# 2. Optional LLM Helper (Safe Fallback)
# ==========================================
def get_api_key() -> Optional[str]:
    try:
        if "OPENAI_API_KEY" in st.secrets and st.secrets["OPENAI_API_KEY"]:
            return str(st.secrets["OPENAI_API_KEY"]).strip()
    except Exception:
        pass
    env_key = os.getenv("OPENAI_API_KEY", "").strip()
    return env_key if env_key else None


def call_llm_agent(system_prompt: str, user_prompt: str, api_key: str, model: str = "gpt-4o-mini") -> Optional[dict]:
    url = "https://api.openai.com/v1/chat/completions"
    payload = {
        "model": model,
        "temperature": 0.2,
        "response_format": {"type": "json_object"},
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
    }
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=20) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            content = data["choices"][0]["message"]["content"]
            return json.loads(content)
    except (urllib.error.URLError, KeyError, ValueError, json.JSONDecodeError):
        return None


def classify_asset_class(asset: str) -> str:
    upper = asset.upper()
    if any(k in upper for k in ["XAU", "GOLD", "XAG", "SILVER", "OIL", "WTI", "BRENT"]):
        return "Commodities / Metals"
    if any(k in upper for k in ["NAS", "US100", "SPX", "US30", "DAX", "NDX"]):
        return "Equity Indices"
    if any(k in upper for k in ["BTC", "ETH", "SOL", "CRYPTO"]):
        return "Digital Assets"
    return "FX / Macro Pair"


# ==========================================
# 3. LangGraph Node 1: Macro Intelligence
# ==========================================
def macro_node(state: SwarmState) -> dict:
    asset = state["asset"].strip() or "XAUUSD"
    timeframe = state["timeframe"]
    session = state["session"]
    asset_class = classify_asset_class(asset)
    api_key = get_api_key()

    if state["use_llm"] and api_key:
        llm_out = call_llm_agent(
            system_prompt=(
                "You are the Macro Intelligence Agent in a multi-agent trading swarm. "
                "Return strict JSON with keys: regime, bias, confidence, drivers (list of 3 short strings), watch_events (list of 2 short strings)."
            ),
            user_prompt=(
                f"Asset: {asset} ({asset_class}) | Timeframe: {timeframe} | Session: {session}. "
                "Provide disciplined macro regime framing, rates/liquidity drivers, and event risks."
            ),
            api_key=api_key,
        )
        if llm_out and "regime" in llm_out:
            return {
                "macro_report": {
                    "asset_class": asset_class,
                    "regime": llm_out.get("regime", "Adaptive Macro Regime"),
                    "bias": llm_out.get("bias", "Neutral / Selective"),
                    "confidence": llm_out.get("confidence", "Moderate"),
                    "drivers": llm_out.get("drivers", [])[:3],
                    "watch_events": llm_out.get("watch_events", [])[:2],
                },
                "engine_mode": "LLM-Assisted + Quant Guardrails",
            }

    if "GOLD" in asset.upper() or "XAU" in asset.upper():
        bias = "Rate- & Yield-Sensitive"
        regime = "Real Yields vs. Sovereign Liquidity"
        drivers = [
            "Real Treasury yields and USD index direction dictate gold trend persistence.",
            f"{session} session overlap typically brings the cleanest liquidity sweeps and spread normalization.",
            "Central bank tone and inflation expectations drive multi-hour continuation vs. chop.",
        ]
        watch_events = [
            "Avoid oversized entries right before tier-1 US macro or central bank headlines.",
            "Watch for false breakouts around prior session highs/lows before London/NY open.",
        ]
    elif asset_class == "Equity Indices":
        bias = "Liquidity- & Volatility-Driven"
        regime = "Risk Appetite & Rate Expectations"
        drivers = [
            "Tech/growth rate sensitivity and index breadth govern intraday trend quality.",
            f"{session} liquidity flow sets opening range expansion vs. mean-reversion.",
            "Volatility spikes often widen slippage faster than headline direction.",
        ]
        watch_events = [
            "Respect opening drive momentum only when confirmed by follow-through structure.",
            "Cut size during choppy midday or pre-news compression.",
        ]
    elif asset_class == "Digital Assets":
        bias = "Liquidity- & Momentum-Led"
        regime = "High-Beta Risk & Leverage Cycle"
        drivers = [
            "Spot liquidity depth and funding/leverage conditions shape breakout sustainability.",
            f"{session} session transitions can trigger rapid stop hunts in thin order books.",
            "Correlation with broader risk assets spikes during macro surprises.",
        ]
        watch_events = [
            "Expect sharp wicks around obvious liquidity clusters.",
            "Do not chase extended candles without structural pullback confirmation.",
        ]
    else:
        bias = "Rate-Differential & Session-Led"
        regime = "Policy Divergence & Liquidity Flow"
        drivers = [
            "Interest rate expectations and session liquidity drive directional follow-through.",
            f"{session} window determines whether breakouts hold or revert to mean.",
            "Cross-market risk sentiment filters low-probability range trades.",
        ]
        watch_events = [
            "Check economic calendar before entering ahead of major rate/data releases.",
            "Stand aside if spreads widen abnormally during off-peak hours.",
        ]

    return {
        "macro_report": {
            "asset_class": asset_class,
            "regime": regime,
            "bias": bias,
            "confidence": "Structured Baseline",
            "drivers": drivers,
            "watch_events": watch_events,
        },
        "engine_mode": "Deterministic Quant Swarm (No API Key Needed)",
    }


# ==========================================
# 4. LangGraph Node 2: Surveillance Agent
# ==========================================
def surveillance_node(state: SwarmState) -> dict:
    asset = state["asset"].strip() or "XAUUSD"
    timeframe = state["timeframe"]
    session = state["session"]
    macro = state["macro_report"]
    api_key = get_api_key()

    if state["use_llm"] and api_key:
        llm_out = call_llm_agent(
            system_prompt=(
                "You are the Surveillance Agent in a multi-agent trading swarm. "
                "Return strict JSON with keys: structure_state, liquidity_focus, alerts (list of 3 short strings), confirmation_rule."
            ),
            user_prompt=(
                f"Asset: {asset} | Timeframe: {timeframe} | Session: {session} | "
                f"Macro Bias: {macro.get('bias')} | Regime: {macro.get('regime')}. "
                "Provide market structure surveillance, liquidity zones, and confirmation rules."
            ),
            api_key=api_key,
        )
        if llm_out and "structure_state" in llm_out:
            return {
                "surveillance_report": {
                    "structure_state": llm_out.get("structure_state", "Monitoring Key Levels"),
                    "liquidity_focus": llm_out.get("liquidity_focus", "Prior Highs/Lows & Session Range"),
                    "alerts": llm_out.get("alerts", [])[:3],
                    "confirmation_rule": llm_out.get("confirmation_rule", "Wait for candle close & retest."),
                }
            }

    return {
        "surveillance_report": {
            "structure_state": f"{timeframe} Market Structure & Volatility Scan",
            "liquidity_focus": f"{session} Session Highs/Lows, Equal Highs/Lows & Range Boundaries",
            "alerts": [
                f"Track {asset} sweep of prior session liquidity before committing to directional bias.",
                f"Monitor {timeframe} momentum & candle close quality rather than intrawick spikes.",
                "Flag sudden range expansion or spread widening as a volatility-shift warning.",
            ],
            "confirmation_rule": (
                f"Require a clean {timeframe} structural break/rejection aligned with '{macro.get('bias')}' "
                "before risking capital."
            ),
        }
    }


# ==========================================
# 5. LangGraph Node 3: Risk & Strategist Agent
# ==========================================
def risk_strategist_node(state: SwarmState) -> dict:
    balance = max(state["account_balance"], 0.0)
    risk_pct = max(state["risk_pct"], 0.0)
    stop_units = max(state["stop_pips_or_pts"], 0.1)

    max_dollar_risk = round(balance * (risk_pct / 100.0), 2)
    # Illustrative unit sizing: dollar risk divided by stop distance in price/pip units
    suggested_units = round(max_dollar_risk / stop_units, 2)

    hard_cap_breached = risk_pct > 2.0 or balance <= 0
    approved = bool(state["human_approved"]) and not hard_cap_breached

    if hard_cap_breached:
        veto_reason = "Risk per trade exceeds 2.0% hard safety cap or account balance is zero."
    elif not state["human_approved"]:
        veto_reason = "Human-in-the-Loop approval box is unchecked."
    else:
        veto_reason = "Within risk cap and human approval granted."

    return {
        "risk_report": {
            "max_dollar_risk": max_dollar_risk,
            "risk_pct": risk_pct,
            "stop_units": stop_units,
            "suggested_units": suggested_units,
            "approved": approved,
            "veto_reason": veto_reason,
            "invalidation_rule": (
                f"Hard invalidation if price breaches structure beyond {stop_units:g} units "
                "or thesis fails before entry."
            ),
            "daily_guardrail": "Stop trading for the session after 2 consecutive losses or hitting daily drawdown limit.",
        }
    }


# ==========================================
# 6. Conditional Execution Routing Nodes
# ==========================================
def route_after_risk(state: SwarmState) -> str:
    return "approved_execution" if state["risk_report"].get("approved") else "risk_veto_hold"


def approved_execution_node(state: SwarmState) -> dict:
    r = state["risk_report"]
    asset = state["asset"].strip() or "XAUUSD"
    status = (
        f"APPROVED FOR EXECUTION — Max Risk: ${r['max_dollar_risk']:.2f} ({r['risk_pct']:.2f}%) | "
        f"Est. Size: {r['suggested_units']:.2f} units @ {r['stop_units']:g} stop"
    )
    brief = (
        f"**{asset}** ({state['timeframe']} · {state['session']}): Setup cleared by Macro, "
        f"Surveillance, and Risk gates. {r['invalidation_rule']}"
    )
    return {"execution_status": status, "final_brief": brief}


def risk_veto_hold_node(state: SwarmState) -> dict:
    r = state["risk_report"]
    asset = state["asset"].strip() or "XAUUSD"
    status = f"STANDBY / VETOED — {r['veto_reason']}"
    brief = (
        f"**{asset}** ({state['timeframe']} · {state['session']}): Execution held. "
        f"Max allowed risk cap is ${r['max_dollar_risk']:.2f} ({r['risk_pct']:.2f}%). {r['daily_guardrail']}"
    )
    return {"execution_status": status, "final_brief": brief}


# ==========================================
# 7. Build & Compile LangGraph Swarm
# ==========================================
@st.cache_resource
def build_trinity_graph():
    graph = StateGraph(SwarmState)
    graph.add_node("macro", macro_node)
    graph.add_node("surveillance", surveillance_node)
    graph.add_node("risk_strategist", risk_strategist_node)
    graph.add_node("approved_execution", approved_execution_node)
    graph.add_node("risk_veto_hold", risk_veto_hold_node)

    graph.set_entry_point("macro")
    graph.add_edge("macro", "surveillance")
    graph.add_edge("surveillance", "risk_strategist")
    graph.add_conditional_edges(
        "risk_strategist",
        route_after_risk,
        {
            "approved_execution": "approved_execution",
            "risk_veto_hold": "risk_veto_hold",
        },
    )
    graph.add_edge("approved_execution", END)
    graph.add_edge("risk_veto_hold", END)
    return graph.compile()


# ==========================================
# 8. Mobile-Friendly Streamlit UI
# ==========================================
st.set_page_config(
    page_title="SuzzyAI — Trinity Swarm",
    page_icon="⚡",
    layout="centered",
)

st.title("SuzzyAI — Trinity Swarm")
st.caption("Macro · Surveillance · Risk & Strategist (LangGraph)")

if "run_history" not in st.session_state:
    st.session_state.run_history = []

with st.form("trinity_form"):
    asset = st.text_input("Market / Asset Focus", value="XAUUSD")
    col1, col2 = st.columns(2)
    with col1:
        timeframe = st.selectbox("Timeframe", ["M15", "H1", "H4", "D1"], index=1)
    with col2:
        session = st.selectbox(
            "Trading Session",
            ["London / NY Overlap", "London Open", "New York Session", "Asian Session"],
            index=0,
        )

    col3, col4, col5 = st.columns(3)
    with col3:
        account_balance = st.number_input("Balance ($)", min_value=0.0, value=1000.0, step=100.0)
    with col4:
        risk_pct = st.number_input("Risk %", min_value=0.1, max_value=5.0, value=1.0, step=0.25)
    with col5:
        stop_units = st.number_input("Stop Distance", min_value=0.5, value=15.0, step=1.0)

    human_approved = st.checkbox("Human-in-the-Loop Approval for Action", value=True)
    use_llm = st.checkbox("Use OpenAI API if configured in Secrets", value=True)

    submitted = st.form_submit_button("Run Trinity Swarm", use_container_width=True)

if submitted:
    app_graph = build_trinity_graph()
    initial_state: SwarmState = {
        "asset": asset,
        "timeframe": timeframe,
        "session": session,
        "account_balance": float(account_balance),
        "risk_pct": float(risk_pct),
        "stop_pips_or_pts": float(stop_units),
        "human_approved": bool(human_approved),
        "use_llm": bool(use_llm),
        "macro_report": {},
        "surveillance_report": {},
        "risk_report": {},
        "execution_status": "",
        "final_brief": "",
        "engine_mode": "",
    }
    result = app_graph.invoke(initial_state)

    st.session_state.run_history.insert(
        0,
        {
            "time": datetime.now().strftime("%H:%M:%S"),
            "asset": result["asset"],
            "status": result["execution_status"],
            "brief": result["final_brief"],
        },
    )
    st.session_state.run_history = st.session_state.run_history[:5]

    st.caption(f"Engine: {result['engine_mode']}")
    if result["risk_report"].get("approved"):
        st.success(result["execution_status"])
    else:
        st.warning(result["execution_status"])

    st.info(result["final_brief"])

    st.subheader("1. Macro Agent")
    m = result["macro_report"]
    st.write(f"**Regime:** {m.get('regime')} | **Bias:** {m.get('bias')}")
    for d in m.get("drivers", []):
        st.write(f"- {d}")
    for w in m.get("watch_events", []):
        st.write(f"- *Watch:* {w}")

    st.subheader("2. Surveillance Agent")
    s = result["surveillance_report"]
    st.write(f"**Focus:** {s.get('liquidity_focus')}")
    for a in s.get("alerts", []):
        st.write(f"- {a}")
    st.write(f"**Rule:** {s.get('confirmation_rule')}")

    st.subheader("3. Risk & Strategist Agent")
    r = result["risk_report"]
    m1, m2, m3 = st.columns(3)
    m1.metric("Max Risk ($)", f"${r.get('max_dollar_risk', 0):.2f}")
    m2.metric("Risk %", f"{r.get('risk_pct', 0):.2f}%")
    m3.metric("Est. Units", f"{r.get('suggested_units', 0):.2f}")
    st.write(f"- {r.get('invalidation_rule')}")
    st.write(f"- {r.get('daily_guardrail')}")

if st.session_state.run_history:
    with st.expander("Recent Runs on This Session"):
        for item in st.session_state.run_history:
            st.write(f"**[{item['time']}] {item['asset']}** — {item['status']}")