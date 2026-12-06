import io
import os
import json
import urllib.request
import urllib.error
from datetime import datetime
from typing import TypedDict, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import streamlit as st
from langgraph.graph import StateGraph, END


OWNER_NAME = "Suzzy3"
SYSTEM_NAME = "SuzzyAI — Trinity Swarm"


# ==========================================
# 1. Typed LangGraph Swarm State
# ==========================================
class SwarmState(TypedDict):
    asset: str
    timeframe: str
    session: str
    strategy_style: str
    direction: str
    reference_price: float
    account_balance: float
    risk_pct: float
    stop_distance: float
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


def call_llm_json(system_prompt: str, user_prompt: str, api_key: str, model: str = "gpt-4o-mini") -> Optional[dict]:
    url = "https://api.openai.com/v1/chat/completions"
    payload = {
        "model": model,
        "temperature": 0.25,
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
        llm_out = call_llm_json(
            system_prompt=(
                f"You are the Macro Intelligence Agent built for {OWNER_NAME}. "
                "Return strict JSON with keys: regime, bias, drivers (list of 3 short strings), watch_events (list of 2 short strings)."
            ),
            user_prompt=(
                f"Asset: {asset} ({asset_class}) | Timeframe: {timeframe} | Session: {session} | "
                f"Strategy: {state['strategy_style']} ({state['direction']}). "
                "Provide disciplined macro regime framing, rates/liquidity drivers, and event risks."
            ),
            api_key=api_key,
        )
        if llm_out and "regime" in llm_out:
            return {
                "macro_report": {
                    "asset_class": asset_class,
                    "regime": llm_out.get("regime", "Adaptive Macro Regime"),
                    "bias": llm_out.get("bias", "Selective"),
                    "drivers": llm_out.get("drivers", [])[:3],
                    "watch_events": llm_out.get("watch_events", [])[:2],
                },
                "engine_mode": "LLM-Assisted + Quant Guardrails",
            }

    if "GOLD" in asset.upper() or "XAU" in asset.upper():
        bias = "Real-Yield & Dollar-Sensitive"
        regime = "Sovereign Liquidity vs. Real Yields"
        drivers = [
            "US real yields and USD index direction set trend persistence on XAUUSD.",
            f"{session} brings peak institutional order flow and cleaner liquidity sweeps.",
            "Central bank demand and rate expectations govern breakout follow-through.",
        ]
        watch_events = [
            "Avoid full-size entries ahead of tier-1 US inflation, jobs, or Fed releases.",
            "Expect liquidity sweeps above/below prior session highs and lows before real expansion.",
        ]
    elif asset_class == "Equity Indices":
        bias = "Liquidity- & Volatility-Driven"
        regime = "Risk Appetite & Rate Expectations"
        drivers = [
            "Yield moves and mega-cap breadth dictate intraday trend quality.",
            f"{session} flow determines opening-range expansion vs. mean reversion.",
            "Sudden volatility spikes widen slippage faster than headline direction.",
        ]
        watch_events = [
            "Only press momentum after structure confirms beyond the opening range.",
            "Reduce exposure during pre-news compression or low-volume midday chop.",
        ]
    elif asset_class == "Digital Assets":
        bias = "Liquidity- & Momentum-Led"
        regime = "High-Beta Risk & Leverage Cycle"
        drivers = [
            "Spot order-book depth and leverage positioning drive breakout reliability.",
            f"{session} transitions frequently trigger stop-hunts around obvious highs/lows.",
            "Macro liquidity surprises quickly spill over into crypto volatility.",
        ]
        watch_events = [
            "Wait for candle closes rather than chasing long wicks into liquidity pools.",
            "Respect hard stop invalidation when funding/volatility accelerates.",
        ]
    else:
        bias = "Rate-Differential & Session-Led"
        regime = "Policy Divergence & Liquidity Flow"
        drivers = [
            "Central bank rate differentials and session volume guide directional follow-through.",
            f"{session} determines whether range breakouts hold or fade back inside.",
            "Cross-asset risk sentiment filters low-probability counter-trend trades.",
        ]
        watch_events = [
            "Verify high-impact calendar events before entering.",
            "Stand aside if spreads widen abnormally during session handoffs.",
        ]

    return {
        "macro_report": {
            "asset_class": asset_class,
            "regime": regime,
            "bias": bias,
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
    strategy = state["strategy_style"]
    direction = state["direction"]
    macro = state["macro_report"]
    api_key = get_api_key()

    if state["use_llm"] and api_key:
        llm_out = call_llm_json(
            system_prompt=(
                f"You are the Surveillance Agent built for {OWNER_NAME}. "
                "Return strict JSON with keys: liquidity_focus, alerts (list of 3 short strings), entry_trigger."
            ),
            user_prompt=(
                f"Asset: {asset} | Timeframe: {timeframe} | Session: {session} | "
                f"Strategy: {strategy} | Direction: {direction} | Macro Bias: {macro.get('bias')}. "
                "Define concrete entry trigger conditions and liquidity surveillance checks."
            ),
            api_key=api_key,
        )
        if llm_out and "liquidity_focus" in llm_out:
            return {
                "surveillance_report": {
                    "liquidity_focus": llm_out.get("liquidity_focus", "Session Highs/Lows"),
                    "alerts": llm_out.get("alerts", [])[:3],
                    "entry_trigger": llm_out.get("entry_trigger", "Wait for structure break and retest."),
                }
            }

    if strategy == "Session Sweep Reversal":
        trigger = (
            f"Wait for {asset} to sweep prior {session} high/low, then close back inside range on {timeframe} "
            f"with a displacement candle in the {direction} direction."
        )
    elif strategy == "Trend Continuation":
        trigger = (
            f"Wait for a pullback into a {timeframe} higher-low / lower-high structure zone during {session}, "
            f"followed by a momentum close confirming {direction} continuation."
        )
    else:
        trigger = (
            f"Wait for a clean {timeframe} candle close outside consolidation during {session}, "
            f"then enter on a controlled retest holding {direction} structure."
        )

    return {
        "surveillance_report": {
            "liquidity_focus": f"{session} Highs/Lows, Equal Highs/Lows & {timeframe} Key Structure",
            "alerts": [
                f"Watch how {asset} reacts at prior session extremes before committing capital.",
                f"Confirm {timeframe} candle body close strength rather than intrabar wicks.",
                "Abort setup if spread spikes or price chops sideways without displacement.",
            ],
            "entry_trigger": trigger,
        }
    }


# ==========================================
# 5. LangGraph Node 3: Risk & Strategist Agent
# ==========================================
def risk_strategist_node(state: SwarmState) -> dict:
    balance = max(state["account_balance"], 0.0)
    risk_pct = max(state["risk_pct"], 0.0)
    stop_dist = max(state["stop_distance"], 0.1)
    ref_price = max(state["reference_price"], 0.0)
    direction = state["direction"]
    strategy = state["strategy_style"]

    max_dollar_risk = round(balance * (risk_pct / 100.0), 2)
    suggested_units = round(max_dollar_risk / stop_dist, 2)

    # Calculate scenario Entry, Stop Loss, TP1 (1.5R), and TP2 (2.5R)
    if ref_price > 0:
        entry_buffer = round(stop_dist * 0.25, 4)
        if direction == "Long (Buy)":
            entry_low = round(ref_price - entry_buffer, 4)
            entry_high = round(ref_price + entry_buffer, 4)
            stop_loss = round(ref_price - stop_dist, 4)
            tp1 = round(ref_price + (stop_dist * 1.5), 4)
            tp2 = round(ref_price + (stop_dist * 2.5), 4)
        else:
            entry_low = round(ref_price - entry_buffer, 4)
            entry_high = round(ref_price + entry_buffer, 4)
            stop_loss = round(ref_price + stop_dist, 4)
            tp1 = round(ref_price - (stop_dist * 1.5), 4)
            tp2 = round(ref_price - (stop_dist * 2.5), 4)
        has_price_levels = True
    else:
        entry_low = entry_high = stop_loss = tp1 = tp2 = 0.0
        has_price_levels = False

    hard_cap_breached = risk_pct > 2.0 or balance <= 0
    approved = bool(state["human_approved"]) and not hard_cap_breached

    if hard_cap_breached:
        veto_reason = "Risk % exceeds 2.0% hard safety cap or account balance is zero."
    elif not state["human_approved"]:
        veto_reason = "Human-in-the-Loop approval checkbox is unchecked."
    else:
        veto_reason = f"Cleared for {OWNER_NAME} within 2.0% risk guardrail."

    exit_plan = (
        f"Take partial profit (50%) at TP1 (1.5R), move Stop Loss to breakeven, and trail remainder toward TP2 (2.5R). "
        f"Exit immediately on full invalidation beyond SL."
    )

    return {
        "risk_report": {
            "strategy": strategy,
            "direction": direction,
            "has_price_levels": has_price_levels,
            "reference_price": ref_price,
            "entry_low": entry_low,
            "entry_high": entry_high,
            "stop_loss": stop_loss,
            "tp1": tp1,
            "tp2": tp2,
            "max_dollar_risk": max_dollar_risk,
            "risk_pct": risk_pct,
            "stop_distance": stop_dist,
            "suggested_units": suggested_units,
            "approved": approved,
            "veto_reason": veto_reason,
            "exit_plan": exit_plan,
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
        f"APPROVED FOR {OWNER_NAME} — Max Risk: ${r['max_dollar_risk']:.2f} ({r['risk_pct']:.2f}%) | "
        f"Est. Size: {r['suggested_units']:.2f} units"
    )
    if r["has_price_levels"]:
        brief = (
            f"**{asset}** ({r['direction']} · {r['strategy']}): Entry Zone `{r['entry_low']:g} – {r['entry_high']:g}`, "
            f"Stop Loss `{r['stop_loss']:g}`, TP1 `{r['tp1']:g}`, TP2 `{r['tp2']:g}`."
        )
    else:
        brief = (
            f"**{asset}** ({r['direction']} · {r['strategy']}): Enter a Reference Price above to compute exact "
            f"Entry, Stop Loss, and Take Profit levels."
        )
    return {"execution_status": status, "final_brief": brief}


def risk_veto_hold_node(state: SwarmState) -> dict:
    r = state["risk_report"]
    asset = state["asset"].strip() or "XAUUSD"
    status = f"STANDBY / VETOED — {r['veto_reason']}"
    brief = (
        f"**{asset}** ({r['direction']} · {r['strategy']}): Execution held. "
        f"Max allowed risk cap is ${r['max_dollar_risk']:.2f} ({r['risk_pct']:.2f}%). {r['daily_guardrail']}"
    )
    return {"execution_status": status, "final_brief": brief}


# ==========================================
# 7. Visual Trade-Plan Chart Image Generator
# ==========================================
def build_trade_plan_image(asset: str, timeframe: str, direction: str, risk_report: dict) -> io.BytesIO:
    ref = risk_report["reference_price"] if risk_report["has_price_levels"] else 100.0
    stop_dist = risk_report["stop_distance"] if risk_report["has_price_levels"] else 10.0

    if direction == "Long (Buy)":
        sl = ref - stop_dist
        tp1 = ref + stop_dist * 1.5
        tp2 = ref + stop_dist * 2.5
        path = [
            ref - stop_dist * 0.6,
            ref - stop_dist * 0.2,
            ref - stop_dist * 0.45,
            ref,
            ref + stop_dist * 0.8,
            ref + stop_dist * 0.5,
            tp1,
            tp2,
        ]
    else:
        sl = ref + stop_dist
        tp1 = ref - stop_dist * 1.5
        tp2 = ref - stop_dist * 2.5
        path = [
            ref + stop_dist * 0.6,
            ref + stop_dist * 0.2,
            ref + stop_dist * 0.45,
            ref,
            ref - stop_dist * 0.8,
            ref - stop_dist * 0.5,
            tp1,
            tp2,
        ]

    steps = ["T-3", "T-2", "T-1", "Entry", "Move 1", "Retest", "TP1 (1.5R)", "TP2 (2.5R)"]

    fig, ax = plt.subplots(figsize=(7.5, 4.0), dpi=150)
    fig.patch.set_facecolor("#0E1117")
    ax.set_facecolor("#161B22")

    ax.plot(steps, path, color="#58A6FF", linewidth=2.3, marker="o", markersize=5, label="Projected Structure Path")
    ax.axhline(ref, color="#E3B341", linestyle="--", linewidth=1.4, label=f"Entry Ref ({ref:g})")
    ax.axhline(sl, color="#F85149", linestyle="-", linewidth=1.5, label=f"Stop Loss ({sl:g})")
    ax.axhline(tp1, color="#3FB950", linestyle="--", linewidth=1.3, label=f"TP1 1.5R ({tp1:g})")
    ax.axhline(tp2, color="#2EA043", linestyle="-", linewidth=1.5, label=f"TP2 2.5R ({tp2:g})")

    ax.axhspan(min(ref, sl), max(ref, sl), color="#F85149", alpha=0.10)
    ax.axhspan(min(ref, tp2), max(ref, tp2), color="#3FB950", alpha=0.10)

    mode_tag = "Scenario Levels" if risk_report["has_price_levels"] else "Normalized Preview (Enter Ref Price)"
    ax.set_title(f"{asset} ({timeframe}) — {direction} Strategy Map [{mode_tag}]", color="white", fontsize=11, pad=10)
    ax.tick_params(colors="#C9D1D9", labelsize=8)
    for spine in ax.spines.values():
        spine.set_color("#30363D")
    ax.grid(color="#30363D", linestyle=":", linewidth=0.6, alpha=0.7)
    ax.legend(loc="best", fontsize=7.5, facecolor="#0E1117", edgecolor="#30363D", labelcolor="white")

    plt.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png")
    plt.close(fig)
    buf.seek(0)
    return buf


# ==========================================
# 8. Owner Q&A Engine (Recognizes Suzzy3)
# ==========================================
def answer_owner_question(question: str, latest_run: Optional[dict], use_llm: bool) -> str:
    q = question.strip()
    if not q:
        return f"Ready whenever you are, {OWNER_NAME}. Ask about your current setup, entry/exit rules, or risk sizing."

    api_key = get_api_key()
    context_summary = "No swarm scan run yet in this session."
    if latest_run:
        r = latest_run["risk_report"]
        m = latest_run["macro_report"]
        s = latest_run["surveillance_report"]
        context_summary = (
            f"Asset: {latest_run['asset']} | Timeframe: {latest_run['timeframe']} | Session: {latest_run['session']} | "
            f"Strategy: {r.get('strategy')} ({r.get('direction')}) | Macro Bias: {m.get('bias')} | "
            f"Entry Trigger: {s.get('entry_trigger')} | Entry Zone: {r.get('entry_low')} - {r.get('entry_high')} | "
            f"Stop Loss: {r.get('stop_loss')} | TP1: {r.get('tp1')} | TP2: {r.get('tp2')} | "
            f"Max Risk: ${r.get('max_dollar_risk')} ({r.get('risk_pct')}%) | Status: {latest_run['execution_status']}"
        )

    if use_llm and api_key:
        llm_out = call_llm_json(
            system_prompt=(
                f"You are SuzzyAI, the private trading intelligence assistant created by and owned by {OWNER_NAME}. "
                f"Always address {OWNER_NAME} directly as the owner/creator. Be concise, tactical, honest about market uncertainty, "
                "and ground your answer in the current swarm run context when relevant. "
                "Return strict JSON with one key: answer."
            ),
            user_prompt=f"Current Swarm Context:\n{context_summary}\n\nOwner ({OWNER_NAME}) Question:\n{q}",
            api_key=api_key,
        )
        if llm_out and llm_out.get("answer"):
            return str(llm_out["answer"])

    q_lower = q.lower()
    if not latest_run:
        return (
            f"Hey {OWNER_NAME} — I recognize you as the owner of SuzzyAI. Run the Trinity Swarm above first with your "
            "asset and Reference Price, and I will break down your exact entry zone, stop loss, take-profit targets, "
            "and position size right here."
        )

    r = latest_run["risk_report"]
    s = latest_run["surveillance_report"]
    m = latest_run["macro_report"]

    if any(w in q_lower for w in ["entry", "enter", "buy", "sell", "when"]):
        levels = (
            f"around `{r['entry_low']:g} – {r['entry_high']:g}`"
            if r["has_price_levels"]
            else "once you enter your current Reference Price in the form above"
        )
        return (
            f"{OWNER_NAME}, for **{latest_run['asset']}** ({r['direction']} · {r['strategy']}), look for entry {levels} "
            f"only after this trigger fires: *{s.get('entry_trigger')}*"
        )

    if any(w in q_lower for w in ["exit", "stop", "tp", "target", "profit", "loss"]):
        if r["has_price_levels"]:
            return (
                f"{OWNER_NAME}, your structured exit map on **{latest_run['asset']}** is:\n"
                f"- **Stop Loss (Invalidation):** `{r['stop_loss']:g}`\n"
                f"- **TP1 (1.5R):** `{r['tp1']:g}` — secure 50% and move stop to breakeven\n"
                f"- **TP2 (2.5R):** `{r['tp2']:g}` — final target\n"
                f"- **Max Dollar Risk:** `${r['max_dollar_risk']:.2f}` ({r['risk_pct']:.2f}%)"
            )
        return (
            f"{OWNER_NAME}, enter a non-zero Reference Price above so I can compute exact Stop Loss, TP1 (1.5R), and TP2 (2.5R) numbers. "
            f"Your current max risk is capped at `${r['max_dollar_risk']:.2f}` ({r['risk_pct']:.2f}%)."
        )

    if any(w in q_lower for w in ["risk", "lot", "size", "balance", "safe"]):
        return (
            f"{OWNER_NAME}, on your `${latest_run['account_balance']:,.2f}` balance at `{r['risk_pct']:.2f}%` risk, "
            f"your hard loss cap is `${r['max_dollar_risk']:.2f}` with an estimated size of `{r['suggested_units']:.2f}` units "
            f"over a `{r['stop_distance']:g}` stop distance. {r['daily_guardrail']}"
        )

    return (
        f"{OWNER_NAME}, here is your live Trinity read on **{latest_run['asset']}** ({latest_run['timeframe']} · {latest_run['session']}):\n"
        f"- **Macro Regime:** {m.get('regime')} ({m.get('bias')})\n"
        f"- **Strategy & Status:** {r.get('strategy')} ({r.get('direction')}) — {latest_run['execution_status']}\n"
        f"- **Trigger:** {s.get('entry_trigger')}\n"
        f"- **Exit Plan:** {r.get('exit_plan')}"
    )


# ==========================================
# 9. Build & Compile LangGraph Swarm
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
# 10. Mobile-Friendly Streamlit UI
# ==========================================
st.set_page_config(
    page_title=SYSTEM_NAME,
    page_icon="⚡",
    layout="centered",
)

st.title(SYSTEM_NAME)
st.caption(f"Owner: {OWNER_NAME} · Macro · Surveillance · Risk & Strategist")

if "latest_run" not in st.session_state:
    st.session_state.latest_run = None
if "run_history" not in st.session_state:
    st.session_state.run_history = []
if "owner_qa_history" not in st.session_state:
    st.session_state.owner_qa_history = []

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

    col_s1, col_s2 = st.columns(2)
    with col_s1:
        strategy_style = st.selectbox(
            "Strategy Playbook",
            ["Breakout & Retest", "Session Sweep Reversal", "Trend Continuation"],
            index=0,
        )
    with col_s2:
        direction = st.selectbox("Trade Direction", ["Long (Buy)", "Short (Sell)"], index=0)

    col_p1, col_p2 = st.columns(2)
    with col_p1:
        reference_price = st.number_input(
            "Current / Reference Price (0 = preview)",
            min_value=0.0,
            value=2650.0,
            step=1.0,
            format="%.2f",
        )
    with col_p2:
        stop_distance = st.number_input(
            "Stop Distance (Price / Pts)",
            min_value=0.1,
            value=15.0,
            step=1.0,
            format="%.2f",
        )

    col_r1, col_r2 = st.columns(2)
    with col_r1:
        account_balance = st.number_input("Balance ($)", min_value=0.0, value=1000.0, step=100.0)
    with col_r2:
        risk_pct = st.number_input("Risk %", min_value=0.1, max_value=5.0, value=1.0, step=0.25)

    human_approved = st.checkbox("Human-in-the-Loop Approval for Action", value=True)
    use_llm = st.checkbox("Use OpenAI API if configured in Secrets", value=True)

    submitted = st.form_submit_button("Run Trinity Swarm", use_container_width=True)

if submitted:
    app_graph = build_trinity_graph()
    initial_state: SwarmState = {
        "asset": asset,
        "timeframe": timeframe,
        "session": session,
        "strategy_style": strategy_style,
        "direction": direction,
        "reference_price": float(reference_price),
        "account_balance": float(account_balance),
        "risk_pct": float(risk_pct),
        "stop_distance": float(stop_distance),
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
    st.session_state.latest_run = result
    st.session_state.run_history.insert(
        0,
        {
            "time": datetime.now().strftime("%H:%M:%S"),
            "asset": result["asset"],
            "status": result["execution_status"],
        },
    )
    st.session_state.run_history = st.session_state.run_history[:5]

if st.session_state.latest_run:
    res = st.session_state.latest_run
    r = res["risk_report"]
    m = res["macro_report"]
    s = res["surveillance_report"]

    st.caption(f"Engine: {res['engine_mode']}")
    if r.get("approved"):
        st.success(res["execution_status"])
    else:
        st.warning(res["execution_status"])

    st.info(res["final_brief"])

    # Visual Strategy Chart Image
    chart_buf = build_trade_plan_image(res["asset"], res["timeframe"], r["direction"], r)
    st.image(chart_buf, caption=f"{res['asset']} Strategy & Risk-Reward Map", use_container_width=True)

    if r["has_price_levels"]:
        l1, l2, l3, l4 = st.columns(4)
        l1.metric("Entry Zone", f"{r['entry_low']:g}–{r['entry_high']:g}")
        l2.metric("Stop Loss", f"{r['stop_loss']:g}")
        l3.metric("TP1 (1.5R)", f"{r['tp1']:g}")
        l4.metric("TP2 (2.5R)", f"{r['tp2']:g}")

    st.subheader("1. Macro Agent")
    st.write(f"**Regime:** {m.get('regime')} | **Bias:** {m.get('bias')}")
    for d in m.get("drivers", []):
        st.write(f"- {d}")
    for w in m.get("watch_events", []):
        st.write(f"- *Watch:* {w}")

    st.subheader("2. Surveillance Agent")
    st.write(f"**Focus:** {s.get('liquidity_focus')}")
    for a in s.get("alerts", []):
        st.write(f"- {a}")
    st.write(f"**Entry Trigger:** {s.get('entry_trigger')}")

    st.subheader("3. Risk & Strategist Agent")
    m1, m2, m3 = st.columns(3)
    m1.metric("Max Risk ($)", f"${r.get('max_dollar_risk', 0):.2f}")
    m2.metric("Risk %", f"{r.get('risk_pct', 0):.2f}%")
    m3.metric("Est. Units", f"{r.get('suggested_units', 0):.2f}")
    st.write(f"- **Exit Plan:** {r.get('exit_plan')}")
    st.write(f"- **Daily Guardrail:** {r.get('daily_guardrail')}")

# ==========================================
# 11. Separate Owner Q&A Portal (Suzzy3)
# ==========================================
st.divider()
with st.container(border=True):
    st.subheader(f"Owner Q&A Portal — Welcome, {OWNER_NAME}")
    st.caption("Private command box: ask about your entry trigger, stop loss, take-profit targets, or risk sizing.")

    with st.form("owner_qa_form", clear_on_submit=True):
        owner_question = st.text_input(
            f"Ask SuzzyAI ({OWNER_NAME})",
            placeholder="e.g., When should I enter, and where are my exits?",
        )
        ask_clicked = st.form_submit_button("Ask SuzzyAI", use_container_width=True)

    if ask_clicked and owner_question.strip():
        reply = answer_owner_question(owner_question, st.session_state.latest_run, bool(use_llm))
        st.session_state.owner_qa_history.insert(0, {"q": owner_question.strip(), "a": reply})
        st.session_state.owner_qa_history = st.session_state.owner_qa_history[:5]

    for item in st.session_state.owner_qa_history:
        st.markdown(f"**{OWNER_NAME}:** {item['q']}")
        st.markdown(f"**SuzzyAI:** {item['a']}")
        st.markdown("---")

if st.session_state.run_history:
    with st.expander("Recent Swarm Runs"):
        for item in st.session_state.run_history:
            st.write(f"**[{item['time']}] {item['asset']}** — {item['status']}")