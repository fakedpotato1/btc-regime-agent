"""The app's page: next week's regime in the sidebar, and a chat with the assistant.

Run locally (with the backend running):   streamlit run src/frontend/app.py
The backend's address comes from API_URL (default http://127.0.0.1:8000).
"""
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))          # so "frontend" and "assistant" import

import streamlit as st  # noqa: E402

from frontend import charts  # noqa: E402
from frontend.client import ApiClient, ApiError, NotFound  # noqa: E402
from frontend.view import CONFIRM_MESSAGE, attach_reports, config_lines, confirmed_draft, rule_lines  # noqa: E402

REGIMES = ["calm", "normal", "turbulent"]
REGIME_ICON = {"calm": "🟢", "normal": "🟡", "turbulent": "🔴"}
AVATAR = {"user": ":material/person:", "assistant": ":material/insights:"}

st.set_page_config(page_title="BTC Regime Assistant", page_icon="📈", layout="wide")


@st.cache_resource
def api() -> ApiClient:
    return ApiClient(os.environ.get("API_URL", "http://127.0.0.1:8000"))


@st.cache_data(ttl=3600, show_spinner=False)
def forecast() -> dict:
    return api().predict()


@st.cache_data(show_spinner=False)
def report(report_id: str) -> dict:
    return api().report(report_id)                                  # saved reports never change


# ---------- state ----------
def reset_state():
    st.session_state.update(cid=None, messages=[], drafts=[], reports=[])


def load_conversation(cid: str):
    """Redraw a conversation after a reload, using the id kept in the page address."""
    try:
        saved = api().conversation(cid)
    except NotFound:
        reset_state()
        st.query_params.clear()
        return
    st.session_state.update(cid=cid, messages=saved["messages"], drafts=saved["drafts"], reports=saved["reports"])


def send(message: str, spinner: str):
    st.session_state.messages.append({"role": "user", "text": message})
    try:
        with st.spinner(spinner):
            out = api().chat(message, st.session_state.cid)
    except ApiError as e:
        st.session_state.messages.pop()
        st.session_state.error = str(e)
        return
    known = st.session_state.reports                                   # keep earlier reports, add new ones
    st.session_state.update(cid=out["conversation_id"], drafts=out["drafts"],
                            reports=known + [r for r in out["reports"] if r not in known])
    st.session_state.messages.append({"role": "assistant", "text": out["reply"]})
    st.query_params["c"] = out["conversation_id"]


if "messages" not in st.session_state:
    reset_state()
cid_in_address = st.query_params.get("c")
if cid_in_address and cid_in_address != st.session_state.cid:
    try:
        load_conversation(cid_in_address)
    except ApiError as e:
        st.session_state.error = str(e)


# ---------- sidebar: next week's regime ----------
def show_forecast():
    st.subheader("Next week")
    try:
        f = forecast()
    except ApiError as e:
        st.warning(str(e))
        return
    call = f["har"]["call"]
    st.caption(f"{f['forecast_from']} → {f['forecast_to']} · BTC volatility")
    st.markdown(f"## {REGIME_ICON[call]} {call.capitalize()}",
                help="Forecast by the HAR model, a standard volatility model fitted to past BTC data.")
    for r in REGIMES:
        st.progress(f["har"][r], text=f"{r.capitalize()} · {charts.pct(f['har'][r], 0)}")
    st.markdown(f"Simple guess (same as this week): **{call.capitalize()} {charts.pct(f['persistence'][call], 0)}**")
    st.caption("The model hasn't beaten this simple guess yet.")
    if f.get("warning"):
        st.warning(f["warning"])
    with st.expander("Details"):
        st.markdown(f"- Now: **{f['current_regime']}**\n"
                    f"- Volatility, last 7 days: **{charts.pct(f['volatility']['last_7_days'])}**\n"
                    f"- Model's forecast: **{charts.pct(f['volatility']['har_forecast'])}**\n"
                    f"- Data until {f['data_until']}")
        st.caption(f["call_note"])


with st.sidebar:
    show_forecast()
    st.divider()
    if st.button("New chat", icon=":material/add:", width="stretch"):
        reset_state()
        st.query_params.clear()
        st.rerun()
    st.caption("Volatility only, not price direction. Not financial advice.")


# ---------- reports ----------
def _delta_pts(a: float, b: float, better: str) -> str:
    """Difference of two rounded percentages, in percentage points."""
    diff = round(a * 100, 1) - round(b * 100, 1)
    return f"{diff:+.1f} pts {better if diff > 0 else ''}vs buy & hold".replace("  ", " ")


PCT = st.column_config.NumberColumn(format="%.1f%%")


def as_pct(df, columns):
    """Fractions to percentages for display (0.123 -> 12.3), so every column shows one decimal."""
    return df.assign(**{c: df[c] * 100 for c in columns if c in df})
SHARPE = st.column_config.NumberColumn("Sharpe ratio", format="%.2f", help="Return per unit of risk. Above 1 is good.")


def show_report(report_id: str, expanded: bool):
    try:
        saved = report(report_id)
    except ApiError as e:
        st.warning(f"Could not load this report: {e}")
        return
    r = saved["report"]
    m, cfg, ra = r["metrics"], r["config"], r["regime_analysis"]
    title = cfg["meta"].get("description") or cfg["meta"]["name"]
    title = title if len(title) <= 70 else title[:67].rstrip(" ,.;:") + "…"
    with st.expander(f"📊 {title}", expanded=expanded):
        k = st.columns(4)
        k[0].metric("Total return", charts.pct(m["total_return"]),
                    _delta_pts(m["total_return"], m["benchmark_total_return"], ""),
                    help=f"Buy and hold: {charts.pct(m['benchmark_total_return'])}")
        k[1].metric("Sharpe ratio", charts.num(m["sharpe"]),
                    f"{round(m['sharpe'], 2) - round(m['benchmark_sharpe'], 2):+.2f} vs buy & hold",
                    help=f"Return per unit of risk. Above 1 is good. Buy and hold: {charts.num(m['benchmark_sharpe'])}")
        k[2].metric("Max drawdown", charts.pct(m["max_drawdown"]),
                    _delta_pts(m["max_drawdown"], m["benchmark_max_drawdown"], ""),
                    help=f"Worst fall from a peak; a positive difference means a smaller loss. "
                         f"Buy and hold: {charts.pct(m['benchmark_max_drawdown'])}")
        k[3].metric("Trades", m["trades"], f"{charts.pct(m['win_rate'], 0)} won", delta_color="off", delta_arrow="off",
                    help="Fees paid: " + charts.pct(m["fees_paid"], 2))
        notes = (ra.get("warnings", []) + ra.get("caveats", [])) if ra["available"] else [ra["reason"]]
        st.caption(f":material/warning: {cfg['backtest']['start']} → {cfg['backtest']['end']}. Past results; fees "
                   "included, slippage not. See Caveats.")

        tabs = st.tabs(["Performance", "By regime", "Sizing", "Trades", "Rules", f"Caveats ({len(notes)})"])
        with tabs[0]:
            st.plotly_chart(charts.equity_figure(r["equity_curve"]), key=f"eq-{report_id}")
            st.plotly_chart(charts.drawdown_figure(r["equity_curve"]), key=f"dd-{report_id}")
            with st.expander("All figures"):
                st.dataframe(charts.metrics_table(m))
        if ra["available"]:
            with tabs[1]:
                st.caption("How the strategy did on days each forecast predicted calm, normal or turbulent.")
                model = st.segmented_control("Forecast", ["HAR model", "Simple guess"], default="HAR model",
                                             key=f"regime-model-{report_id}", label_visibility="collapsed")
                st.dataframe(as_pct(charts.regime_table(ra, "har" if model != "Simple guess" else "persistence"),
                                    ("Share of days", "Annual return", "Average trade")),
                             column_config={c: PCT for c in ("Share of days", "Annual return")}
                             | {"Sharpe ratio": SHARPE,
                                "Trades entered": st.column_config.NumberColumn(
                                    help="Trades opened on days with this forecast."),
                                "Annual return": st.column_config.NumberColumn(
                                    format="%.1f%%", help="Yearly return over all days with this forecast, "
                                                          "including days out of the market."),
                                "Average trade": st.column_config.NumberColumn(
                                    format="%.1f%%", help="Average profit or loss per trade, entry to exit, after "
                                                          "fees. Each trade counts in the regime of the day it was "
                                                          "opened. Few trades make this noisy.")})
            with tabs[2]:
                st.caption("The same strategy with its position size set by the forecast (never above full size). "
                           "✓ means a higher Sharpe ratio and a smaller drawdown than no sizing.")
                model = st.segmented_control("Forecast", ["HAR model", "Simple guess"], default="HAR model",
                                             key=f"sizing-model-{report_id}", label_visibility="collapsed")
                st.dataframe(as_pct(charts.sizing_table(ra, "har" if model != "Simple guess" else "persistence"),
                                    ("Total return", "Max drawdown")),
                             column_config={"How": None, "Total return": PCT, "Max drawdown": PCT, "Sharpe ratio": SHARPE,
                                            "Average size": st.column_config.NumberColumn(
                                                format="%.2f", help="Average share of full size held (1 = full size).")})
        else:
            for t in (tabs[1], tabs[2]):
                t.info(ra["reason"])
        with tabs[3]:
            st.dataframe(as_pct(charts.trades_table(r["trades"]), ("Return",)), hide_index=True,
                         column_config={"Entry price": st.column_config.NumberColumn(format="dollar"),
                                        "Exit price": st.column_config.NumberColumn(format="dollar"),
                                        "Return": PCT})
        with tabs[4]:
            st.markdown("\n".join(f"- **{k}:** `{v}`" if k.startswith(("Long", "Short")) else f"- **{k}:** {v}"
                                   for k, v in config_lines(cfg)))
        with tabs[5]:
            st.markdown("\n".join(f"- {n}" for n in notes))


# ---------- main: chat ----------
if st.session_state.messages:
    st.markdown("#### 📈 BTC Regime Assistant")
else:
    st.title("📈 BTC Regime Assistant")
    st.caption("Ask about next week's volatility, what the research says, or describe a strategy to backtest.")

messages = st.session_state.messages
placed, unplaced = attach_reports(messages, st.session_state.reports, st.session_state.cid)
last_reply = max((i for i, m in enumerate(messages) if m["role"] == "assistant"), default=None)
for i, m in enumerate(messages):
    with st.chat_message(m["role"], avatar=AVATAR[m["role"]]):
        if m["role"] == "user" and confirmed_draft(m["text"]):
            st.markdown("✅ Confirmed. Run the backtest.")
        else:
            st.markdown(m["text"])
        for report_id in placed.get(i, []):
            show_report(report_id, expanded=i == last_reply)          # only the newest reply's report is open
for report_id in unplaced:
    show_report(report_id, expanded=False)

for d in st.session_state.drafts:
    if d["has_report"]:
        continue
    with st.container(border=True):
        st.markdown("**Check the rules, then run**")
        st.markdown("\n".join(f"- **{k}:** `{v}`" if k in ("Long entry", "Long exit", "Short entry", "Short exit")
                              else f"- **{k}:** {v}" if k else f"- {v}" for k, v in rule_lines(d["description"])))
        label = "Run backtest" if d["confirmed"] else "Confirm and run backtest"
        if st.button(label, key=f"confirm-{d['id']}", type="primary", icon=":material/play_arrow:"):
            try:
                if not d["confirmed"]:
                    api().confirm(st.session_state.cid, d["id"])
                send(CONFIRM_MESSAGE.format(id=d["id"]), "Running the backtest (up to a minute)…")
            except ApiError as e:
                st.session_state.error = str(e)
            st.rerun()

if st.session_state.get("error"):
    st.error(st.session_state.pop("error"))

if prompt := st.chat_input("Ask about the regime, the research, or a strategy to test", max_chars=4000):
    send(prompt, "Thinking…")
    st.rerun()
