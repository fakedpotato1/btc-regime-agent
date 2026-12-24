"""Charts and tables for one backtest report. Pure functions, so they can be tested without Streamlit."""
import pandas as pd
import plotly.graph_objects as go

from assistant.strategies import SIZING_MEANING

STRATEGY = "#2a5bd7"      # blue
BENCHMARK = "#8a8f98"     # grey: the comparison, not the subject
DRAWDOWN = "#d62728"      # red, as chosen for drawdowns
GRID = "rgba(128,128,128,0.2)"   # faint on both light and dark pages


def pct(x, digits: int = 1) -> str:
    return "–" if x is None else f"{x * 100:.{digits}f}%"


def num(x, digits: int = 2) -> str:
    return "–" if x is None else f"{x:.{digits}f}"


def _layout(fig: go.Figure, title: str, y_title: str, y_format: str) -> go.Figure:
    fig.update_layout(title=title, height=330, margin=dict(l=10, r=10, t=50, b=10), hovermode="x unified",
                      legend=dict(orientation="h", y=1.02, x=1, xanchor="right", yanchor="bottom"),
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",   # take the page's light or dark
                      yaxis_title=y_title)
    fig.update_yaxes(tickformat=y_format, gridcolor=GRID, zerolinecolor=GRID)
    fig.update_xaxes(gridcolor=GRID)
    return fig


def equity_figure(curve: dict) -> go.Figure:
    """What $1 invested became, for the strategy and for buy and hold (fees included)."""
    fig = go.Figure()
    fig.add_scatter(x=curve["date"], y=curve["benchmark"], name="Buy and hold", line=dict(color=BENCHMARK, width=2),
                    hovertemplate="$%{y:.2f}")
    fig.add_scatter(x=curve["date"], y=curve["equity"], name="Strategy", line=dict(color=STRATEGY, width=2),
                    hovertemplate="$%{y:.2f}")
    return _layout(fig, "Value of $1 invested (after fees)", "", "$.2f")


def drawdowns(values: list[float]) -> list[float]:
    """How far below its previous peak each point is (0 at a new high)."""
    s = pd.Series(values, dtype=float)
    return (s / s.cummax() - 1).tolist()


def drawdown_figure(curve: dict) -> go.Figure:
    fig = go.Figure()
    fig.add_scatter(x=curve["date"], y=drawdowns(curve["benchmark"]), name="Buy and hold",
                    line=dict(color=BENCHMARK, width=1.5), hovertemplate="%{y:.1%}")
    fig.add_scatter(x=curve["date"], y=drawdowns(curve["equity"]), name="Strategy",
                    line=dict(color=DRAWDOWN, width=2), hovertemplate="%{y:.1%}")
    return _layout(fig, "Drawdown (fall from the previous peak)", "", ".0%")


def metrics_table(m: dict) -> pd.DataFrame:
    rows = [("Total return", pct(m["total_return"]), pct(m["benchmark_total_return"])),
            ("Annual return", pct(m["cagr"]), pct(m["benchmark_cagr"])),
            ("Annual volatility", pct(m["volatility"]), pct(m["benchmark_volatility"])),
            ("Sharpe ratio", num(m["sharpe"]), num(m["benchmark_sharpe"])),
            ("Max drawdown", pct(m["max_drawdown"]), pct(m["benchmark_max_drawdown"])),
            ("Longest drawdown (days)", str(m["max_drawdown_days"]), str(m["benchmark_max_drawdown_days"])),
            ("Trades", str(m["trades"]), "–"),
            ("Win rate", pct(m["win_rate"]), "–"),
            ("Fees paid", pct(m["fees_paid"], 2), "–")]
    return pd.DataFrame(rows, columns=["", "Strategy", "Buy and hold"]).set_index("")


REGIME_COLUMNS = ["Days", "Share of days", "Annual return", "Sharpe ratio", "Trades entered", "Average trade"]


def regime_table(analysis: dict, model: str) -> pd.DataFrame:
    """How the strategy did on days the given model (har or persistence) predicted each regime. Numbers, not text."""
    rows = [{"Predicted regime": name.capitalize(), "Days": r["days"], "Share of days": r["share_of_days"],
             "Annual return": r["ann_return"], "Sharpe ratio": r["sharpe"], "Trades entered": r["trades_entered"],
             "Average trade": r["avg_trade_return"]}
            for name, r in analysis["by_predicted_regime"][model].items()]
    return pd.DataFrame(rows).set_index("Predicted regime")


SIZING_SHORT = {"A": "Half size when turbulent", "B": "Smaller as turbulence gets likelier",
                "C": "Smaller in rougher regimes", "D": "Volatility target", "E": "Half size when calm",
                "F": "Smaller as calm gets likelier", "G": "Smaller in calmer regimes"}


def sizing_table(analysis: dict, model: str = "har") -> pd.DataFrame:
    """No sizing first, then each rule with the given forecast (har or persistence). Numbers, not text."""
    sizes = analysis["sizing_comparison"]
    rows = [("No sizing", "Always full size", sizes["none"])]
    rows += [(f"{r}. {SIZING_SHORT[r]}", SIZING_MEANING[r], s) for r in "ABCDEFG"
             if (s := sizes.get(f"{model}_{r}"))]
    return pd.DataFrame([{"Sizing rule": name, "How": how, "Total return": s["total_return"], "Sharpe ratio": s["sharpe"],
                          "Max drawdown": s["max_drawdown"], "Average size": s.get("avg_abs_position"),
                          "Beat no sizing": "✓" if s.get("helped") else ""} for name, how, s in rows]).set_index("Sizing rule")


def trades_table(trades: list[dict]) -> pd.DataFrame:
    """One row per trade; Side and Exit reason are dropped when every trade has the same value."""
    df = pd.DataFrame([{"Entry": t["entry_time"], "Exit": t["exit_time"], "Side": t["side"],
                        "Entry price": t["entry_price"], "Exit price": t["exit_price"], "Return": t["return"],
                        "Exit reason": t["exit_reason"]} for t in trades])
    return df.drop(columns=[c for c in ("Side", "Exit reason") if c in df and df[c].nunique() <= 1])
