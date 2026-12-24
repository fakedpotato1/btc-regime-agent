"""The Streamlit page, its API client and its charts. No backend, Gemini or database needed."""
import httpx
import pytest
from streamlit.testing.v1 import AppTest

from frontend import charts
from frontend.client import ApiClient, ApiError, NotFound
from frontend.view import CONFIRM_MESSAGE, attach_reports, config_lines, confirmed_draft, rule_lines

REGIME = {"days": 10, "share_of_days": 0.5, "ann_return": 0.1, "ann_volatility": 0.4, "sharpe": 0.3,
          "trades_entered": 2, "avg_trade_return": 0.01}
SIZE = {"total_return": 0.2, "sharpe": 0.4, "max_drawdown": -0.3, "calmar": 0.5, "avg_abs_position": 0.8}
METRICS = {k: 0.1 for k in ("total_return", "cagr", "volatility", "sharpe", "max_drawdown", "win_rate", "fees_paid",
                            "benchmark_total_return", "benchmark_cagr", "benchmark_volatility", "benchmark_sharpe",
                            "benchmark_max_drawdown")} | {"max_drawdown_days": 5, "benchmark_max_drawdown_days": 3,
                                                          "trades": 1}
REPORT = {
    "config": {"meta": {"name": "ema_test", "description": "EMA test"},
               "market": {"timeframe": "1d", "direction": "long_only"},
               "rules": {"long_entry": "ema(close, 20) > ema(close, 50)"}, "exits": {},
               "backtest": {"start": "2023-01-02", "end": "2026-11-16", "fee": 0.0006}},
    "metrics": METRICS | {"fees_paid": 0.01},
    "trades": [{"entry_time": "2023-01-02 00:00", "exit_time": "2023-01-05 00:00", "side": "long",
                "entry_price": 100.0, "exit_price": 110.0, "return": 0.1, "exit_reason": "signal"}],
    "equity_curve": {"date": ["2023-01-02", "2023-01-03", "2023-01-04"], "equity": [1.0, 1.2, 0.9],
                     "benchmark": [1.0, 1.1, 1.3]},
    "regime_analysis": {"available": True,
                        "by_predicted_regime": {m: {r: REGIME for r in ("calm", "normal", "turbulent")}
                                                for m in ("har", "persistence")},
                        "sizing_comparison": {"none": SIZE, "har_A": SIZE, "persistence_A": None},
                        "warnings": ["few trades"], "caveats": ["not shown to beat persistence"]},
}
FORECAST = {"data_until": "2026-12-22", "forecast_from": "2026-12-23", "forecast_to": "2026-12-29",
            "current_regime": "turbulent",
            "har": {"call": "turbulent", "calm": 0.01, "normal": 0.06, "turbulent": 0.93},
            "persistence": {"calm": 0.09, "normal": 0.40, "turbulent": 0.51},
            "volatility": {"last_7_days": 0.66, "har_forecast": 0.70}, "model": {"name": "har", "version": 1},
            "call_note": "The most likely regime.", "disclaimer": "Not shown to beat persistence.", "warning": None}


# ---------- client ----------
def client_for(handler) -> ApiClient:
    return ApiClient("http://test", transport=httpx.MockTransport(handler))


def test_client_returns_json_and_sends_the_conversation_id():
    seen = {}

    def handler(request):
        seen["body"] = request.content
        return httpx.Response(200, json={"reply": "hi"})
    assert client_for(handler).chat("hello", "abc") == {"reply": "hi"}
    assert b'"conversation_id":"abc"' in seen["body"].replace(b" ", b"")


@pytest.mark.parametrize("status, body, error, text", [
    (404, {"detail": "Report not found."}, NotFound, "Report not found."),
    (503, {"detail": "The database is not available right now."}, ApiError, "database is not available"),
    (422, {"detail": [{"msg": "too long"}]}, ApiError, "not valid"),
    (500, "oops", ApiError, "went wrong"),
])
def test_client_turns_errors_into_short_messages(status, body, error, text):
    def handler(request):
        return httpx.Response(status, json=body) if isinstance(body, dict) else httpx.Response(status, text=body)
    with pytest.raises(error, match=text):
        client_for(handler).report("x")


def test_client_explains_when_the_backend_is_unreachable():
    def handler(request):
        raise httpx.ConnectError("refused")
    with pytest.raises(ApiError, match="Cannot reach the backend"):
        client_for(handler).health()


# ---------- charts ----------
def test_drawdowns_measure_the_fall_from_the_previous_peak():
    assert charts.drawdowns([1.0, 1.2, 0.9, 1.3]) == pytest.approx([0.0, 0.0, -0.25, 0.0])


def test_report_tables_and_figures():
    assert charts.metrics_table(METRICS).loc["Total return", "Strategy"] == "10.0%"
    assert list(charts.regime_table(REPORT["regime_analysis"], "har").index) == ["Calm", "Normal", "Turbulent"]
    sizing = charts.sizing_table(REPORT["regime_analysis"], "har")
    assert list(sizing.index) == ["No sizing", "A. Half size when turbulent"]
    assert sizing.loc["A. Half size when turbulent", "Total return"] == 0.2                  # numbers, not text
    assert list(charts.sizing_table(REPORT["regime_analysis"], "persistence").index) == ["No sizing"]  # missing skipped
    trades = charts.trades_table(REPORT["trades"])
    assert trades.loc[0, "Return"] == 0.1 and "Side" not in trades and "Exit reason" not in trades  # all the same
    drawdown = charts.drawdown_figure(REPORT["equity_curve"])
    assert [t.name for t in drawdown.data] == ["Buy and hold", "Strategy"]
    assert drawdown.data[1].line.color == charts.DRAWDOWN
    assert len(charts.equity_figure(REPORT["equity_curve"]).data) == 2


# ---------- view helpers ----------
def test_reports_sit_under_the_reply_to_their_confirm_press():
    msgs = [{"role": "user", "text": "test EMA"}, {"role": "assistant", "text": "Check the rules."},
            {"role": "user", "text": CONFIRM_MESSAGE.format(id="ab12")}, {"role": "assistant", "text": "Results."},
            {"role": "user", "text": "thanks"}, {"role": "assistant", "text": "You're welcome."}]
    placed, unplaced = attach_reports(msgs, ["c1-ab12", "c1-ffff"], "c1")
    assert placed == {3: ["c1-ab12"]} and unplaced == ["c1-ffff"]
    assert confirmed_draft(msgs[2]["text"]) == "ab12" and confirmed_draft("I pressed Confirm") is None


def test_config_lines_list_the_tested_rules():
    config = {"market": {"timeframe": "4h", "direction": "long_only"},
              "rules": {"long_entry": "close > 1", "long_exit": None}, "exits": {"stop_loss": 0.05},
              "backtest": {"fee": 0.0006}}
    assert config_lines(config) == [("Market", "BTCUSDT, 4h bars, long only"), ("Long entry", "close > 1"),
                                    ("Stop loss", "5%"), ("Fee", "0.06% per trade")]


def test_rule_lines_split_keys_and_values():
    assert rule_lines("Long entry: ema(close, 20) > ema(close, 50)\nPlain line") == [
        ("Long entry", "ema(close, 20) > ema(close, 50)"), ("", "Plain line")]


# ---------- the page ----------
class FakeBackend:
    """Replaces ApiClient's methods: one strategy is drafted, confirmed and backtested."""

    def __init__(self):
        self.calls = []
        self.draft = {"id": "d1", "description": "Long entry: ema(close, 20) > ema(close, 50)", "confirmed": False,
                      "has_report": False}

    def predict(self, _self):
        return FORECAST

    def chat(self, _self, message, conversation_id=None):
        self.calls.append(("chat", message, conversation_id))
        if message.startswith("I pressed Confirm"):
            self.draft = self.draft | {"has_report": True}
            return {"conversation_id": "c1", "reply": "Total return 10.0%.", "tools": ["run_backtest"],
                    "drafts": [self.draft], "reports": ["c1-d1"]}
        return {"conversation_id": "c1", "reply": "Please check the rules and press Confirm.",
                "tools": ["draft_strategy"], "drafts": [self.draft],
                "reports": ["c1-d1"] if self.draft["has_report"] else []}

    def confirm(self, _self, cid, draft_id):
        self.calls.append(("confirm", cid, draft_id))
        self.draft = self.draft | {"confirmed": True}
        return {"confirmed": True}

    def report(self, _self, report_id):
        return {"id": report_id, "report": REPORT}


@pytest.fixture
def backend(monkeypatch):
    fake = FakeBackend()
    for name in ("predict", "chat", "confirm", "report"):
        method = getattr(fake, name)
        monkeypatch.setattr(ApiClient, name, lambda self, *a, m=method, **k: m(self, *a, **k))
    return fake


def test_page_drafts_confirms_and_shows_the_report(backend):
    page = AppTest.from_file("../src/frontend/app.py", default_timeout=60).run()
    assert not page.exception
    assert "Turbulent" in page.sidebar.markdown[0].value

    page.chat_input[0].set_value("Test a 20/50 EMA strategy").run()
    assert [m.markdown[0].value for m in page.chat_message] == ["Test a 20/50 EMA strategy",
                                                                "Please check the rules and press Confirm."]
    assert page.query_params["c"] in ("c1", ["c1"])
    assert not page.expander or "Backtest report" not in page.expander[0].label

    page.button(key="confirm-d1").click().run()
    assert not page.exception
    assert ("confirm", "c1", "d1") in backend.calls
    assert backend.calls[-1] == ("chat", "I pressed Confirm for strategy d1. Please run the backtest.", "c1")
    reports = [e for e in page.expander if e.label.startswith("📊")]
    assert len(reports) == 1 and reports[0].proto.expanded                       # newest report starts open
    assert not [b for b in page.button if b.key == "confirm-d1"]                 # the button goes once it has run
    assert page.chat_message[2].markdown[0].value == "✅ Confirmed. Run the backtest."

    page.chat_input[0].set_value("thanks").run()                                  # a later reply closes it
    assert not [e for e in page.expander if e.label.startswith("📊")][0].proto.expanded
    assert page.chat_message[-1].markdown[0].value == "Please check the rules and press Confirm."
