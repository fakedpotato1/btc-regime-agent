"""The agent's prediction tool reaches the model through the GET /predict API, and the frontend needs no backend code."""
import subprocess
import sys

import httpx
import pytest

from assistant.predict_client import PredictApiClient
from regime import ForecastUnavailable

FORECAST = {"forecast_from": "2026-12-24", "forecast_to": "2026-12-30", "har": {"turbulent": 0.88}}


def client(handler):
    return PredictApiClient(base_url="http://api.test/", transport=httpx.MockTransport(handler))


def test_calls_the_predict_endpoint_and_returns_its_json():
    seen = []

    def handler(request):
        seen.append((request.method, str(request.url)))
        return httpx.Response(200, json=FORECAST)

    assert client(handler).forecast() == FORECAST
    assert seen == [("GET", "http://api.test/predict")]


def test_api_error_becomes_forecast_unavailable_with_its_detail():
    with pytest.raises(ForecastUnavailable, match="Prices are too old"):
        client(lambda r: httpx.Response(503, json={"detail": "Prices are too old"})).forecast()


def test_unreachable_api_becomes_forecast_unavailable():
    def handler(request):
        raise httpx.ConnectError("refused")

    with pytest.raises(ForecastUnavailable, match="could not be reached"):
        client(handler).forecast()


def test_base_url_comes_from_the_environment(monkeypatch):
    monkeypatch.setenv("PREDICT_API_URL", "http://api:8000/")
    assert PredictApiClient().base_url == "http://api:8000"


def test_frontend_imports_no_backend_packages():
    """The frontend image only holds src/frontend and src/common, so the page must not import the backend."""
    code = ("import sys; import frontend.charts, frontend.view, frontend.client; "
            "bad = [m for m in ('haystack', 'backtest', 'assistant', 'rag', 'regime', 'api') if m in sys.modules]; "
            "print(bad); sys.exit(1 if bad else 0)")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env={**__import__("os").environ, "PYTHONPATH": "src"})
    assert out.returncode == 0, out.stdout + out.stderr
