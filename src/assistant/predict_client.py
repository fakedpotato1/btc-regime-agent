"""The agent's prediction tool gets its forecast from the backend's own GET /predict endpoint, over HTTP.

The endpoint is the single official way to get a prediction: the page, the agent and anyone using the API
all receive the same answer. Tests pass a fake forecaster instead, so they need no running server.
"""
import os

import httpx

from regime import ForecastUnavailable

DEFAULT_URL = "http://127.0.0.1:8000"


class PredictApiClient:
    """Same interface as RegimeForecaster (forecast() -> dict), but asks the API instead of computing locally."""

    def __init__(self, base_url: str | None = None, timeout: float = 60.0, transport=None):
        self.base_url = (base_url or os.environ.get("PREDICT_API_URL") or DEFAULT_URL).rstrip("/")
        self.timeout, self.transport = timeout, transport

    def forecast(self) -> dict:
        try:
            with httpx.Client(timeout=self.timeout, transport=self.transport) as client:
                r = client.get(f"{self.base_url}/predict")
        except httpx.HTTPError as e:
            raise ForecastUnavailable(f"The prediction API could not be reached ({type(e).__name__}).") from e
        if r.status_code != 200:
            try:
                detail = r.json().get("detail")
            except ValueError:
                detail = None
            raise ForecastUnavailable(detail or f"The prediction API answered with status {r.status_code}.")
        return r.json()
