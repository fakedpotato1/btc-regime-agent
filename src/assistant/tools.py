"""Tools the agent may call. Each returns JSON; every number the assistant quotes must come from one."""
import json

from haystack.tools import Tool

from regime import ForecastUnavailable, RegimeForecaster


def predict_tool(forecaster: RegimeForecaster) -> Tool:
    def predict_regime() -> str:
        try:
            return json.dumps(forecaster.forecast())
        except ForecastUnavailable as e:
            return json.dumps({"error": str(e)})

    return Tool(
        name="predict_regime",
        description=("Get the Bitcoin volatility regime forecast (calm, normal or turbulent) for the next 7 days, "
                     "using the latest completed day of prices. Returns HAR model and persistence baseline "
                     "probabilities as fractions from 0 to 1, the current regime, and a disclaimer. "
                     "It says nothing about price direction. Takes no arguments."),
        parameters={"type": "object", "properties": {}},
        function=predict_regime,
    )
