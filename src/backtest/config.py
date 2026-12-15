"""Backtest configuration: one TOML file (or the same fields as JSON) = one run.

The schema is the single source of truth for what a run may contain. Unknown
fields are rejected, every rule is parsed and checked, and the dates must fall
inside the data (or inside the out-of-sample forecast window when a regime
sizing rule is used). Error messages are written so the agent can fix its config.
"""
import hashlib
import json
import tomllib
from datetime import date
from pathlib import Path
from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .rules import parse_rule

DATA_START = date(2020, 4, 1)          # first warm-up day of the clean dataset
DATA_END = date(2026, 11, 23)          # last day of hourly data
FORECAST_START = date(2023, 1, 2)      # first day traded on an out-of-sample forecast (made 2023-01-01)
FORECAST_END = date(2026, 11, 16)      # last day with a known 7-day outcome


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Meta(_Strict):
    name: str = Field(min_length=1, max_length=80)
    description: str = ""


class Market(_Strict):
    symbol: Literal["BTCUSDT"] = "BTCUSDT"
    timeframe: Literal["1h", "4h", "1d"] = "1d"
    direction: Literal["long_short", "long_only", "short_only"] = "long_short"


class Rules(_Strict):
    long_entry: Optional[str] = None
    long_exit: Optional[str] = None
    short_entry: Optional[str] = None
    short_exit: Optional[str] = None

    @field_validator("*")
    @classmethod
    def _valid_rule(cls, v):
        if v is not None:
            parse_rule(v)                # raises RuleError (a ValueError) with a readable message
        return v


class Exits(_Strict):
    take_profit: Optional[float] = Field(default=None, gt=0, lt=1)   # fraction of entry price, e.g. 0.03
    stop_loss: Optional[float] = Field(default=None, gt=0, lt=1)
    # target that shrinks with time held: ((hours, fraction), ...), e.g. ((0, 0.12), (4, 0.06), (12, 0.03))
    take_profit_steps: Optional[tuple[tuple[int, float], ...]] = None
    max_hold_hours: Optional[int] = Field(default=None, ge=1, le=10_000)

    @model_validator(mode="after")
    def _steps(self):
        s = self.take_profit_steps
        if s is not None:
            if self.take_profit is not None:
                raise ValueError("use either take_profit or take_profit_steps, not both")
            hours = [h for h, _ in s]
            if not s or hours[0] != 0 or any(b <= a for a, b in zip(hours, hours[1:])) or not all(0 < f < 1 for _, f in s):
                raise ValueError("take_profit_steps needs increasing hours starting at 0 and fractions between 0 and 1, "
                                 "e.g. [[0, 0.12], [4, 0.06], [12, 0.03]]")
        return self


class Sizing(_Strict):
    rule: Literal["none", "A", "B", "C", "D", "E", "F", "G"] = "none"
    model: Literal["har", "persistence", "oracle"] = "har"


class Backtest(_Strict):
    start: date
    end: date
    fee: float = Field(default=0.0006, ge=0, le=0.01)               # per unit of position change


class BacktestConfig(_Strict):
    meta: Meta
    market: Market = Market()
    rules: Rules
    exits: Exits = Exits()
    sizing: Sizing = Sizing()
    backtest: Backtest

    @model_validator(mode="after")
    def _consistent(self):
        d, r = self.market.direction, self.rules
        if d != "short_only" and r.long_entry is None:
            raise ValueError(f"direction '{d}' needs rules.long_entry")
        if d != "long_only" and r.short_entry is None:
            raise ValueError(f"direction '{d}' needs rules.short_entry")
        b = self.backtest
        if not b.start < b.end:
            raise ValueError("backtest.start must be before backtest.end")
        if b.start < DATA_START or b.end > DATA_END:
            raise ValueError(f"backtest dates must lie within {DATA_START} .. {DATA_END}")
        if self.sizing.rule != "none" and (b.start < FORECAST_START or b.end > FORECAST_END):
            raise ValueError(f"regime sizing needs out-of-sample forecasts, which exist only for "
                             f"{FORECAST_START} .. {FORECAST_END}; change the dates or use sizing.rule = 'none'")
        if self.sizing.model == "oracle" and self.sizing.rule != "A":
            raise ValueError("the oracle (perfect-forecast reference, not tradable) is only defined for sizing rule 'A'")
        return self

    def config_hash(self) -> str:
        """Stable fingerprint of the run: same config -> same hash -> same result."""
        dump = self.model_dump(mode="json")
        for later_field in ("take_profit_steps", "max_hold_hours"):      # added after phase 3: unset -> old hashes stay valid
            if dump["exits"][later_field] is None:
                del dump["exits"][later_field]
        canonical = json.dumps(dump, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode()).hexdigest()[:16]


def load_config(path: str | Path) -> BacktestConfig:
    with open(path, "rb") as f:
        return BacktestConfig.model_validate(tomllib.load(f))
