"""One HTML file with the performance of the forecasts, the risk measures and trading.

    python -m elpris.dashboard

It reads what the other commands saved, so run them first: elpris.models and elpris.quarters for
the forecasts per hour and quarter-hour, elpris.backtest for the VaR and elpris.trade for trading.
A section without its file is shown with the command that creates it.

The page holds the values per day, and its script calculates the results for the dates that are chosen.
"""

import json
import math
from pathlib import Path

import pandas as pd

from elpris.backtest import VAR_PATH
from elpris.baseline import TEST_END, TEST_START
from elpris.database import DB_PATH
from elpris.models import FORECASTS_PATH
from elpris.quarters import QUARTER_FORECASTS_PATH
from elpris.trade import BRITISH, MARGIN_MODELS, TRADING_PATH

TEMPLATE = Path(__file__).with_name("dashboard_template.html")
OUTPUT = DB_PATH.parent / "dashboard.html"
NAMES = {
    "yesterday": "Yesterday's price",
    "ridge_a": "Ridge A",
    "lightgbm_a": "LightGBM A",
    "ridge_n": "Ridge N",
    "lightgbm_n": "LightGBM N",
    "lightgbm_c": "LightGBM C",
    "lightgbm_cw": "CW",
    "lightgbm_gas": "Gas",
    "lightgbm_cb": "CB, Energinet weather",
    "ridge_b": "Ridge B",
    "lightgbm_b": "LightGBM B",
    "lightgbm_cw_early": "CW without flow-based",
    "lightgbm_gas_early": "Gas without flow-based",
    "perfect": "Actual DK1 price",
}
# Energinet's wind and solar forecasts come at 18:00, after the auction
NOT_KNOWN = ["lightgbm_cb", "ridge_b", "lightgbm_b"]
# The lines in the forecast charts, in the order of their colours
CHART_MODELS = ["lightgbm_cw", "lightgbm_gas", "lightgbm_c", "ridge_a", "yesterday"]


def rows_by_area(forecasts: pd.DataFrame, slot: pd.Series) -> dict:
    """The price and forecasts of every row, and the sum of the errors of each day, per area.

    The rows of a day follow each other, so the number of rows per day tells them apart. Only the
    models in the charts have their forecasts included; the others only need their errors.
    """
    models = [name for name in NAMES if name in forecasts.columns]
    order = ["hour_utc"] + [name for name in ["quarter"] if name in forecasts.columns]
    section = {}
    for area, rows in forecasts.assign(slot=slot).groupby("area"):
        rows = rows.sort_values(order)
        day = rows["hour_dk"].str[:10]
        errors = rows[models].sub(rows["price_eur"], axis=0).abs().groupby(day)
        sums = errors.sum().round(2)
        section[area] = {
            "days": list(sums.index),
            "rows": list(errors.size()),
            "error_sums": {model: list(sums[model]) for model in models},
            "slot": list(rows["slot"]),
            "price": list(rows["price_eur"].round(2)),
            "forecasts": {model: list(rows[model].round(2)) for model in CHART_MODELS},
        }
    return section


def forecast_section(hours: pd.DataFrame, quarters: pd.DataFrame | None = None) -> dict:
    """The forecasts and errors per hour and, if saved, per quarter-hour.

    The time of day is the hour, or the quarter-hour counted from midnight (0 to 95).
    """
    hour = hours["hour_dk"].str[11:13].astype(int)
    section = {"hour": rows_by_area(hours, hour), "quarter": None}
    if quarters is not None:
        slot = quarters["hour_dk"].str[11:13].astype(int) * 4 + quarters["quarter"]
        section["quarter"] = rows_by_area(quarters, slot)
    return section


def risk_section(var: pd.DataFrame) -> dict:
    """The daily losses and VaR of each model and side."""
    columns = ["loss", *(name for name in var.columns if name.endswith("%"))]
    days = sorted(var["day"].unique())
    series = {}
    for (model, side), rows in var.groupby(["model", "side"], sort=False):
        rows = rows.set_index("day").loc[days]
        series.setdefault(model, {})[side] = {
            name: list(rows[name]) for name in columns
        }
    return {"days": days, "series": series}


def trading_section(trading: pd.DataFrame) -> dict:
    """Result and hours won per day of each forecast, with and without the chosen margin."""
    days = sorted(trading["day"].unique())
    daily, chosen = {}, {}
    for (british, costs, forecast, margin), rows in trading.groupby(
        ["british", "costs", "forecast", "margin"], sort=False
    ):
        key = f"{forecast} margin" if margin > 0 else forecast
        if margin > 0:
            chosen.setdefault(forecast, {})[british] = margin
        by_day = rows.set_index("day")[["result", "won"]].reindex(days, fill_value=0)
        daily.setdefault(british, {}).setdefault(costs, {})[key] = {
            "result": list(by_day["result"].round(2)),
            "won": list(by_day["won"]),
        }
    return {
        "days": days,
        "costs": list(trading["costs"].unique()),
        "chosen": chosen,
        "daily": daily,
    }


def collect(
    forecasts_path: Path = FORECASTS_PATH,
    quarters_path: Path = QUARTER_FORECASTS_PATH,
    var_path: Path = VAR_PATH,
    trading_path: Path = TRADING_PATH,
) -> dict:
    """Everything the page shows. A section is None when its file has not been made yet."""

    def read(path: Path, section):
        return section(pd.read_csv(path)) if path.exists() else None

    return {
        "made": pd.Timestamp.now(tz="Europe/Copenhagen").strftime("%Y-%m-%d %H:%M"),
        "test": {"start": TEST_START, "end": TEST_END},
        "names": NAMES,
        "not_known": NOT_KNOWN,
        "chart_models": CHART_MODELS,
        "british": list(BRITISH),
        "margin_models": MARGIN_MODELS,
        "forecasts": forecast_section(
            pd.read_csv(forecasts_path),
            pd.read_csv(quarters_path) if quarters_path.exists() else None,
        )
        if forecasts_path.exists()
        else None,
        "risk": read(var_path, risk_section),
        "trading": read(trading_path, trading_section),
    }


def plain(value):
    """The value with numpy types as Python types and NaN as None, so it can be written as JSON."""
    if isinstance(value, dict):
        return {key: plain(item) for key, item in value.items()}
    if isinstance(value, list | tuple):
        return [plain(item) for item in value]
    if hasattr(value, "item"):  # numpy scalars
        value = value.item()
    if isinstance(value, float) and math.isnan(value):
        return None
    return value


def render(data: dict, template: Path = TEMPLATE) -> str:
    """The page with the data in it. '</' is escaped so the data cannot close the script tag."""
    payload = json.dumps(plain(data), allow_nan=False, separators=(",", ":")).replace(
        "</", "<\\/"
    )
    return template.read_text().replace("/*DATA*/null", payload)


if __name__ == "__main__":
    OUTPUT.write_text(render(collect()))
    print(f"Saved {OUTPUT}")
