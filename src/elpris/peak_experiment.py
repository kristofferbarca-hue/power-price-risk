"""Three ways to miss the price peaks by less: python -m elpris.peak_experiment [model]

The models forecast too low in the morning and evening peaks. This tests

- squared errors: trees that aim for the mean instead of the median, as peak prices are skewed
- load: the day-ahead forecasts of consumption in Denmark and Germany as extra inputs
- correction: subtract half of the average error in the same hour over the last 28 days

The strength and length of the correction were chosen on January to September 2025, and it is now
part of CW and the gas model (elpris.models.forecast). "uncorrected" is those models without it.
The load forecasts come from energy-charts.info (Fraunhofer ISE, free, no key). When they are
published has not been established: at 10:11 on 16 December 2026 the next day was still missing.
"""

import sys
import time

import pandas as pd
import requests

from elpris.baseline import TEST_END, TEST_START
from elpris.database import DB_PATH
from elpris.models import (
    MODELS,
    TREE_GROUPS,
    RelativeToGasCost,
    correct_by_hour,
    load_features,
    make_lightgbm,
    walk_forward,
)

WARM_UP = "2024-11-05"  # gives the correction errors to start from
VALIDATION_START = "2025-01-01"
PEAK_HOURS = [7, 8, 17, 18, 19, 20]
LOAD = ["load_dk", "load_de"]
LOAD_URL = "https://api.energy-charts.info/public_power_forecast"
LOAD_PATH = DB_PATH.parent / "load_forecasts.csv"


def make_lightgbm_squared():
    """The same trees as the other models, but minimising the squared error."""
    return make_lightgbm().set_params(objective="l2")


class RelativeToGasCostSquared(RelativeToGasCost):
    """The gas model with trees that minimise the squared error."""

    def __init__(self):
        self.model = make_lightgbm_squared()


SQUARED = {
    "lightgbm_cw": make_lightgbm_squared,
    "lightgbm_gas": RelativeToGasCostSquared,
}


def fetch_load(start: str, end: str) -> pd.DataFrame:
    """Hourly day-ahead load forecasts in MW for Denmark and Germany."""
    parts = []
    for country in ["dk", "de"]:
        for first in pd.date_range(start, end, freq="90D"):
            last = min(first + pd.Timedelta(days=89), pd.Timestamp(end))
            params = {
                "country": country,
                "production_type": "load",
                "forecast_type": "day-ahead",
                "start": str(first.date()),
                "end": str(last.date()),
            }
            for _ in range(5):
                response = requests.get(LOAD_URL, params=params, timeout=120)
                if response.status_code != 429:
                    break
                time.sleep(20)
            response.raise_for_status()
            answer = response.json()
            hour = pd.to_datetime(answer["unix_seconds"], unit="s").floor("h")
            parts.append(
                pd.DataFrame(
                    {
                        "hour_utc": hour.strftime("%Y-%m-%dT%H:00:00"),
                        "country": f"load_{country}",
                        "load": answer["forecast_values"],
                    }
                )
            )
            time.sleep(1.5)  # the API limits how often it can be asked
    load = pd.concat(parts).groupby(["hour_utc", "country"])["load"].mean()
    return load.unstack().reset_index()


def peak_errors(rows: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Error in all hours and in the peak hours, and the bias in the peaks, per area."""
    peak = rows["hour_dk"].str[11:13].astype(int).isin(PEAK_HOURS)
    errors = rows[columns].sub(rows["price_eur"], axis=0)
    parts = {
        "MAE": errors.abs().groupby(rows["area"]).mean(),
        "RMSE": (errors**2).groupby(rows["area"]).mean() ** 0.5,
        "MAE in peaks": errors[peak].abs().groupby(rows["area"]).mean(),
        "bias in peaks": errors[peak].groupby(rows["area"]).mean(),
    }
    return pd.concat({name: part.T for name, part in parts.items()}, axis=1)


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "lightgbm_gas"
    make_model, columns, _ = MODELS[name]
    if not LOAD_PATH.exists():
        print("Fetching load forecasts")
        fetch_load("2022-12-31", TEST_END).to_csv(LOAD_PATH, index=False)
    data = load_features().merge(pd.read_csv(LOAD_PATH), on="hour_utc", how="left")

    variants = {
        "uncorrected": (make_model, columns),
        "squared errors": (SQUARED[name], columns),
        "load": (make_model, columns + LOAD),
    }
    periods = [(WARM_UP, TEST_START), (TEST_START, TEST_END)]
    inside = (data["hour_dk"] >= WARM_UP) & (data["hour_dk"] < TEST_END)
    rows = data.loc[inside, ["hour_utc", "hour_dk", "area", "price_eur"]].copy()
    for variant, (make, inputs) in variants.items():
        print(f"Training {variant}")
        rows[variant] = pd.concat(
            walk_forward(data, make, inputs, TREE_GROUPS, *period) for period in periods
        )
    for variant in ["uncorrected", "load"]:
        rows[f"{variant} + correction"] = correct_by_hour(rows, variant)

    shown = [
        "uncorrected",
        "squared errors",
        "uncorrected + correction",
        "load",
        "load + correction",
    ]
    for title, start, end in [
        ("Validation", VALIDATION_START, TEST_START),
        ("Test", TEST_START, TEST_END),
    ]:
        part = rows[(rows["hour_dk"] >= start) & (rows["hour_dk"] < end)]
        print(f"\n{title}, {name}, EUR/MWh")
        print(peak_errors(part, shown).round(2).to_string())
