"""Experiment: train on quarter-hours instead of spreading the hourly forecast.

    python -m elpris.quarter_experiment [model]    # default lightgbm_gas, takes about five minutes

elpris.quarters forecasts the hourly average with a model trained on all years and adds a shape
inside the hour with two least-squares weights fitted on the quarter-hour prices. This experiment
tests two ways of learning more from the quarter-hour prices:

- Direct: the model itself is trained on one row per quarter-hour. Before October 2025 the
  target is the hourly price in all four quarters, after it the quarter-hour price. The rows get
  the quarter, a flag for the quarter-hour market, the price of the same quarter yesterday and the
  weather forecasts interpolated to the middle of each quarter.
- Shape model: LightGBM learns the shape inside the hour from the quarter-hour prices only, with
  the ramp, the 7-day profile, yesterday's shape in the area and in Germany, and the change of
  the wind and solar forecasts. The shape is centred within each hour, so it does not move the
  hourly forecast.

JAO publishes the flow-based limits per quarter-hour, but they never change within an hour, so
they cannot help with the shape.

There are no quarter-hour prices before the test period. The choice is therefore made on its
first two months, until VALIDATION_END, and the rest of the period is the test.
"""

import sys

import lightgbm as lgb
import numpy as np
import pandas as pd

from elpris.baseline import TEST_END, TEST_START
from elpris.database import query
from elpris.models import (
    FORECASTS_PATH,
    MODELS,
    OPEN_METEO,
    load_features,
    walk_forward,
)
from elpris.quarters import (
    MIN_TRAIN_DAYS,
    OFFSETS,
    add_parts,
    hourly_slope,
    load_quarters,
    quarter_forecast,
    walk_forward_weights,
)

VALIDATION_END = "2026-01-01"
SHAPE_COLUMNS = [
    *["quarter", "hour", "weekday", "is_dk2", "ramp", "slope", "profile", "level"],
    *["shape_1d", "de_shape_1d", "solar", "solar_ramp", "wind_ramp"],
]


def quarter_time(hour_utc: pd.Series, quarter: pd.Series) -> pd.Series:
    """The start of each quarter in UTC, in the same text format as the database."""
    start = pd.to_datetime(hour_utc) + pd.to_timedelta(quarter * 15, unit="m")
    return start.dt.strftime("%Y-%m-%dT%H:%M:%S")


def expand_to_quarters(
    hours: pd.DataFrame, quarter_prices: pd.DataFrame
) -> pd.DataFrame:
    """Four rows per hour with the quarter-hour price where it exists and the hourly price before.

    The Open-Meteo forecasts are interpolated to the middle of each quarter along a straight line
    through the hours before and after, so their average over the hour stays the hourly value.
    """
    hours = hours.reset_index(drop=True)
    rows = []
    for quarter in range(4):
        rows.append(hours.assign(quarter=quarter))
        for column in OPEN_METEO:
            slope = hourly_slope(hours, column)
            rows[-1][column] = hours[column] + slope * OFFSETS[quarter]
    data = pd.concat(rows, ignore_index=True)
    data["time_utc"] = quarter_time(data["hour_utc"], data["quarter"])
    data["quarterly"] = (data["hour_dk"] >= TEST_START).astype(int)

    prices = quarter_prices[["time_utc", "area", "price_eur"]]
    data = data.merge(prices.rename(columns={"price_eur": "quarter_price"}), how="left")
    data["price_eur"] = data["quarter_price"].fillna(data["price_eur"])
    yesterday = prices.assign(
        time_utc=(
            pd.to_datetime(prices["time_utc"]) + pd.Timedelta(days=1)
        ).dt.strftime("%Y-%m-%dT%H:%M:%S")
    ).rename(columns={"price_eur": "price_1d_q"})
    data = data.merge(yesterday, how="left")
    data["price_1d_q"] = data["price_1d_q"].fillna(data["price_1d"])
    return data.sort_values(["area", "time_utc"]).reset_index(drop=True)


def direct_forecast(model: str) -> pd.DataFrame:
    """Walk-forward forecasts of a model trained on quarter-hours, for the quarters of the test."""
    make_model, columns, groups = MODELS[model]
    data = expand_to_quarters(load_features(), load_quarters())
    columns = [*columns, "quarter", "quarterly", "price_1d_q"]
    data["direct"] = walk_forward(
        data, make_model, columns, groups, TEST_START, TEST_END
    )
    return data[["time_utc", "area", "direct"]].dropna()


def shape_inputs(data: pd.DataFrame, model: str) -> pd.DataFrame:
    """The inputs of the shape model for each quarter of add_parts, all known before the auction."""
    data = data.copy()
    data["slope"] = data["ramp"] / OFFSETS[data["quarter"]]
    data["weekday"] = pd.to_datetime(data["day"]).dt.day_of_week
    data["is_dk2"] = (data["area"] == "DK2").astype(int)
    data["level"] = data[model]

    # Yesterday's shape of the same quarter in the area and in Germany
    prices = load_quarters(("DK1", "DK2", "DE"))
    prices["shape"] = prices["price_eur"] - prices.groupby(["area", "hour_utc"])[
        "price_eur"
    ].transform("mean")
    prices["time_utc"] = (
        pd.to_datetime(prices["time_utc"]) + pd.Timedelta(days=1)
    ).dt.strftime("%Y-%m-%dT%H:%M:%S")
    own = prices[["time_utc", "area", "shape"]].rename(columns={"shape": "shape_1d"})
    germany = prices.loc[prices["area"] == "DE", ["time_utc", "shape"]]
    data = data.merge(own, how="left").merge(
        germany.rename(columns={"shape": "de_shape_1d"}), how="left"
    )

    # How fast the summed wind and solar forecasts change around the hour
    weather = query("SELECT * FROM weather_forecasts").sort_values("hour_utc")
    weather["solar"] = weather.filter(like="solar_").sum(axis=1)
    weather["wind"] = weather.filter(like="wind_").sum(axis=1)
    for column in ["solar", "wind"]:
        weather[f"{column}_slope"] = (
            weather[column].shift(-1) - weather[column].shift(1)
        ) / 2
    data = data.merge(
        weather[["hour_utc", "solar", "solar_slope", "wind_slope"]], how="left"
    )
    data["solar_ramp"] = data["solar_slope"] * OFFSETS[data["quarter"]]
    data["wind_ramp"] = data["wind_slope"] * OFFSETS[data["quarter"]]
    return data


def shape_forecast(data: pd.DataFrame, model: str) -> pd.Series:
    """The hourly forecast plus a LightGBM shape, retrained every week on earlier quarters only."""
    shape = pd.Series(np.nan, index=data.index)
    for week in pd.date_range(TEST_START, TEST_END, freq="7D", inclusive="left"):
        first, last = str(week.date()), str((week + pd.Timedelta(days=7)).date())
        train = data[data["day"] < first]
        test = data[(data["day"] >= first) & (data["day"] < last)]
        if test.empty or train["day"].nunique() < MIN_TRAIN_DAYS:
            continue
        trees = lgb.LGBMRegressor(
            n_estimators=300,
            learning_rate=0.03,
            num_leaves=15,
            min_child_samples=50,
            subsample=0.8,
            subsample_freq=1,
            colsample_bytree=0.8,
            random_state=0,
            verbose=-1,
        )
        trees.fit(train[SHAPE_COLUMNS], train["shape"])
        shape[test.index] = trees.predict(test[SHAPE_COLUMNS])
    shape -= shape.groupby([data["area"], data["hour_utc"]]).transform("mean")
    return data[model] + shape


if __name__ == "__main__":
    model = sys.argv[1] if len(sys.argv) > 1 else "lightgbm_gas"
    hours = pd.read_csv(FORECASTS_PATH)
    if f"{model}_raw" in hours:
        # Without the correction per hour, which the model trained on quarter-hours does not get either
        hours[model] = hours[f"{model}_raw"]
    data = add_parts(load_quarters(), hours, model)
    data = data[(data["day"] >= TEST_START) & (data["day"] < TEST_END)]
    data = shape_inputs(data.dropna(subset=["profile"]).reset_index(drop=True), model)

    forecasts = pd.DataFrame(index=data.index)
    forecasts["hourly forecast, flat"] = data[model]
    weights = walk_forward_weights(data, TEST_START, TEST_END)
    forecasts["ramp and profile (elpris.quarters)"] = quarter_forecast(
        data, weights, model
    )
    forecasts["shape model"] = shape_forecast(data, model)
    print("Training the model on quarter-hours")
    direct = data[["time_utc", "area"]].merge(direct_forecast(model), how="left")[
        "direct"
    ]
    forecasts["trained on quarter-hours"] = direct.to_numpy()
    direct_mean = (
        forecasts["trained on quarter-hours"]
        .groupby([data["area"], data["hour_utc"]])
        .transform("mean")
    )
    forecasts["trained on quarter-hours, its hourly average + ramp and profile"] = (
        direct_mean + forecasts["ramp and profile (elpris.quarters)"] - data[model]
    )

    known = forecasts.notna().all(axis=1)
    period = np.where(data["day"] < VALIDATION_END, "validation", "test")
    errors = forecasts[known].sub(data.loc[known, "price_eur"], axis=0).abs()
    table = errors.groupby([period[known], data.loc[known, "area"]]).mean().T
    print(
        f"\n{model}: MAE against the quarter-hour prices in EUR/MWh, validation from "
        f"{data.loc[known, 'day'].min()} to {VALIDATION_END}, test to {TEST_END}"
    )
    print(table[["validation", "test"]].round(2).to_string())
