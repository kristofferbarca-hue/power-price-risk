"""Spread the hourly forecasts over the four quarter-hours of each hour: python -m elpris.quarters

Since 1 October 2025 the day-ahead price is set for every quarter-hour. The models forecast the
hourly average, so this layer adds a shape inside the hour. It never moves the hourly average:
both parts below sum to zero over the four quarters.

- ramp: a straight line through the hourly forecasts of the hours before and after, so the
  quarters rise into a morning peak and fall out of an evening peak.
- profile: the average shape of the same hour and quarter over the last 7 days, which were known
  at the auction.

The weight of each part is fitted by least squares on all earlier days and refitted every week.
"""

import numpy as np
import pandas as pd

from elpris.baseline import TEST_END, TEST_START
from elpris.database import query
from elpris.models import FORECASTS_PATH

MODELS = ["lightgbm_cw", "lightgbm_gas"]
PROFILE_DAYS = 7
MIN_TRAIN_DAYS = 21  # days with both parts before the first fitted week
# Centre of each quarter relative to the centre of its hour, in hours
OFFSETS = np.array([-3, -1, 1, 3]) / 8
PARTS = ["ramp", "profile"]


def load_quarters() -> pd.DataFrame:
    """Quarter-hourly prices in DK1 and DK2 with the hour they belong to."""
    quarters = query(
        "SELECT TimeUTC, PriceArea AS area, DayAheadPriceEUR AS price_eur "
        "FROM DayAheadPrices WHERE PriceArea IN ('DK1', 'DK2')"
    )
    time = pd.to_datetime(quarters["TimeUTC"])
    quarters["hour_utc"] = time.dt.strftime("%Y-%m-%dT%H:00:00")
    quarters["quarter"] = time.dt.minute // 15
    return quarters.drop(columns="TimeUTC")


def hourly_slope(hours: pd.DataFrame, column: str) -> pd.Series:
    """Change of column per hour around each hour, using only the hours of the same Danish day.

    The forecast for the next day is not known at the auction, so the last hour of the day uses
    the one-sided slope, and so does the first hour.
    """
    hours = hours.sort_values("hour_utc")
    groups = hours.groupby([hours["area"], hours["hour_dk"].str[:10]])[column]
    after, before = groups.shift(-1), groups.shift(1)
    slope = (after - before) / 2
    slope = slope.fillna(after - hours[column]).fillna(hours[column] - before)
    return slope.fillna(0)  # a day with a single hour has no shape


def add_parts(
    quarters: pd.DataFrame, hours: pd.DataFrame, model: str = MODELS[0]
) -> pd.DataFrame:
    """Join the hourly forecast to each quarter and add the ramp and the 7-day profile."""
    hours = hours[["hour_utc", "hour_dk", "area", model]].copy()
    hours["slope"] = hourly_slope(hours, model)
    data = quarters.merge(hours, on=["hour_utc", "area"])
    data["day"] = data["hour_dk"].str[:10]
    data["hour"] = data["hour_dk"].str[11:13].astype(int)

    data["ramp"] = data["slope"] * OFFSETS[data["quarter"]]
    hour_mean = data.groupby(["area", "hour_utc"])["price_eur"].transform("mean")
    data["shape"] = data["price_eur"] - hour_mean

    profile = daily_profile(data)
    data = data.merge(profile, on=["area", "day", "hour", "quarter"], how="left")

    # On the day clocks go back, hour 2 occurs twice. Centre the profile within each actual hour,
    # so it still sums to zero there.
    data["profile"] -= data.groupby(["area", "hour_utc"])["profile"].transform("mean")
    return data.drop(columns=["slope"])


def daily_profile(data: pd.DataFrame) -> pd.DataFrame:
    """Average shape of each hour and quarter over the 7 days before each day.

    A missing day stays missing, so the profile is only made from 7 whole days.
    """
    profile = []
    for area, rows in data.groupby("area"):
        table = rows.pivot_table(
            index="day", columns=["hour", "quarter"], values="shape"
        )
        table.index = pd.to_datetime(table.index)
        table = table.asfreq("D").rolling(PROFILE_DAYS).mean().shift(1)
        table.index = table.index.strftime("%Y-%m-%d").rename("day")
        long = table.stack(["hour", "quarter"], future_stack=True)
        profile.append(long.rename("profile").reset_index().assign(area=area))
    return pd.concat(profile)


def walk_forward_weights(data: pd.DataFrame, start: str, end: str) -> pd.DataFrame:
    """Weights of the ramp and profile for each week, fitted only on the days before that week."""
    known = data.dropna(subset=PARTS)
    weeks = []
    for week in pd.date_range(start, end, freq="7D", inclusive="left"):
        first = str(week.date())
        train = known[known["day"] < first]
        if train["day"].nunique() < MIN_TRAIN_DAYS:
            continue
        weights, *_ = np.linalg.lstsq(train[PARTS], train["shape"], rcond=None)
        weeks.append({"week": first, **dict(zip(PARTS, weights))})
    return pd.DataFrame(weeks)


def quarter_forecast(
    data: pd.DataFrame, weights: pd.DataFrame, model: str = MODELS[0]
) -> pd.Series:
    """The hourly forecast plus the weighted ramp and profile, using the weights of each day's week."""
    days = pd.DataFrame({"time": pd.to_datetime(data["day"])}, index=data.index)
    weeks = weights.assign(time=pd.to_datetime(weights["week"]))
    fitted = (
        pd.merge_asof(days.reset_index().sort_values("time"), weeks, on="time")
        .set_index("index")
        .reindex(data.index)
    )
    return data[model] + (data[PARTS] * fitted[PARTS]).sum(axis=1, min_count=len(PARTS))


if __name__ == "__main__":
    hours = pd.read_csv(FORECASTS_PATH)
    quarters = load_quarters()
    for model in MODELS:
        data = add_parts(quarters, hours, model)
        data = data[(data["day"] >= TEST_START) & (data["day"] < TEST_END)]
        weights = walk_forward_weights(data, TEST_START, TEST_END)
        data["quarters"] = quarter_forecast(data, weights, model)
        data = data.dropna(subset=["quarters"])

        hour_mean = data["price_eur"] - data["shape"]
        forecasts = {
            "hourly forecast, flat": data[model],
            "hourly forecast + 7-day profile": data[model] + data["profile"],
            "hourly forecast + ramp and profile": data["quarters"],
            "perfect hourly forecast, flat": hour_mean,
        }
        print(
            f"\n{model}: {len(data)} quarters from {data['day'].min()} to {data['day'].max()}"
        )
        print(
            f"Last weights: ramp {weights['ramp'].iloc[-1]:.2f}, profile {weights['profile'].iloc[-1]:.2f}"
        )
        table = pd.DataFrame(
            {
                name: (forecast - data["price_eur"]).abs().groupby(data["area"]).mean()
                for name, forecast in forecasts.items()
            }
        ).T
        print("MAE against the quarter-hourly price, EUR/MWh")
        print(table.round(2).to_string())
