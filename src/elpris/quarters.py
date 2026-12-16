"""Quarter-hour forecasts from the hourly forecasts: python -m elpris.quarters

Since 1 October 2025 the day-ahead price is set for every quarter-hour. The models forecast the
hourly average, which they can learn from all years, and this layer adds the shape inside the
hour, which can only be learnt from the quarter-hour prices. It never moves the hourly average:
both parts below sum to zero over the four quarters.

- ramp: a straight line through the hourly forecasts of the hours before and after, so the
  quarters rise into a morning peak and fall out of an evening peak.
- profile: the average shape of the same hour and quarter over the last 7 days, which were known
  at the auction.

The weight of each part is fitted by least squares on the quarter-hour prices of all earlier days
and refitted every week. Training whole models on quarter-hours did not do better, see
elpris.quarter_experiment.

The quarter forecasts of every model are saved for elpris.dashboard. Their baseline is the price
of the same quarter yesterday.
"""

from pathlib import Path

import numpy as np
import pandas as pd

from elpris.baseline import TEST_END, TEST_START
from elpris.database import DB_PATH, query
from elpris.models import FORECASTS_PATH

MODELS = ["lightgbm_cw", "lightgbm_gas"]  # shown part by part in the README
QUARTER_FORECASTS_PATH = (
    DB_PATH.parent / "quarter_forecasts.csv"
)  # used by elpris.dashboard
PROFILE_DAYS = 7
MIN_TRAIN_DAYS = 21  # days with both parts before the first fitted week
# Centre of each quarter relative to the centre of its hour, in hours
OFFSETS = np.array([-3, -1, 1, 3]) / 8
PARTS = ["ramp", "profile"]


def load_quarters(
    areas: tuple[str, ...] = ("DK1", "DK2"), db_path: Path = DB_PATH
) -> pd.DataFrame:
    """Quarter-hourly prices with the start of the quarter and the hour it belongs to, in UTC."""
    listed = ", ".join(f"'{area}'" for area in areas)
    quarters = query(
        "SELECT TimeUTC AS time_utc, PriceArea AS area, DayAheadPriceEUR AS price_eur "
        f"FROM DayAheadPrices WHERE PriceArea IN ({listed})",
        db_path,
    )
    time = pd.to_datetime(quarters["time_utc"])
    quarters["hour_utc"] = time.dt.strftime("%Y-%m-%dT%H:00:00")
    quarters["quarter"] = time.dt.minute // 15
    return quarters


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
        weeks.append({"week": first, **fit_weights(train)})
    return pd.DataFrame(weeks)


def fit_weights(data: pd.DataFrame) -> dict[str, float]:
    """Least-squares weights of the ramp and the profile on the quarters where both are known."""
    known = data.dropna(subset=PARTS)
    weights, *_ = np.linalg.lstsq(known[PARTS], known["shape"], rcond=None)
    return dict(zip(PARTS, weights))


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


def profile_before(day: str, quarters: pd.DataFrame) -> pd.DataFrame:
    """The average shape of each Danish hour and quarter over the 7 days before day.

    An area without all 7 days gets no profile, like in daily_profile.
    """
    time = pd.to_datetime(quarters["time_utc"]).dt.tz_localize("UTC")
    danish = time.dt.tz_convert("Europe/Copenhagen")
    first = str((pd.Timestamp(day) - pd.Timedelta(days=PROFILE_DAYS)).date())
    data = quarters.assign(day=danish.dt.strftime("%Y-%m-%d"), hour=danish.dt.hour)
    data = data[(data["day"] >= first) & (data["day"] < day)].copy()
    data["shape"] = data["price_eur"] - data.groupby(["area", "hour_utc"])[
        "price_eur"
    ].transform("mean")
    whole = data.groupby("area")["day"].transform("nunique") == PROFILE_DAYS
    profile = data[whole].groupby(["area", "hour", "quarter"])["shape"].mean()
    return profile.rename("profile").reset_index()


def forecast_quarters(
    hours: pd.DataFrame,
    models: list[str],
    quarters: pd.DataFrame,
    weights: dict[str, dict[str, float]],
) -> pd.DataFrame:
    """Quarter forecasts for the hours of one delivery day, from its hourly forecasts.

    The ramp comes from the hourly forecasts of the day, the profile from the quarter prices of
    the 7 days before it, and the weights from the backtest. Without a profile only the ramp is used.
    """
    day = hours["hour_dk"].min()[:10]
    hours = hours.reset_index(drop=True)
    rows = hours.loc[hours.index.repeat(4), ["hour_utc", "hour_dk", "area", *models]]
    rows = rows.reset_index(drop=True)
    rows["quarter"] = np.tile(np.arange(4), len(hours))
    start = pd.to_datetime(rows["hour_utc"]) + pd.to_timedelta(
        rows["quarter"] * 15, unit="m"
    )
    rows["time_utc"] = start.dt.strftime("%Y-%m-%dT%H:%M:%S")
    rows["hour"] = rows["hour_dk"].str[11:13].astype(int)
    rows = rows.merge(
        profile_before(day, quarters), on=["area", "hour", "quarter"], how="left"
    )
    profile = rows["profile"].fillna(0.0)
    profile -= profile.groupby([rows["area"], rows["hour_utc"]]).transform("mean")
    for model in models:
        slope = hours.assign(slope=hourly_slope(hours, model))[
            ["hour_utc", "area", "slope"]
        ]
        ramp = rows[["hour_utc", "area"]].merge(slope, how="left")["slope"]
        ramp = ramp.to_numpy() * OFFSETS[rows["quarter"]]
        rows[model] += (
            weights[model]["ramp"] * ramp + weights[model]["profile"] * profile
        )
    columns = ["time_utc", "hour_utc", "hour_dk", "area", "quarter"]
    return rows[[*columns, *models]]


def yesterday_quarters(quarters: pd.DataFrame, hours: pd.DataFrame) -> pd.Series:
    """The price of the same quarter 24 hours earlier, or the hourly price before quarter prices."""
    earlier = quarters[["time_utc", "area", "price_eur"]].assign(
        time_utc=lambda q: (
            pd.to_datetime(q["time_utc"]) + pd.Timedelta(days=1)
        ).dt.strftime("%Y-%m-%dT%H:%M:%S")
    )
    lagged = quarters[["time_utc", "area"]].merge(
        earlier, on=["time_utc", "area"], how="left"
    )
    hourly = quarters[["hour_utc", "area"]].merge(
        hours[["hour_utc", "area", "yesterday"]], on=["hour_utc", "area"], how="left"
    )
    return pd.Series(
        lagged["price_eur"].fillna(hourly["yesterday"]).to_numpy(), index=quarters.index
    )


def all_quarter_forecasts(
    hours: pd.DataFrame, quarters: pd.DataFrame, start: str, end: str
) -> pd.DataFrame:
    """The quarter forecast of every model in hours, on the quarters where all of them have one."""
    models = [
        column
        for column in hours.columns
        if column not in {"hour_utc", "hour_dk", "area", "price_eur", "yesterday"}
    ]
    result = quarters.merge(
        hours[["hour_utc", "hour_dk", "area"]], on=["hour_utc", "area"]
    )
    result = result[(result["hour_dk"] >= start) & (result["hour_dk"] < end)]
    result = result.reset_index(drop=True)
    result["yesterday"] = yesterday_quarters(result, hours)
    for model in models:
        data = add_parts(quarters, hours, model)
        data = data[(data["day"] >= start) & (data["day"] < end)]
        data[model] = quarter_forecast(
            data, walk_forward_weights(data, start, end), model
        )
        result = result.merge(
            data[["time_utc", "area", model]], on=["time_utc", "area"], how="left"
        )
    columns = [
        "time_utc",
        "hour_utc",
        "hour_dk",
        "area",
        "quarter",
        "price_eur",
        "yesterday",
    ]
    return result[[*columns, *models]].dropna().reset_index(drop=True)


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

    result = all_quarter_forecasts(hours, quarters, TEST_START, TEST_END)
    names = result.columns[result.columns.get_loc("yesterday") :]
    errors = result[names].sub(result["price_eur"], axis=0).abs()
    print(
        f"\nAll models, {len(result)} quarters from {result['hour_dk'].min()[:10]}, "
        "MAE against the quarter-hourly price, EUR/MWh"
    )
    print(errors.groupby(result["area"]).mean().T.round(2).to_string())
    result.to_csv(QUARTER_FORECASTS_PATH, index=False)
    print(f"Saved {QUARTER_FORECASTS_PATH.name}")
