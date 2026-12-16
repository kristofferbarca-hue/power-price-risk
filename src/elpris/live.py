"""Live test: forecasts for tomorrow made before the capacity bids at 09:50 and saved with the time.

    python -m elpris.live snapshot   # before 09:50: save weather, gas price and price forecasts for tomorrow
    python -m elpris.live compare    # later: compare the saved weather forecasts with the archive
    python -m elpris.live score      # later: the error of the saved price forecasts, per hour and quarter

The backtest reads the forecasts from Open-Meteo's archive. The snapshot checks two things the
archive cannot show: that the forecasts for all hours of tomorrow are there before the auctions,
and that the archive later returns the same values as were published live. It also saves THE's
preliminary gas index, to check that the gas price the models use was known, and the forecasts of
the gas models, trained on all days up to today, so they can be scored once the prices are known.
"""

import sqlite3
import sys
from contextlib import closing
from pathlib import Path

import pandas as pd

from elpris.build import NOT_NEEDED_FOR_LIVE, SQL_DIR, build
from elpris.database import DB_PATH, query
from elpris.fuels import fetch_gas_preliminary
from elpris.holidays import add_holidays
from elpris.models import (
    CALENDAR,
    FLOW_BASED,
    FORECASTS_PATH,
    MODELS,
    PRICES,
    forecast,
)
from elpris.quarters import add_parts, fit_weights, forecast_quarters, load_quarters
from elpris.weather import fetch_weather, weather_columns

SNAPSHOT_DIR = DB_PATH.parent / "live"
DANISH = "Europe/Copenhagen"
AUCTION = "12:00"  # gate closure in Danish time
BIDS = "09:50"  # capacity bids on Viking Link close the day before
TOLERANCE = 0.01  # values are rounded to two decimals at most
AREAS = ["DK1", "DK2"]
# The models without flow-based limits can always be used for the capacity bids at 09:50
LIVE_MODELS = {
    "lightgbm_cw": MODELS["lightgbm_cw"],
    "lightgbm_gas": MODELS["lightgbm_gas"],
    "lightgbm_gas_early": MODELS["lightgbm_gas_early"],
}


def delivery_hours(day: str) -> pd.DatetimeIndex:
    """The UTC hours of one Danish day, so 23, 24 or 25 hours."""
    start = pd.Timestamp(day, tz=DANISH).tz_convert("UTC")
    end = (
        (pd.Timestamp(day) + pd.Timedelta(days=1)).tz_localize(DANISH).tz_convert("UTC")
    )
    return pd.date_range(start, end, freq="h", inclusive="left")


def fetch_day(day: str) -> pd.DataFrame:
    """The forecasts for every UTC hour of a Danish day, with a row for each hour even if it is missing."""
    hours = delivery_hours(day)
    first, last = str(hours[0].date()), str(hours[-1].date())
    weather = fetch_weather(first, last).set_index("hour_utc")
    index = hours.strftime("%Y-%m-%dT%H:00:00")
    return weather.reindex(index=index, columns=weather_columns()).rename_axis(
        "hour_utc"
    )


def snapshot(now: pd.Timestamp | None = None, folder: Path = SNAPSHOT_DIR) -> Path:
    """Save the forecasts for tomorrow with the time they were fetched."""
    now = now or pd.Timestamp.now(tz=DANISH)
    day = str((now + pd.Timedelta(days=1)).date())
    data = fetch_day(day)
    data.insert(0, "fetched_dk", now.strftime("%Y-%m-%dT%H:%M"))
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{day}.csv"
    data.to_csv(path)
    return path


def snapshot_gas(now: pd.Timestamp, folder: Path = SNAPSHOT_DIR / "gas") -> Path:
    """Save THE's preliminary gas table as it is now, for the delivery day tomorrow."""
    day = str((now + pd.Timedelta(days=1)).date())
    gas = fetch_gas_preliminary()
    gas.insert(0, "fetched_dk", now.strftime("%Y-%m-%dT%H:%M"))
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{day}.csv"
    gas.to_csv(path, index=False)
    return path


def features_with_day(day: str, db_path: Path = DB_PATH) -> pd.DataFrame:
    """The feature table including the hours of a delivery day whose prices are not known yet.

    Empty price rows for the day are added in SQLite's temporary schema, which shadows the stored
    tables for this connection only, so the database itself stays as it is.
    """
    sql = (SQL_DIR / "create_features.sql").read_text()
    for old, new in [
        ("DROP TABLE IF EXISTS features;", ""),
        ("CREATE TABLE features AS", "CREATE TEMP TABLE features AS"),
    ]:
        if sql.count(old) != 1:
            raise ValueError(f"create_features.sql has changed: {old}")
        sql = sql.replace(old, new)

    hours = delivery_hours(day)
    utc = hours.strftime("%Y-%m-%dT%H:%M:%S")
    dk = hours.tz_convert(DANISH).strftime("%Y-%m-%dT%H:%M:%S")
    with closing(sqlite3.connect(db_path)) as conn:
        known = {
            (row[0], row[1])
            for row in conn.execute(
                "SELECT hour_utc, area FROM main.prices WHERE hour_utc >= ? AND hour_utc <= ?",
                (utc[0], utc[-1]),
            )
        }
        empty = [
            (u, d, area, None)
            for area in AREAS
            for u, d in zip(utc, dk)
            if (u, area) not in known
        ]
        conn.execute("CREATE TEMP TABLE delivery (hour_utc, hour_dk, area, price_eur)")
        conn.executemany("INSERT INTO delivery VALUES (?, ?, ?, ?)", empty)
        conn.execute(
            "CREATE TEMP VIEW prices AS SELECT * FROM main.prices UNION ALL SELECT * FROM delivery"
        )
        conn.executescript(sql)
        features = pd.read_sql_query("SELECT * FROM temp.features", conn)
    return add_holidays(features)


def forecast_day(day: str, db_path: Path = DB_PATH) -> pd.DataFrame:
    """Forecasts for every hour of the day from models trained on all days before it.

    The forecasts are corrected as in the backtest, with the errors of the weeks before the day.
    """
    data = features_with_day(day, db_path).dropna(subset=CALENDAR + PRICES)
    days = data["hour_dk"].str[:10]
    rows = data[days == day]
    known = data[(days == day) | ((days < day) & data["price_eur"].notna())]
    after = str((pd.Timestamp(day) + pd.Timedelta(days=1)).date())
    if rows.empty:
        raise ValueError(f"No features for {day}, so yesterday's prices may be missing")

    result = rows[["hour_utc", "hour_dk", "area"]].copy()
    result["flow_based_known"] = rows[FLOW_BASED].notna().all(axis=1)
    result["gas_eur"] = rows["gas_eur"]
    result["co2_eur"] = rows["co2_eur"]
    for name in LIVE_MODELS:
        result[name] = forecast(known, name, day, after)
    return result


def snapshot_forecast(
    now: pd.Timestamp, folder: Path = SNAPSHOT_DIR / "forecasts"
) -> Path:
    """Bring the database up to date, forecast tomorrow and save it with the time it was made."""
    day = str((now + pd.Timedelta(days=1)).date())
    # A source the forecasts do not need must not stop them; the output says how much flow-based was known
    build(may_fail=NOT_NEEDED_FOR_LIVE)
    result = forecast_day(day)
    made = pd.Timestamp.now(tz=DANISH)  # after the training, so the time is honest
    result.insert(0, "made_dk", made.strftime("%Y-%m-%dT%H:%M"))
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{day}.csv"
    result.to_csv(path, index=False)
    return path


def snapshot_quarters(
    forecast_path: Path,
    folder: Path = SNAPSHOT_DIR / "quarters",
    db_path: Path = DB_PATH,
    backtest_path: Path = FORECASTS_PATH,
) -> Path:
    """Spread a saved hourly forecast over the quarters and save it with the time it was made.

    The weights of the ramp and the profile are fitted on the quarters of the backtest.
    """
    saved = pd.read_csv(forecast_path)
    backtest = pd.read_csv(backtest_path)
    quarters = load_quarters(db_path=db_path)
    models = list(LIVE_MODELS)
    weights = {
        model: fit_weights(add_parts(quarters, backtest, model)) for model in models
    }
    result = forecast_quarters(saved, models, quarters, weights)
    made = pd.Timestamp.now(tz=DANISH)
    result.insert(0, "made_dk", made.strftime("%Y-%m-%dT%H:%M"))
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / forecast_path.name
    result.to_csv(path, index=False)
    return path


def quarter_errors(path: Path, db_path: Path = DB_PATH) -> pd.DataFrame:
    """Mean absolute error of saved quarter forecasts per area, or nothing before the prices are known."""
    saved = pd.read_csv(path)
    actual = query(
        "SELECT TimeUTC AS time_utc, PriceArea AS area, DayAheadPriceEUR AS price_eur "
        f"FROM DayAheadPrices WHERE TimeUTC >= '{saved['time_utc'].min()}' "
        f"AND TimeUTC <= '{saved['time_utc'].max()}'",
        db_path,
    )
    both = saved.merge(actual, on=["time_utc", "area"])
    models = [name for name in LIVE_MODELS if name in both]
    return (
        both[models].sub(both["price_eur"], axis=0).abs().groupby(both["area"]).mean()
    )


def score(
    folder: Path = SNAPSHOT_DIR / "forecasts", db_path: Path = DB_PATH
) -> pd.DataFrame:
    """Mean absolute error of each saved forecast against the prices, for the days that are known."""
    rows = []
    for path in sorted(folder.glob("*.csv")):
        saved = pd.read_csv(path)
        actual = query(
            "SELECT hour_utc, area, price_eur FROM prices "
            f"WHERE hour_utc >= '{saved['hour_utc'].min()}' "
            f"AND hour_utc <= '{saved['hour_utc'].max()}'",
            db_path,
        )
        both = saved.merge(actual, on=["hour_utc", "area"])
        if both.empty:
            continue  # the prices of the day are not known yet
        for area, hours in both.groupby("area"):
            made = saved["made_dk"].iloc[0]
            deadline = (
                f"{pd.Timestamp(path.stem) - pd.Timedelta(days=1):%Y-%m-%d}T{BIDS}"
            )
            row = {
                "day": path.stem,
                "area": area,
                "made_dk": made,
                "before_bids": made < deadline,
            }
            for name in LIVE_MODELS:
                row[name] = round((hours[name] - hours["price_eur"]).abs().mean(), 2)
            quarters = folder.parent / "quarters" / path.name
            errors = quarter_errors(quarters, db_path) if quarters.exists() else None
            for name in LIVE_MODELS:
                known = errors is not None and area in errors.index
                row[f"{name}_quarters"] = (
                    round(errors.loc[area, name], 2) if known else None
                )
            rows.append(row)
    return pd.DataFrame(rows)


def compare_day(saved: pd.DataFrame, archive: pd.DataFrame) -> dict:
    """How complete the saved forecasts were, and how many of them the archive still returns."""
    columns = weather_columns()
    live = saved[columns]
    later = archive.reindex(index=live.index, columns=columns)
    both = live.notna() & later.notna()
    difference = (live - later).abs()[both]
    fetched = saved["fetched_dk"].iloc[0]
    return {
        "fetched_dk": fetched,
        "before_auction": fetched[11:] < AUCTION,
        "hours": len(live),
        "missing_live": int(live.isna().sum().sum()),
        "missing_archive": int(later.isna().sum().sum()),
        "share_equal": float((difference <= TOLERANCE).sum().sum() / both.sum().sum()),
        "largest_difference": float(difference.max().max()),
    }


def compare(folder: Path = SNAPSHOT_DIR) -> pd.DataFrame:
    """Compare every saved day that has passed with what the archive returns now."""
    today = str(pd.Timestamp.now(tz=DANISH).date())
    rows = []
    for path in sorted(folder.glob("*.csv")):
        day = path.stem
        if day >= today:
            continue  # the archive may still change for days that have not passed
        saved = pd.read_csv(path, index_col="hour_utc")
        rows.append({"day": day, **compare_day(saved, fetch_day(day))})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    command = sys.argv[1] if len(sys.argv) > 1 else ""
    if command == "snapshot":
        now = pd.Timestamp.now(tz=DANISH)
        path = snapshot(now)
        saved = pd.read_csv(path)
        missing = saved[weather_columns()].isna().sum().sum()
        print(f"Weather: {len(saved)} hours in {path.name}, {missing} values missing")
        path = snapshot_gas(now)
        print(f"Gas: THE's preliminary table in gas/{path.name}")
        path = snapshot_forecast(now)
        saved = pd.read_csv(path)
        print(
            f"Forecast: {len(saved)} rows in forecasts/{path.name}, made at "
            f"{saved['made_dk'].iloc[0]}, flow-based known in "
            f"{saved['flow_based_known'].mean():.0%} of the hours"
        )
        path = snapshot_quarters(path)
        print(f"Quarters: {len(pd.read_csv(path))} rows in quarters/{path.name}")
    elif command == "score":
        table = score()
        print(table.to_string(index=False) if len(table) else "No scored days yet")
    elif command == "compare":
        table = compare()
        print(
            table.to_string(index=False) if len(table) else "No finished days saved yet"
        )
    else:
        sys.exit(__doc__)
