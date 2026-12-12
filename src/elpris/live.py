"""Live test of the Open-Meteo forecasts that model CW uses.

    python -m elpris.live snapshot   # before the auction: save the forecasts for tomorrow
    python -m elpris.live compare    # later: compare the saved forecasts with the archive

The backtest reads the forecasts from Open-Meteo's archive. This checks two things the archive
cannot show: that the forecasts for all hours of tomorrow are there before the auction closes at
12:00 Danish time, and that the archive later returns the same values as were published live.
"""

import sys
from pathlib import Path

import pandas as pd

from elpris.database import DB_PATH
from elpris.weather import fetch_weather, weather_columns

SNAPSHOT_DIR = DB_PATH.parent / "live"
DANISH = "Europe/Copenhagen"
AUCTION = "12:00"  # gate closure in Danish time
TOLERANCE = 0.01  # values are rounded to two decimals at most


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
        path = snapshot()
        saved = pd.read_csv(path)
        missing = saved[weather_columns()].isna().sum().sum()
        print(f"Saved {len(saved)} hours in {path.name}, {missing} values missing")
    elif command == "compare":
        table = compare()
        print(
            table.to_string(index=False) if len(table) else "No finished days saved yet"
        )
    else:
        sys.exit(__doc__)
