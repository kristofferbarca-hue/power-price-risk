"""Build the database, or bring it up to date: python -m elpris.build"""

from datetime import date, timedelta
from pathlib import Path

from elpris.database import DB_PATH, latest, query, run_script, save
from elpris.fetch import fetch_dataset
from elpris.fuels import START as FUELS_START
from elpris.fuels import fetch_co2, fetch_gas
from elpris.gb import START as GB_START
from elpris.gb import fetch_gb_prices
from elpris.jao import GO_LIVE, fetch_max_net_pos
from elpris.viking import START as VIKING_START
from elpris.viking import fetch_viking
from elpris.weather import START as WEATHER_START
from elpris.weather import fetch_weather

SQL_DIR = Path(__file__).parents[2] / "sql"

START = "2023-01-01"
SWITCH = "2025-10-01"  # Elspotprices ends and DayAheadPrices begins
OVERLAP_DAYS = 2  # fetch the last days again, in case they were incomplete or corrected


def first_day_to_fetch(
    table: str, column: str, start: str, db_path: Path = DB_PATH
) -> str:
    """Start from the last stored day minus the overlap, or from start if there is no data yet."""
    last = latest(table, column, db_path)
    if last is None:
        return start
    first = date.fromisoformat(last[:10]) - timedelta(days=OVERLAP_DAYS)
    return max(start, str(first))


def build() -> None:
    """Fetch the days that are missing and combine everything into hourly tables."""
    end = str(date.today() + timedelta(days=2))  # includes tomorrow, if published

    first = first_day_to_fetch("Elspotprices", "HourUTC", START)
    if first < SWITCH:
        old = fetch_dataset("Elspotprices", first, SWITCH)
        save(old, "Elspotprices", key=["HourUTC", "PriceArea"])

    first = first_day_to_fetch("DayAheadPrices", "TimeUTC", SWITCH)
    new = fetch_dataset("DayAheadPrices", first, end)
    save(new, "DayAheadPrices", key=["TimeUTC", "PriceArea"])

    first = first_day_to_fetch("Forecasts_Hour", "HourUTC", START)
    forecasts = fetch_dataset("Forecasts_Hour", first, end)
    save(forecasts, "Forecasts_Hour", key=["HourUTC", "PriceArea", "ForecastType"])

    first = first_day_to_fetch("maxNetPos", "dateTimeUtc", GO_LIVE)
    flow_based = fetch_max_net_pos(first, end).drop(columns=["id", "lastModifiedOn"])
    save(flow_based, "maxNetPos", key=["dateTimeUtc"])

    first = first_day_to_fetch("weather_forecasts", "hour_utc", WEATHER_START)
    weather = fetch_weather(
        first, str(date.today() + timedelta(days=1))
    )  # end is included
    save(weather, "weather_forecasts", key=["hour_utc"])

    first = first_day_to_fetch("gb_prices", "hour_utc", GB_START)
    gb = fetch_gb_prices(
        first, str(date.today() + timedelta(days=1))
    )  # end is included
    save(gb, "gb_prices", key=["hour_utc"])

    first = first_day_to_fetch("viking_auctions", "hour_utc", VIKING_START)
    viking = fetch_viking(first, str(date.today() + timedelta(days=1)))
    save(viking, "viking_auctions", key=["hour_utc", "direction"])

    today = str(date.today())
    first = first_day_to_fetch("gas_prices", "day", FUELS_START)
    save(fetch_gas(first, today), "gas_prices", key=["day"])
    first = first_day_to_fetch("co2_auctions", "day", FUELS_START)
    save(fetch_co2(first, today), "co2_auctions", key=["day"])

    run_script(SQL_DIR / "create_prices.sql")
    run_script(SQL_DIR / "create_features.sql")


if __name__ == "__main__":
    build()
    print(
        query("""
            SELECT area, COUNT(*) AS hours, MIN(hour_dk) AS first, MAX(hour_dk) AS last
            FROM prices
            GROUP BY area
        """)
    )
