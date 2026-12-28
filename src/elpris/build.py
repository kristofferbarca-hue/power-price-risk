"""Build the database, or bring it up to date: python -m elpris.build"""

from collections.abc import Callable
from datetime import date, timedelta
from pathlib import Path

import requests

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


# The best models can forecast tomorrow without these: Energinet's forecasts are only used by models B and CB,
# the British prices and the Viking auctions only by the trading test, and the models without
# flow-based limits are made for days where JAO is late.
OPTIONAL_TABLES = frozenset(
    {"Forecasts_Hour", "maxNetPos", "gb_prices", "viking_auctions"}
)


def update_steps() -> list[tuple[str, Callable[[], None]]]:
    """Each table with the step that fetches its missing days and saves them."""
    end = str(date.today() + timedelta(days=2))  # includes tomorrow, if published
    tomorrow = str(
        date.today() + timedelta(days=1)
    )  # for sources where end is included
    today = str(date.today())

    def old_prices():
        first = first_day_to_fetch("Elspotprices", "HourUTC", START)
        if first < SWITCH:
            old = fetch_dataset("Elspotprices", first, SWITCH)
            save(old, "Elspotprices", key=["HourUTC", "PriceArea"])

    def prices():
        first = first_day_to_fetch("DayAheadPrices", "TimeUTC", SWITCH)
        new = fetch_dataset("DayAheadPrices", first, end)
        save(new, "DayAheadPrices", key=["TimeUTC", "PriceArea"])

    def energinet_forecasts():
        first = first_day_to_fetch("Forecasts_Hour", "HourUTC", START)
        forecasts = fetch_dataset("Forecasts_Hour", first, end)
        save(forecasts, "Forecasts_Hour", key=["HourUTC", "PriceArea", "ForecastType"])

    def flow_based():
        first = first_day_to_fetch("maxNetPos", "dateTimeUtc", GO_LIVE)
        limits = fetch_max_net_pos(first, end).drop(columns=["id", "lastModifiedOn"])
        save(limits, "maxNetPos", key=["dateTimeUtc"])

    def weather():
        first = first_day_to_fetch("weather_forecasts", "hour_utc", WEATHER_START)
        save(fetch_weather(first, tomorrow), "weather_forecasts", key=["hour_utc"])

    def british_prices():
        first = first_day_to_fetch("gb_prices", "hour_utc", GB_START)
        save(fetch_gb_prices(first, tomorrow), "gb_prices", key=["hour_utc"])

    def viking():
        first = first_day_to_fetch("viking_auctions", "hour_utc", VIKING_START)
        auctions = fetch_viking(first, tomorrow)
        save(auctions, "viking_auctions", key=["hour_utc", "direction"])

    def gas():
        first = first_day_to_fetch("gas_prices", "day", FUELS_START)
        save(fetch_gas(first, today), "gas_prices", key=["day"])

    def co2():
        first = first_day_to_fetch("co2_auctions", "day", FUELS_START)
        save(fetch_co2(first, today), "co2_auctions", key=["day"])

    return [
        ("Elspotprices", old_prices),
        ("DayAheadPrices", prices),
        ("Forecasts_Hour", energinet_forecasts),
        ("maxNetPos", flow_based),
        ("weather_forecasts", weather),
        ("gb_prices", british_prices),
        ("viking_auctions", viking),
        ("gas_prices", gas),
        ("co2_auctions", co2),
    ]


def build(
    may_fail: frozenset[str] = frozenset(),
    steps: list[tuple[str, Callable[[], None]]] | None = None,
) -> list[str]:
    """Fetch the days that are missing and combine everything into hourly tables.

    A table in may_fail that cannot be updated, because its source is down or sends an answer that
    cannot be read, keeps the data it has and is returned. Any other failure stops the build.
    """
    failed = []
    for table, step in steps if steps is not None else update_steps():
        try:
            step()
        except (requests.RequestException, ValueError) as error:
            if table not in may_fail:
                raise
            print(
                f"Warning: {table} not updated, using the data already stored, if any ({error})"
            )
            failed.append(table)
    run_script(SQL_DIR / "create_prices.sql")
    run_script(SQL_DIR / "create_features.sql")
    return failed


if __name__ == "__main__":
    # JAO has refused scripts since December 2026. Only the trading test needs its auctions.
    build(may_fail=frozenset({"viking_auctions"}))
    print(
        query("""
            SELECT area, COUNT(*) AS hours, MIN(hour_dk) AS first, MAX(hour_dk) AS last
            FROM prices
            GROUP BY area
        """)
    )
