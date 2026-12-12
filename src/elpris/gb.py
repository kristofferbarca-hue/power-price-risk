"""British day-ahead prices from NESO, converted to EUR with the ECB's exchange rate.

The prices are the hourly results of Nord Pool's N2EX auction for Great Britain, which NESO
publishes under the NESO Open Data Licence. The delivery periods are in GMT all year, so each
day has 24 hours, also when the clocks change.
"""

import io
import time

import pandas as pd
import requests

NESO_URL = "https://api.neso.energy/api/3/action/datastore_search_sql"
N2EX_RESOURCE = "4f27eea5-7038-4f73-9740-e3e4ad47c26a"
ECB_URL = "https://data-api.ecb.europa.eu/service/data/EXR/D.GBP.EUR.SP00.A"
START = "2021-09-20"  # first day NESO has
PAGE = 10_000  # rows per request


def get(url: str, params: dict, attempts: int = 3) -> requests.Response:
    """GET with a few retries when the server asks us to wait."""
    for _ in range(attempts):
        response = requests.get(url, params=params, timeout=120)
        if response.status_code != 429:
            break
        print("Rate limit reached, waiting 60 seconds")
        time.sleep(60)
    response.raise_for_status()
    return response


def fetch_n2ex(start: str, end: str) -> pd.DataFrame:
    """Hourly N2EX prices in GBP/MWh for the GMT days from start to end (both included)."""
    rows = []
    while True:
        sql = (
            f'SELECT "Date", "Delivery Period", "Price" FROM "{N2EX_RESOURCE}" '
            f"WHERE \"Date\" >= '{start}' AND \"Date\" <= '{end}' "
            f'ORDER BY "_id" LIMIT {PAGE} OFFSET {len(rows)}'
        )
        page = get(NESO_URL, {"sql": sql}).json()["result"]["records"]
        rows += page
        if len(page) < PAGE:
            break

    prices = pd.DataFrame(rows, columns=["Date", "Delivery Period", "Price"])
    hour = prices["Delivery Period"].str[:5]
    prices["hour_utc"] = prices["Date"].str[:10] + "T" + hour + ":00"
    prices["price_gbp"] = prices["Price"].astype(float)
    return prices[["hour_utc", "price_gbp"]].drop_duplicates("hour_utc", keep="last")


def fetch_gbp_per_eur(start: str, end: str) -> pd.Series:
    """The ECB's reference rate, GBP per EUR, on the working days from start to end."""
    params = {"startPeriod": start, "endPeriod": end, "format": "csvdata"}
    rates = pd.read_csv(io.StringIO(get(ECB_URL, params).text))
    return rates.set_index("TIME_PERIOD")["OBS_VALUE"].rename("gbp_per_eur")


def to_eur(prices: pd.DataFrame, rates: pd.Series) -> pd.DataFrame:
    """Add the price in EUR/MWh with the latest rate published on or before the day of the hour.

    The ECB publishes no rate on weekends and holidays, so those days use the last working day.
    """
    days = pd.to_datetime(prices["hour_utc"].str[:10])
    known = rates.copy()
    known.index = pd.to_datetime(known.index)
    rate = known.sort_index().reindex(days, method="ffill").to_numpy()
    return prices.assign(gbp_per_eur=rate, price_eur=prices["price_gbp"] / rate)


def fetch_gb_prices(start: str, end: str) -> pd.DataFrame:
    """Hourly British day-ahead prices in GBP and EUR from start to end (both included)."""
    prices = fetch_n2ex(start, end)
    # A week before the start, so the first days have a rate even after a holiday
    first_rate = str((pd.Timestamp(start) - pd.Timedelta(days=7)).date())
    return to_eur(prices, fetch_gbp_per_eur(first_rate, end))
