"""Fetch public data from Energi Data Service."""

import pandas as pd
import requests

BASE_URL = "https://api.energidataservice.dk/dataset"


def fetch_dataset(name: str, start: str, end: str) -> pd.DataFrame:
    """Fetch one dataset from start (included) to end (excluded), as YYYY-MM-DD."""
    response = requests.get(
        f"{BASE_URL}/{name}",
        params={"start": start, "end": end, "limit": 0},
        timeout=60,
    )
    response.raise_for_status()
    return pd.DataFrame(response.json()["records"])


if __name__ == "__main__":
    prices = fetch_dataset("DayAheadPrices", "2026-12-01", "2026-12-08")
    dk1 = prices[prices["PriceArea"] == "DK1"]
    print(dk1.head())
    print(f"{len(dk1)} rows for DK1")