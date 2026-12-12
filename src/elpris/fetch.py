"""Fetch public data from Energi Data Service."""

import time

import pandas as pd
import requests

BASE_URL = "https://api.energidataservice.dk/dataset"


def fetch_dataset(name: str, start: str, end: str, attempts: int = 3) -> pd.DataFrame:
    """Fetch one dataset from start (included) to end (excluded), as YYYY-MM-DD."""
    for _ in range(attempts):
        response = requests.get(
            f"{BASE_URL}/{name}",
            params={"start": start, "end": end, "limit": 0},
            timeout=60,
        )
        if response.status_code != 429:
            break
        wait = int(response.headers.get("Retry-After", 60)) + 1
        print(f"Rate limit reached for {name}, waiting {wait} seconds")
        time.sleep(wait)

    response.raise_for_status()
    return pd.DataFrame(response.json()["records"])
