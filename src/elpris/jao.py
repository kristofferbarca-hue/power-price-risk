"""Download flow-based data for the Nordic region from JAO's publication tool."""

import time

import pandas as pd
import requests

URL = "https://publicationtool.jao.eu/nordic/api/data/"
GO_LIVE = "2024-10-30"  # first delivery day with Nordic flow-based market coupling
MAX_DAYS = 2  # the API refuses longer periods


def fetch_max_net_pos(start: str, end: str, pause: float = 0.5, attempts: int = 3) -> pd.DataFrame:
    """Return the largest import (min) and export (max) of each area, per time step.

    The values are published around 09:30 the day before delivery, before the auction.
    """
    parts = []
    for first in pd.date_range(start, end, freq=f"{MAX_DAYS}D", inclusive="left"):
        last = min(first + pd.Timedelta(days=MAX_DAYS), pd.Timestamp(end))
        params = {"FromUtc": f"{first:%Y-%m-%d}T00:00:00Z", "ToUtc": f"{last:%Y-%m-%d}T00:00:00Z"}
        for attempt in range(1, attempts + 1):
            response = requests.get(URL + "maxNetPos", params=params, timeout=120)
            if response.ok or attempt == attempts:
                break
            time.sleep(10 * attempt)
        response.raise_for_status()
        parts.append(pd.DataFrame(response.json()["data"]))
        time.sleep(pause)
    return pd.concat(parts, ignore_index=True)
