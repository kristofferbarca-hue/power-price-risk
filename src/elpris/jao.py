"""Download flow-based data for the Nordic region from JAO's publication tool."""

import json
import time
from datetime import date, timedelta
from pathlib import Path

import pandas as pd
import requests

from elpris.database import DB_PATH

URL = "https://publicationtool.jao.eu/nordic/api/data/"
GO_LIVE = "2024-10-30"  # first delivery day with Nordic flow-based market coupling
MAX_DAYS = 2  # the API refuses longer periods
DOMAIN_DIR = DB_PATH.parent / "domain"  # one compressed file per day
OVERLAP_DAYS = 2  # download the last days again, in case they were corrected


def get(endpoint: str, params: dict, attempts: int = 3) -> list[dict]:
    """Return the rows from one request, and try again a few times if it fails."""
    for attempt in range(1, attempts + 1):
        response = requests.get(URL + endpoint, params=params, timeout=300)
        if response.ok or attempt == attempts:
            break
        time.sleep(10 * attempt)
    response.raise_for_status()
    return response.json()["data"]


def fetch_max_net_pos(start: str, end: str, pause: float = 0.5) -> pd.DataFrame:
    """Return the largest import (min) and export (max) of each area, per time step.

    The values are published around 09:30 the day before delivery, before the auction.
    """
    parts = []
    for first in pd.date_range(start, end, freq=f"{MAX_DAYS}D", inclusive="left"):
        last = min(first + pd.Timedelta(days=MAX_DAYS), pd.Timestamp(end))
        params = {
            "FromUtc": f"{first:%Y-%m-%d}T00:00:00Z",
            "ToUtc": f"{last:%Y-%m-%d}T00:00:00Z",
        }
        parts.append(pd.DataFrame(get("maxNetPos", params)))
        time.sleep(pause)
    return pd.concat(parts, ignore_index=True)


def fetch_domain(day: str) -> pd.DataFrame:
    """RAM and PTDFs of the constraints that shape the flow-based domain, for one UTC day.

    Only non-redundant constraints are kept. The others can never limit trade.
    """
    first = date.fromisoformat(day)
    params = {
        "FromUtc": f"{first}T00:00:00Z",
        "ToUtc": f"{first + timedelta(days=1)}T00:00:00Z",
        "Filter": json.dumps({"NonRedundant": True}),
        "Take": 100000,
    }
    rows = pd.DataFrame(get("finalComputation", params))
    ptdfs = [column for column in rows.columns if column.startswith("ptdf_")]
    return rows[["dateTimeUtc", "ram", *ptdfs]]


def update_domain(
    start: str, end: str, folder: Path = DOMAIN_DIR, pause: float = 0.5
) -> None:
    """Download the days that are missing, and the last days again."""
    folder.mkdir(exist_ok=True)
    recent = str(date.fromisoformat(end) - timedelta(days=OVERLAP_DAYS + 1))
    for day in pd.date_range(start, end, inclusive="left").strftime("%Y-%m-%d"):
        path = folder / f"{day}.csv.gz"
        if path.exists() and day < recent:
            continue
        fetch_domain(day).to_csv(path, index=False, float_format="%.5g")
        time.sleep(pause)
