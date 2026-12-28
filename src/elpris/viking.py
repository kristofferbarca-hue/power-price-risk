"""Results of the daily capacity auctions on Viking Link, the cable between DK1 and Great Britain.

Since Brexit, Great Britain is not part of the coupled European day-ahead market, so the capacity on
the cable is sold in an explicit auction run by JAO. Bids close at 09:50 Danish winter time the day
before delivery, before both the British and the Nordic day-ahead auctions. Every winning bid pays
the auction price of the hour in EUR/MWh.

The data comes from the public auction results on JAO's website.
"""

import time

import pandas as pd
import requests

URL = "https://www.jao.eu/api/v1/auction/calls/getauctions"
CORRIDORS = {"VKL-D1-GB": "dk1_to_gb", "VKL-GB-D1": "gb_to_dk1"}
START = "2023-12-28"  # first daily auction
CHUNK_DAYS = 31


def post(params: dict, attempts: int = 3) -> list:
    """Ask JAO for the auctions in params. An empty period gives an empty list."""
    for _ in range(attempts):
        response = requests.post(URL, json=params, timeout=120)
        if response.status_code != 429:
            break
        print("Rate limit reached for JAO, waiting 60 seconds")
        time.sleep(60)
    if response.status_code == 403:
        response.raise_for_status()  # JAO turned the request away, with a page that is not JSON
    answer = response.json()
    if isinstance(answer, list):
        return answer
    if "No Data found" in str(answer):
        return []
    response.raise_for_status()
    raise ValueError(f"Unexpected answer from JAO: {str(answer)[:200]}")


def auction_rows(auction: dict) -> list[dict]:
    """One row per hour of a daily auction.

    The products B01, B02, ... are the hours of the Danish day in order, so a day has 23, 24
    or 25 of them. The UTC hour is the start of the day plus the number of the product minus one.
    """
    start = pd.Timestamp(auction["marketPeriodStart"]).tz_convert("UTC")
    rows = []
    for result in auction["results"]:
        number = int(result["productIdentification"][1:3])
        rows.append(
            {
                "hour_utc": (start + pd.Timedelta(hours=number - 1)).strftime(
                    "%Y-%m-%dT%H:00:00"
                ),
                "direction": CORRIDORS[auction["corridorCode"]],
                "offered_mw": result["offeredCapacity"],
                "requested_mw": result["requestedCapacity"],
                "allocated_mw": result["allocatedCapacity"],
                "price_eur": result["auctionPrice"],
            }
        )
    return rows


def fetch_viking(start: str, end: str) -> pd.DataFrame:
    """Hourly auction results in both directions for the delivery days from start to end (both included)."""
    rows = []
    for corridor in CORRIDORS:
        first = pd.Timestamp(start)
        while first <= pd.Timestamp(end):
            last = min(first + pd.Timedelta(days=CHUNK_DAYS - 1), pd.Timestamp(end))
            # JAO returns the delivery days after fromdate up to and including todate
            params = {
                "corridor": corridor,
                "fromdate": str((first - pd.Timedelta(days=1)).date()),
                "todate": str(last.date()),
                "horizon": "Daily",
            }
            for auction in post(params):
                if not auction["cancelled"]:
                    rows += auction_rows(auction)
            first = last + pd.Timedelta(days=1)
    columns = [
        "hour_utc",
        "direction",
        "offered_mw",
        "requested_mw",
        "allocated_mw",
        "price_eur",
    ]
    return pd.DataFrame(rows, columns=columns).drop_duplicates(
        ["hour_utc", "direction"], keep="last"
    )
