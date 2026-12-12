"""Weather forecasts made two days ahead, from Open-Meteo's archive of earlier model runs.

A value for an hour is the forecast made 48 hours before it. For the last hour of the delivery day
that is 22:00 UTC two days before, so the forecast is published hours before the auction at 12:00.
Data from Open-Meteo (open-meteo.com), licensed under CC BY 4.0.
"""

import time

import pandas as pd
import requests

URL = "https://previous-runs-api.open-meteo.com/v1/forecast"
START = "2024-03-08"  # the archive starts on 7 March 2024
LEAD = "previous_day2"
VARIABLES = {
    "wind": "wind_speed_100m",
    "solar": "shortwave_radiation",
    "temp": "temperature_2m",
}

# Columns are named after the variable and the place, for example wind_horns_rev
POINTS = {
    "wind": {
        "horns_rev": (55.53, 7.90),
        "anholt": (56.60, 11.21),
        "kriegers_flak": (55.03, 12.92),
        "west_jutland": (56.30, 8.40),
        "north_jutland": (57.20, 9.70),
        "lolland": (54.75, 11.40),
        "schleswig": (54.40, 9.50),
        "german_bight": (54.20, 6.50),
        "lower_saxony": (52.80, 8.00),
        "brandenburg": (52.50, 13.00),
        "south_sweden": (56.50, 13.50),
    },
    "solar": {
        "jutland": (56.00, 9.30),
        "zealand": (55.50, 11.80),
        "central_germany": (51.00, 10.00),
        "south_germany": (48.70, 9.20),
    },
    "temp": {
        "copenhagen": (55.68, 12.57),
        "aarhus": (56.15, 10.20),
        "berlin": (52.50, 13.40),
        "frankfurt": (50.10, 8.70),
    },
}


def fetch_weather(
    start: str, end: str, points: dict = POINTS, attempts: int = 3
) -> pd.DataFrame:
    """Fetch the forecasts from start to end (both included), one column per variable and place."""
    columns = {}
    for kind, places in points.items():
        name = f"{VARIABLES[kind]}_{LEAD}"
        params = {
            "latitude": ",".join(str(lat) for lat, _ in places.values()),
            "longitude": ",".join(str(lon) for _, lon in places.values()),
            "hourly": name,
            "models": "best_match",
            "start_date": start,
            "end_date": end,
            "timezone": "UTC",
            "wind_speed_unit": "ms",
        }
        for _ in range(attempts):
            response = requests.get(URL, params=params, timeout=120)
            if response.status_code != 429:
                break
            print("Rate limit reached for Open-Meteo, waiting 60 seconds")
            time.sleep(60)
        response.raise_for_status()

        result = response.json()
        locations = result if isinstance(result, list) else [result]
        for place, location in zip(places, locations, strict=True):
            hourly = location["hourly"]
            index = pd.to_datetime(hourly["time"]).strftime("%Y-%m-%dT%H:00:00")
            columns[f"{kind}_{place}"] = pd.Series(hourly[name], index=index)

    data = pd.DataFrame(columns).dropna(how="all")
    return data.rename_axis("hour_utc").reset_index()


def weather_columns(points: dict = POINTS) -> list[str]:
    """The feature names, in the same order as fetch_weather."""
    return [f"{kind}_{place}" for kind, places in points.items() for place in places]
