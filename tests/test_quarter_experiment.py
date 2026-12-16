"""Test how the experiment turns hours into quarter-hours."""

import numpy as np
import pandas as pd

from elpris.models import OPEN_METEO
from elpris.quarter_experiment import expand_to_quarters


def test_quarters_get_the_quarter_price_where_it_exists_and_keep_the_hourly_weather():
    hours = pd.DataFrame(
        {
            "hour_utc": [
                "2025-10-01T10:00:00",
                "2025-10-01T11:00:00",
                "2025-10-01T12:00:00",
            ],
            "hour_dk": [
                "2025-10-01T12:00:00",
                "2025-10-01T13:00:00",
                "2025-10-01T14:00:00",
            ],
            "area": "DK1",
            "price_eur": [100.0, 100.0, 100.0],
            "price_1d": [80.0, 80.0, 80.0],
        }
    )
    for number, column in enumerate(OPEN_METEO):
        hours[column] = [1.0, 2.0, 4.0 + number]
    quarter_prices = pd.DataFrame(
        {
            "time_utc": ["2025-10-01T11:15:00", "2025-09-30T11:15:00"],
            "area": "DK1",
            "price_eur": [130.0, 60.0],
        }
    )

    data = expand_to_quarters(hours, quarter_prices)

    assert len(data) == 12
    row = data[data["time_utc"] == "2025-10-01T11:15:00"].iloc[0]
    assert row["price_eur"] == 130.0  # the quarter price
    assert row["price_1d_q"] == 60.0  # the same quarter yesterday
    other = data[data["time_utc"] == "2025-10-01T10:15:00"].iloc[0]
    assert other["price_eur"] == 100.0 and other["price_1d_q"] == 80.0
    weather = data.groupby("hour_utc")[OPEN_METEO].mean()
    assert np.allclose(weather.to_numpy(), hours[OPEN_METEO].to_numpy())
