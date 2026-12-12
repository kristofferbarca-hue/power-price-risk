"""Test the British prices without calling NESO or the ECB."""

import pandas as pd
import pytest

from elpris import gb


def test_weekend_uses_the_rate_of_friday():
    prices = pd.DataFrame(
        {
            "hour_utc": [
                "2026-12-11T10:00:00",
                "2026-12-12T10:00:00",
            ],  # Friday, Saturday
            "price_gbp": [80.0, 80.0],
        }
    )
    rates = pd.Series({"2026-12-10": 0.80, "2026-12-11": 0.85})

    result = gb.to_eur(prices, rates)

    assert result["gbp_per_eur"].tolist() == [0.85, 0.85]
    assert result["price_eur"].tolist() == pytest.approx([80 / 0.85, 80 / 0.85])


def test_neso_rows_become_hours_in_utc(monkeypatch):
    records = [
        {"Date": "2026-10-25", "Delivery Period": "00:00 - 01:00", "Price": 90.5},
        {"Date": "2026-10-25", "Delivery Period": "23:00 - 00:00", "Price": 70},
    ]

    class FakeResponse:
        def json(self):
            return {"result": {"records": records}}

    monkeypatch.setattr(gb, "get", lambda url, params: FakeResponse())
    prices = gb.fetch_n2ex("2026-10-25", "2026-10-25")

    # GMT all year, so the day the clocks go back still starts at 00 UTC
    assert prices["hour_utc"].tolist() == ["2026-10-25T00:00:00", "2026-10-25T23:00:00"]
    assert prices["price_gbp"].tolist() == [90.5, 70.0]
