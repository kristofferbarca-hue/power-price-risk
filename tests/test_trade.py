"""Test the Viking Link auction data and the trading rule on numbers where we know the answer."""

import pandas as pd
import pytest

from elpris.trade import cbam_cost, summary, trade, yesterday_in_eur
from elpris.viking import auction_rows


def test_products_are_the_hours_of_the_danish_day_in_order():
    # The day the clocks go back: the Danish day starts at 22 UTC and has 25 hours
    auction = {
        "corridorCode": "VKL-D1-GB",
        "marketPeriodStart": "2026-10-24T22:00:00.000+00:00",
        "results": [
            {
                "productIdentification": f"B{number:02d}-------",
                "offeredCapacity": 1400,
                "requestedCapacity": 5000,
                "allocatedCapacity": 1400,
                "auctionPrice": float(number),
            }
            for number in [25, 1, 4]  # JAO does not sort them
        ],
    }

    rows = pd.DataFrame(auction_rows(auction)).set_index("price_eur")["hour_utc"]

    assert rows[1.0] == "2026-10-24T22:00:00"
    assert rows[4.0] == "2026-10-25T01:00:00"
    assert rows[25.0] == "2026-10-25T22:00:00"


def test_bid_wins_when_the_expected_spread_covers_the_capacity_price():
    hours = pd.DataFrame(
        {
            "dk1": [50.0, 50.0, 80.0],
            "gb": [70.0, 70.0, 60.0],
            "capacity_to_gb": [5.0, 12.0, 30.0],
            "capacity_to_dk1": [0.0, 0.0, 3.0],
        }
    )
    # Expected spreads: +10 (wins at 5), +10 (loses at 12), -15 towards DK1 (wins at 3)
    dk1_forecast = pd.Series([60.0, 60.0, 75.0])
    gb_forecast = pd.Series([70.0, 70.0, 60.0])

    results = trade(hours, dk1_forecast, gb_forecast, loss=0.0)

    assert results["won"].tolist() == [True, False, True]
    # Hour 1: buy in DK1 at 50, sell in GB at 70, pay 5. Hour 3: buy in GB at 60, sell in DK1 at 80, pay 3.
    assert results["result"].tolist() == [15.0, 0.0, 17.0]
    assert summary(results)["result"] == 32


def test_losses_and_cbam_lower_the_bid_and_the_result():
    hours = pd.DataFrame(
        {
            "hour_utc": ["2025-12-31T23:00:00", "2026-01-01T00:00:00"],
            "dk1": [100.0, 100.0],
            "gb": [50.0, 50.0],
            "capacity_to_gb": [0.0, 0.0],
            "capacity_to_dk1": [10.0, 10.0],
        }
    )
    cbam = cbam_cost(hours, per_mwh=20.0)
    assert cbam.tolist() == [0.0, 20.0]  # CBAM only from 2026

    results = trade(hours, hours["dk1"], hours["gb"], loss=0.1, cbam=cbam)

    # Buy 1 MW in GB at 50, sell the 0.9 MW that arrives in DK1 at 100, pay 10 for capacity.
    # From 2026, the 0.9 MW imported into the EU also pays 20 EUR/MWh in CBAM.
    assert results["result"].tolist() == pytest.approx([30.0, 12.0])


def test_no_bid_when_losses_eat_the_spread():
    hours = pd.DataFrame(
        {
            "dk1": [100.0],
            "gb": [102.0],
            "capacity_to_gb": [0.0],
            "capacity_to_dk1": [0.0],
        }
    )
    # Sending 1 MW to GB delivers 0.963 MW worth 98.2, less than the 100 it cost in DK1
    assert not trade(hours, hours["dk1"], hours["gb"])["won"].iloc[0]


def test_margin_keeps_the_trader_out_of_close_calls():
    hours = pd.DataFrame(
        {"dk1": [50.0], "gb": [60.0], "capacity_to_gb": [8.0], "capacity_to_dk1": [0.0]}
    )
    # Expected 10 EUR/MWh towards GB. It wins at 8 without a margin, but not with a margin of 5.
    assert trade(hours, hours["dk1"], hours["gb"], loss=0.0)["won"].iloc[0]
    assert not trade(hours, hours["dk1"], hours["gb"], loss=0.0, margin=5.0)[
        "won"
    ].iloc[0]


def test_yesterday_uses_the_exchange_rate_known_before_the_bids():
    gb = pd.DataFrame(
        {"price_gbp": [100.0, 90.0], "gbp_per_eur": [0.80, 0.90]},
        index=["2026-11-01T10:00:00", "2026-11-02T10:00:00"],
    )

    price = yesterday_in_eur(pd.Series(["2026-11-03T10:00:00"]), gb)

    # Yesterday's price in GBP, with the rate of the day before, as yesterday's rate comes at 16:00
    assert price.tolist() == pytest.approx([90.0 / 0.80])
