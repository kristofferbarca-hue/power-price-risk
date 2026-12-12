"""Test that the EEX reports become one CO2 price per day."""

import io

import pandas as pd

from elpris.fuels import read_co2_report


def test_co2_report_keeps_successful_eu_auctions():
    rows = pd.DataFrame(
        {
            "Date": ["2026-01-08", "2026-01-08", "2026-01-07", "2026-01-06"],
            "Contract": ["T3PA", "EAA3", "T3PA", "T3PA"],
            "Auction Price €/tCO2": [85.0, 99.0, 86.0, None],
        }
    )
    file = io.BytesIO()
    # The reports have five rows of titles above the column names
    rows.to_excel(file, startrow=5, index=False)

    co2 = read_co2_report(file.getvalue())

    assert co2["day"].tolist() == ["2026-01-07", "2026-01-08"]
    assert co2["co2_eur"].tolist() == [86.0, 85.0]
