"""Daily prices of gas and CO2 allowances, the fuel costs that often set the price in DK1.

Gas: the gas day index of Trading Hub Europe (THE), the German market area, in EUR/MWh, from the
table of final balancing prices on THE's website. A gas day runs from 06:00 to 06:00.

CO2: the clearing price of the EU ETS auctions on EEX, in EUR per tonne. EEX publishes one Excel
report per year. The auctions are held at 11:00 on most working days.

The features use the gas day and the auctions that ended two days before the delivery day, so the
prices were known before the bids on Viking Link at 09:50 and the auction at 12:00 the day before.
"""

import io
from datetime import date

import pandas as pd
import requests

GAS_URL = "https://api.tradinghub.eu/api/website/evoq/GetAusgleichsenergieFinalTabelle"
GAS_PRELIMINARY_URL = (
    "https://api.tradinghub.eu/api/website/evoq/GetAusgleichsenergieVorlaeufigTabelle"
)
CO2_URL = (
    "https://public.eex-group.com/eex/eua-auction-report/"
    "emission-spot-primary-market-auction-report-{year}-data.xlsx"
)
HEADERS = {"User-Agent": "elpris-risiko (research project)"}
START = (
    "2022-10-01"  # a few months before the prices start, so the first days have a value
)


def fetch_gas(start: str, end: str) -> pd.DataFrame:
    """THE's gas day index in EUR/MWh for the gas days from start to end (both included)."""
    params = {"DatumStart": start, "DatumEnde": end}
    response = requests.get(GAS_URL, params=params, headers=HEADERS, timeout=120)
    response.raise_for_status()
    gas = pd.DataFrame(response.json(), columns=["gastag", "gastagesindex"])
    gas = gas.dropna(subset=["gastagesindex"])
    return pd.DataFrame(
        {"day": gas["gastag"].str[:10], "gas_eur": gas["gastagesindex"].astype(float)}
    ).drop_duplicates("day", keep="last")


def fetch_gas_preliminary() -> pd.DataFrame:
    """THE's preliminary table as it is now: the gas index of the gas days D-1 to D+1, updated hourly."""
    response = requests.get(GAS_PRELIMINARY_URL, headers=HEADERS, timeout=120)
    response.raise_for_status()
    return pd.DataFrame(
        response.json(), columns=["gastag", "gastagesindex", "letzteAktualisierung"]
    )


def read_co2_report(content: bytes) -> pd.DataFrame:
    """The successful EU auctions (contract T3PA) of one EEX report, one row per day."""
    report = pd.read_excel(io.BytesIO(content), header=5)
    report = report[report["Contract"] == "T3PA"].dropna(
        subset=["Auction Price €/tCO2"]
    )
    co2 = pd.DataFrame(
        {
            "day": pd.to_datetime(report["Date"]).dt.strftime("%Y-%m-%d"),
            "co2_eur": report["Auction Price €/tCO2"].astype(float),
        }
    )
    return co2.groupby("day", as_index=False)["co2_eur"].mean()


def fetch_co2(start: str, end: str) -> pd.DataFrame:
    """EU ETS auction prices in EUR/t from start to end (both included)."""
    reports = []
    for year in range(int(start[:4]), int(end[:4]) + 1):
        response = requests.get(CO2_URL.format(year=year), headers=HEADERS, timeout=120)
        if response.status_code == 404 and year == date.today().year:
            continue  # the report for a new year appears after its first auction
        response.raise_for_status()
        reports.append(read_co2_report(response.content))
    co2 = pd.concat(reports, ignore_index=True)
    return co2[(co2["day"] >= start) & (co2["day"] <= end)]
