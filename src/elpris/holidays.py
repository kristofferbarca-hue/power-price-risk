"""Public holidays in Denmark and Germany, when demand and prices behave like on a Sunday."""

from datetime import date, timedelta

import pandas as pd
from dateutil.easter import easter

HOLIDAYS = ["holiday_dk", "holiday_de", "holiday_dk_1d"]


def danish_holidays(year: int) -> set[date]:
    """Danish public holidays plus Christmas Eve and New Year's Eve, when most people are off.

    Constitution Day is left out, as many only have half the day off.
    """
    easter_day = easter(year)
    days = {
        date(year, 1, 1),
        date(year, 12, 24),
        date(year, 12, 25),
        date(year, 12, 26),
        date(year, 12, 31),
    }
    # Maundy Thursday, Good Friday, Easter, Easter Monday, Ascension, Whitsun, Whit Monday
    days |= {easter_day + timedelta(days=n) for n in [-3, -2, 0, 1, 39, 49, 50]}
    if year < 2024:
        days.add(
            easter_day + timedelta(days=26)
        )  # Great Prayer Day, abolished from 2024
    return days


def german_holidays(year: int) -> set[date]:
    """Holidays in all German states."""
    easter_day = easter(year)
    days = {
        date(year, 1, 1),
        date(year, 5, 1),
        date(year, 10, 3),
        date(year, 12, 25),
        date(year, 12, 26),
    }
    # Good Friday, Easter Monday, Ascension, Whit Monday
    days |= {easter_day + timedelta(days=n) for n in [-2, 1, 39, 50]}
    return days


def add_holidays(data: pd.DataFrame) -> pd.DataFrame:
    """Add whether the delivery day, and the day before it, is a holiday.

    Holidays are known years ahead, so they can be used without data from the future.
    """
    day = pd.to_datetime(data["hour_dk"].str[:10])
    years = range(day.dt.year.min() - 1, day.dt.year.max() + 1)
    denmark = pd.to_datetime(sorted(set().union(*(danish_holidays(y) for y in years))))
    germany = pd.to_datetime(sorted(set().union(*(german_holidays(y) for y in years))))

    data = data.copy()
    data["holiday_dk"] = day.isin(denmark).astype(int)
    data["holiday_de"] = day.isin(germany).astype(int)
    data["holiday_dk_1d"] = (day - pd.Timedelta(days=1)).isin(denmark).astype(int)
    return data
