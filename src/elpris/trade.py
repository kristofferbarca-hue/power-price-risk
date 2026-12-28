"""Trade 1 MW between DK1 and Great Britain over Viking Link: python -m elpris.trade

For every hour of the next day the trader expects the spread GB price minus DK1 price, and bids
the size of that spread for capacity in the direction from the cheap to the expensive area.
The bid wins when it is at least the auction price, and the winner pays the auction price.
With the capacity, the trader buys 1 MW in the cheap area and sells what arrives in the expensive
one, both at the actual day-ahead prices. The trader is assumed too small to move any price.

Two costs come on top of the capacity price, and the bid allows for both:
- Losses: 3.7% of the power is lost on the cable, measured at the sending end.
- CBAM: since 1 January 2026, power imported into the EU from Great Britain pays the EU's carbon
  border adjustment. The carbon price already paid in the UK can be deducted, so the charge is the
  default 0.430 t CO2/MWh for the UK times the gap between the EU and UK carbon prices. Whether the
  UK's Carbon Price Support counts is unsettled, so two levels are tested.

The capacity bids close at 09:50 Danish winter time, before the British auction at 10:50 and the
Nordic auction at 12:00, so neither price is known when the trader bids. As the project has no
British price forecast, the main test assumes the British price is known, which flatters the
strategy. A second test uses yesterday's British price instead.
"""

import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from elpris.backtest import FIGURE_PATH
from elpris.baseline import TEST_END, TEST_START
from elpris.database import DB_PATH, latest, query
from elpris.models import (
    CALENDAR,
    PRICES,
    forecast,
    load_features,
)

MW = 1
VALIDATION_START = "2024-01-01"  # the first whole month of Viking Link auctions
MARGINS = [float(margin) for margin in range(81)]  # EUR/MWh
GAS_COLOR = "#d6336c"  # the same colour as the gas model in elpris.plots
LOSS = 0.037  # Viking Link's loss factor, applied at the receiving end
CBAM_START = "2026-01-01"
CBAM_FACTOR = 0.430  # t CO2 per MWh, the EU's default value for electricity from the UK
EU_CARBON = (
    82.32  # EUR per t CO2, the CBAM certificate price for the third quarter of 2026
)
UK_ETS = 58.15  # GBP per t CO2, the average UK ETS auction price for the third quarter of 2026
GBP_PER_EUR = 0.8561  # the ECB's average rate for the third quarter of 2026
# EUR per MWh imported into DK1. With Carbon Price Support (18 GBP/t) deducted as well, the UK price
# is above the EU price and the charge is zero, which is the same as the test without CBAM.
CBAM_LEVELS = {
    "market": 1.70,  # what capacity prices towards the EU imply, according to KYOS
    "UK ETS deducted": CBAM_FACTOR * (EU_CARBON - UK_ETS / GBP_PER_EUR),  # 6.19
}
DK1_FORECASTS = {
    "perfect": "actual DK1 price (upper limit)",
    "lightgbm_cw": "LightGBM C + Open-Meteo",
    "lightgbm_cw_early": "LightGBM C + Open-Meteo without flow-based limits",
    "lightgbm_gas": "LightGBM C + Open-Meteo + gas and CO2",
    "lightgbm_gas_early": "gas model without flow-based limits",
    "yesterday": "yesterday's DK1 price",
}
TRADING_PATH = DB_PATH.parent / "trading.csv"  # used by elpris.dashboard
BRITISH = {"known": "gb", "yesterday": "gb_yesterday"}
MARGIN_MODELS = [
    "lightgbm_cw",
    "lightgbm_gas",
]  # each gets its own margin on validation


def load_hours(start: str, end: str) -> pd.DataFrame:
    """DK1 and British prices and the auction price of capacity in each direction, per hour."""
    return query(f"""
        SELECT p.hour_utc, p.hour_dk, p.price_eur AS dk1, g.price_eur AS gb,
               up.price_eur AS capacity_to_gb, down.price_eur AS capacity_to_dk1
        FROM prices AS p
        JOIN gb_prices AS g ON g.hour_utc = p.hour_utc
        JOIN viking_auctions AS up ON up.hour_utc = p.hour_utc AND up.direction = 'dk1_to_gb'
        JOIN viking_auctions AS down ON down.hour_utc = p.hour_utc AND down.direction = 'gb_to_dk1'
        WHERE p.area = 'DK1' AND p.hour_dk >= '{start}' AND p.hour_dk < '{end}'
        ORDER BY p.hour_utc
    """)


def dk1_forecasts(start: str, end: str) -> pd.DataFrame:
    """Walk-forward forecasts of the DK1 price, with the same weekly retraining as elpris.models."""
    data = load_features("DK1", required=CALENDAR + PRICES)
    for name in [
        "lightgbm_cw",
        "lightgbm_cw_early",
        "lightgbm_gas",
        "lightgbm_gas_early",
    ]:
        data[name] = forecast(data, name, start, end)
    data["yesterday"] = data["price_1d"]
    forecasts = [name for name in DK1_FORECASTS if name != "perfect"]
    return data[["hour_utc", *forecasts]].dropna()


def cbam_cost(hours: pd.DataFrame, per_mwh: float) -> pd.Series:
    """CBAM in EUR per MWh that arrives in DK1 from Great Britain, from the start of 2026."""
    return (hours["hour_utc"] >= CBAM_START) * per_mwh


def trade(
    hours: pd.DataFrame,
    dk1_forecast: pd.Series,
    gb_forecast: pd.Series,
    loss: float = LOSS,
    cbam: pd.Series | float = 0.0,
    margin: float = 0.0,
) -> pd.DataFrame:
    """The capacity won and the result of each hour.

    The trader compares what 1 MW of capacity is expected to earn in each direction, after
    losses and CBAM, and bids that amount minus a safety margin in the better direction.
    Without a margin, the trader wins most often in the hours where it expects too much, as
    the other bidders expect less. The margin keeps it out of the closest calls.
    """
    arrives = 1 - loss

    def value(dk1: pd.Series, gb: pd.Series) -> tuple[pd.Series, pd.Series]:
        to_gb = arrives * gb - dk1
        to_dk1 = arrives * (dk1 - cbam) - gb
        return to_gb, to_dk1

    expected_to_gb, expected_to_dk1 = value(dk1_forecast, gb_forecast)
    to_gb = expected_to_gb >= expected_to_dk1
    bid = np.where(to_gb, expected_to_gb, expected_to_dk1) - margin
    price = np.where(to_gb, hours["capacity_to_gb"], hours["capacity_to_dk1"])
    won = (bid >= price) & (bid > 0)

    actual_to_gb, actual_to_dk1 = value(hours["dk1"], hours["gb"])
    earned = np.where(to_gb, actual_to_gb, actual_to_dk1)
    return pd.DataFrame(
        {
            "won": won,
            "to_gb": to_gb & won,
            "capacity_cost": np.where(won, price, 0.0) * MW,
            "spread_earned": np.where(won, earned, 0.0) * MW,
        },
        index=hours.index,
    ).assign(result=lambda t: t["spread_earned"] - t["capacity_cost"])


def cumulative(hours: pd.DataFrame, results: pd.DataFrame) -> pd.Series:
    """Result summed over the days so far, in thousand EUR."""
    daily = results["result"].groupby(hours["hour_dk"].str[:10]).sum()
    daily.index = pd.to_datetime(daily.index)
    return daily.cumsum() / 1000


def plot_trading(
    hours: pd.DataFrame,
    margins: dict[str, float],
    path=FIGURE_PATH.parent / "viking_trading.png",
) -> None:
    """Three panels: what the costs take, what the British price is worth, and the safety margin.

    margins holds the margin chosen on the validation period for each DK1 model and British price column.
    """
    cbam = cbam_cost(hours, CBAM_LEVELS["market"])
    panels = [
        (
            "LightGBM C + Open-Meteo, British price known",
            [
                (
                    "No losses or CBAM",
                    "#cab2d6",
                    "-",
                    {"loss": 0.0},
                    "lightgbm_cw",
                    "gb",
                ),
                ("3.7% losses", "#9e7bbf", "-", {}, "lightgbm_cw", "gb"),
                (
                    "Losses, CBAM 1.70",
                    "#6a3d9a",
                    "-",
                    {"cbam": cbam},
                    "lightgbm_cw",
                    "gb",
                ),
                (
                    "Losses, CBAM 6.19",
                    "#3f1d66",
                    "-",
                    {"cbam": cbam_cost(hours, CBAM_LEVELS["UK ETS deducted"])},
                    "lightgbm_cw",
                    "gb",
                ),
            ],
        ),
        (
            "With losses and CBAM 1.70",
            [
                (
                    "Perfect DK1, British known",
                    "#191919",
                    "-",
                    {"cbam": cbam},
                    "dk1",
                    "gb",
                ),
                (
                    "LightGBM, British known",
                    "#6a3d9a",
                    "-",
                    {"cbam": cbam},
                    "lightgbm_cw",
                    "gb",
                ),
                (
                    "LightGBM, British from yesterday",
                    "#6a3d9a",
                    "--",
                    {"cbam": cbam},
                    "lightgbm_cw",
                    "gb_yesterday",
                ),
                (
                    "Gas model, British known",
                    GAS_COLOR,
                    "-",
                    {"cbam": cbam},
                    "lightgbm_gas",
                    "gb",
                ),
                (
                    "Gas model, British from yesterday",
                    GAS_COLOR,
                    "--",
                    {"cbam": cbam},
                    "lightgbm_gas",
                    "gb_yesterday",
                ),
                (
                    "Yesterday's DK1, British known",
                    "#9c9c9c",
                    "-",
                    {"cbam": cbam},
                    "yesterday",
                    "gb",
                ),
            ],
        ),
        (
            "Losses and CBAM 1.70, margin chosen on validation",
            [
                (
                    f"{name}, British {gb_name}, margin {margins[model, gb]:.0f}",
                    color,
                    style,
                    {"cbam": cbam, "margin": margins[model, gb]},
                    model,
                    gb,
                )
                for model, name, color in [
                    ("lightgbm_cw", "LightGBM", "#6a3d9a"),
                    ("lightgbm_gas", "Gas model", GAS_COLOR),
                ]
                for gb, gb_name, style in [
                    ("gb", "known", "-"),
                    ("gb_yesterday", "from yesterday", "--"),
                ]
            ],
        ),
    ]

    figure, axes = plt.subplots(1, 3, figsize=(17, 5.5), layout="constrained")
    for axis, (title, lines) in zip(axes, panels):
        for label, color, style, costs, dk1, gb in lines:
            total = cumulative(hours, trade(hours, hours[dk1], hours[gb], **costs))
            axis.plot(total.index, total, color=color, linestyle=style, linewidth=2)
            axis.annotate(
                f"{label}: {total.iloc[-1]:.0f}k",
                (total.index[-1], total.iloc[-1]),
                xytext=(6, 0),
                textcoords="offset points",
                va="center",
                fontsize=9,
                color="#191919",
            )
        axis.axhline(0, color="#666666", linewidth=0.8)
        axis.axvline(
            pd.Timestamp(CBAM_START), color="#bdbdbd", linewidth=1, linestyle=":"
        )
        axis.text(
            pd.Timestamp(CBAM_START),
            1,
            " CBAM starts",
            transform=axis.get_xaxis_transform(),
            va="top",
            fontsize=8,
            color="#666666",
        )
        axis.grid(axis="y", color="#e5e5e5", linewidth=0.8)
        axis.set_axisbelow(True)
        axis.spines[:].set_visible(False)
        axis.set_title(title, loc="left")
        axis.set_xlim(
            right=total.index[-1] + pd.Timedelta(days=230)
        )  # room for the labels
        quarters = pd.date_range("2025-10-01", total.index[-1], freq="2QS")
        axis.set_xticks(quarters, [day.strftime("%b %Y") for day in quarters])
    axes[0].set_ylabel("Cumulative result, thousand EUR for 1 MW")

    path.parent.mkdir(exist_ok=True)
    figure.savefig(path, dpi=150)
    plt.close(figure)
    print(f"Saved {path.name}")


def results_by_margin(
    hours: pd.DataFrame, dk1: str, gb: str, margins: list[float], **costs
) -> pd.Series:
    """Total result in EUR for each margin."""
    return pd.Series(
        {
            margin: trade(hours, hours[dk1], hours[gb], margin=margin, **costs)[
                "result"
            ].sum()
            for margin in margins
        }
    )


def prepare(start: str, end: str) -> pd.DataFrame:
    """Prices, capacity prices and DK1 forecasts for the hours from start to end."""
    hours = load_hours(start, end).merge(dk1_forecasts(start, end), on="hour_utc")
    hours["perfect"] = hours["dk1"]
    gb = query("SELECT hour_utc, price_gbp, gbp_per_eur FROM gb_prices")
    hours["gb_yesterday"] = yesterday_in_eur(
        hours["hour_utc"], gb.set_index("hour_utc")
    )
    return hours.dropna().reset_index(drop=True)


def yesterday_in_eur(hour_utc: pd.Series, gb: pd.DataFrame) -> pd.Series:
    """The British price 24 hours earlier, converted with the ECB rate of the day before that.

    The ECB publishes its rate around 16:00, after the capacity bids close at 09:50, so the rate
    of the day of yesterday's price is not known yet when the trader bids.
    """
    time = pd.to_datetime(hour_utc)

    def earlier(hours: int) -> pd.Series:
        return (time - pd.Timedelta(hours=hours)).dt.strftime("%Y-%m-%dT%H:00:00")

    return earlier(24).map(gb["price_gbp"]) / earlier(48).map(gb["gbp_per_eur"])


def summary(results: pd.DataFrame) -> dict:
    """Totals in EUR for 1 MW over the period."""
    won = results[results["won"]]
    return {
        "hours won": len(won),
        "to GB": f"{won['to_gb'].mean():.0%}" if len(won) else "-",
        "spread earned": round(won["spread_earned"].sum()),
        "capacity paid": round(won["capacity_cost"].sum()),
        "result": round(won["result"].sum()),
        "per hour won": round(won["result"].mean(), 1) if len(won) else 0,
        "hours with a loss": f"{(won['result'] < 0).mean():.0%}" if len(won) else "-",
    }


def cost_settings(hours: pd.DataFrame) -> dict[str, dict]:
    """Losses and CBAM for each setting in the results, by a short name."""
    settings = {
        "none": {"loss": 0.0, "cbam": 0.0},
        "losses": {"loss": LOSS, "cbam": 0.0},
    }
    for per_mwh in CBAM_LEVELS.values():
        settings[f"cbam {per_mwh:.2f}"] = {
            "loss": LOSS,
            "cbam": cbam_cost(hours, per_mwh),
        }
    return settings


def daily_results(
    hours: pd.DataFrame, chosen: dict[tuple[str, str], float]
) -> pd.DataFrame:
    """Result and hours won per day for every DK1 forecast, British price and cost setting.

    The models in MARGIN_MODELS are also traded with the margin chosen on the validation period.
    """
    day = hours["hour_dk"].str[:10]
    frames = []
    for british, gb_column in BRITISH.items():
        for costs, cost in cost_settings(hours).items():
            runs = [(name, 0.0) for name in DK1_FORECASTS]
            runs += [(model, chosen[model, gb_column]) for model in MARGIN_MODELS]
            for name, margin in runs:
                results = trade(
                    hours, hours[name], hours[gb_column], margin=margin, **cost
                )
                frame = results.groupby(day).agg(
                    result=("result", "sum"), won=("won", "sum")
                )
                frames.append(
                    frame.rename_axis("day")
                    .reset_index()
                    .assign(british=british, costs=costs, forecast=name, margin=margin)
                )
    columns = ["day", "british", "costs", "forecast", "margin", "result", "won"]
    return pd.concat(frames, ignore_index=True)[columns]


if __name__ == "__main__":
    if (latest("viking_auctions", "hour_utc") or "") < TEST_END:
        sys.exit(
            "The trading test needs JAO's auction results for Viking Link, which scripts can no "
            "longer download. The results are in docs/details.md."
        )
    hours = prepare(TEST_START, TEST_END)

    days = hours["hour_dk"].str[:10].nunique()
    print(
        f"{len(hours)} hours on {days} days from {TEST_START} to {TEST_END}, EUR for 1 MW"
    )
    costs = {
        "no losses or CBAM": {"loss": 0.0, "cbam": 0.0},
        "losses, no CBAM": {"loss": LOSS, "cbam": 0.0},
    }
    for level, per_mwh in CBAM_LEVELS.items():
        costs[f"losses and CBAM, {level} ({per_mwh:.2f} EUR/MWh)"] = {
            "loss": LOSS,
            "cbam": cbam_cost(hours, per_mwh),
        }
    for gb_name, gb_column in [
        ("British price known", "gb"),
        ("British price from yesterday", "gb_yesterday"),
    ]:
        for cost_name, cost in costs.items():
            rows = {
                name: summary(trade(hours, hours[column], hours[gb_column], **cost))
                for column, name in DK1_FORECASTS.items()
            }
            print(f"\n{gb_name}, {cost_name}")
            print(pd.DataFrame(rows).T.to_string())

    # Buying capacity towards Britain in every hour, at any price
    always = trade(hours, hours["dk1"] * 0, hours["dk1"] * 0 + np.inf)
    always = always.assign(
        spread_earned=lambda t: (1 - LOSS) * hours["gb"] - hours["dk1"]
    ).assign(result=lambda t: t["spread_earned"] - t["capacity_cost"])
    print("\nAlways DK1 to GB at any price, with losses:", summary(always))

    # The safety margin is chosen on the hours before the test period, with losses only,
    # as CBAM starts in 2026. It is then used unchanged in the test period.
    validation = prepare(VALIDATION_START, TEST_START)
    print(f"\nSafety margin chosen on {VALIDATION_START} to {TEST_START}")
    chosen = {}
    for model in MARGIN_MODELS:
        for gb_name, gb_column in [
            ("British price known", "gb"),
            ("British price from yesterday", "gb_yesterday"),
        ]:
            found = results_by_margin(validation, model, gb_column, MARGINS)
            best = chosen[model, gb_column] = float(found.idxmax())
            print(
                f"\n{DK1_FORECASTS[model]}, {gb_name}: validation result by margin, EUR"
            )
            print(found.iloc[::10].round().to_string())
            print(
                f"Best margin {best:.0f} EUR/MWh: {found.max():.0f} EUR on validation"
            )
            rows = {}
            for cost_name, cost in costs.items():
                for margin in [0.0, best]:
                    results = trade(
                        hours, hours[model], hours[gb_column], margin=margin, **cost
                    )
                    rows[f"{cost_name}, margin {margin:.0f}"] = summary(results)
            print(pd.DataFrame(rows).T.to_string())

    plot_trading(hours, chosen)
    daily_results(hours, chosen).round(1).to_csv(TRADING_PATH, index=False)
    print(f"Saved {TRADING_PATH.name}")
