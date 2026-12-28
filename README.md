# Forecasting Danish power prices

How well can tomorrow's Danish power prices be forecast before the day-ahead auction closes at 12:00, and what does a
wrong forecast cost?

This project forecasts hourly day-ahead prices in DK1 and DK2 with machine learning, measures the risk of a 10 MW
position, and tests whether the forecasts can earn money on the Viking Link cable to Great Britain. It uses only
public data, and all results come from a 14-month backtest on days the models had not seen.

![Actual price and forecasts in DK1 in a week of November 2026](figures/forecast_week.png)

*The most volatile week of November 2026. The best model (red) follows the price level, but misses the highest spikes.*

## Results

**The best model's error is 41% lower than using yesterday's price.** Mean absolute error in EUR/MWh, October 2025 to
November 2026:

| Forecast | DK1 | DK2 |
|---|---|---|
| Yesterday's price (baseline) | 32.7 | 34.8 |
| Ridge regression: calendar and recent prices | 29.4 | 31.4 |
| LightGBM: + prices in neighbouring areas and flow-based grid limits | 27.6 | 29.0 |
| LightGBM: + weather forecasts for Denmark, Germany and Sweden | 20.0 | 21.4 |
| **LightGBM: + gas and CO2 prices** | **19.1** | **20.4** |

- **Weather matters most.** Wind in Northern Germany is as important for DK1 as wind in Western Denmark.
- **Gas sets the price level.** The best model forecasts the price relative to the cost of running a gas plant. That
  kept it on track when gas prices almost tripled in the autumn of 2026.
- **Risk has to follow volatility.** A plain Value at Risk based on the last 365 days mostly fails its backtest. Scaled
  to recent volatility, it passes at 95%. At 99% the result is borderline, as only about four days test it.
- **Selling at a fixed price is riskier than buying.** Price spikes go up, so the seller's 99% VaR is 65-75% higher
  than the buyer's.
- **A good forecast is not enough to trade Viking Link.** Capacity costs, cable losses and the EU's carbon border
  charge take the profit, even when the British price is assumed known. Bidding more carefully gives a small profit,
  but all of it comes from one month.

## Method

- **No information from the future.** Every input is checked against the time it was published, and automated tests
  guard against data leakage.
- **Walk-forward test.** The models are retrained every week on past data only and forecast the next seven days.
  Settings were chosen on data from before the test period.
- **Risk.** Value at Risk and Expected Shortfall for buyers and sellers, with VaR tested by the Kupiec test.
- **Trading.** Hourly bids for Viking Link capacity against actual auction prices, including losses and carbon costs.

**Data:** Energinet, JAO, Open-Meteo, Trading Hub Europe, EEX, NESO and the ECB.
**Tools:** Python (pandas, scikit-learn, LightGBM), SQL (SQLite) and pytest.

## Limitations

The models do not know about demand forecasts or power plant outages, and they forecast too low when prices spike. The
gas model has only been tested through one large rise in gas prices. All results are backtests, not live trading.

All tables, model choices and things that did not work are in **[the details](docs/details.md)**.

## Run it

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kristofferbarca-hue/power-price-risk/blob/main/notebooks/run_project.ipynb)

The notebook runs the project step by step in about 25 minutes. The trading test is skipped in a new copy, because JAO
stopped scripts from downloading the Viking Link auction results in December 2026. On your own computer, with
[conda](https://docs.conda.io):

```bash
conda env create -f environment.yml
conda activate elpris
python -m elpris.build      # download the data, about 10 minutes
pytest                      # run the tests
python -m elpris.models     # train the models and compare the forecasts
```

| Folder | Content |
|---|---|
| `src/elpris/` | Data download, models, risk, trading and an interactive dashboard |
| `sql/` | Tables for the models and checks of the data |
| `tests/` | Tests of the data, models, risk measures and trading |
| `notebooks/` | The project step by step |
| `docs/` | Full results and method |

Built with Claude Code as a coding assistant.
