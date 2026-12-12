# Danish day-ahead power prices: forecasting and risk

How well can tomorrow's Danish power prices be forecast before the auction closes at 12:00,
and how much can a position lose when the forecast is wrong?

This project forecasts hourly day-ahead prices for Western and Eastern Denmark (DK1 and DK2).
The forecast errors are then used to measure the risk of a 10 MW position with Value at Risk (VaR)
and Expected Shortfall (ES).

**Main results, October 2025 to November 2026**

- Using only prices and the calendar, Ridge regression has a 10% lower error than yesterday's price in both areas.
- Adding yesterday's prices in Denmark's neighbouring areas lowers the error by another 2-4%.
- Adding JAO's flow-based limits for the next day gives the best model that could have been traded on:
  LightGBM C is 16% better than yesterday's price in DK1.
- With wind and solar forecasts, the error of LightGBM is 27% lower, but those forecasts are published after the auction.
- VaR based on the forecast errors passes a Kupiec test at both 95% and 99%. A simple historical simulation fails at 99%.

![Daily results and the 95% VaR limit](figures/var_backtest.png)

## Data

All data is public. Prices and forecasts come from Energinet's [Energi Data Service](https://www.energidataservice.dk),
and flow-based limits from [JAO's publication tool](https://publicationtool.jao.eu/nordic).

| Dataset | Used for |
|---|---|
| `Elspotprices` | Hourly prices until 30 September 2025 |
| `DayAheadPrices` | Quarter-hourly prices from 1 October 2025, averaged to hours |
| `Forecasts_Hour` | Day-ahead forecasts of wind and solar power |
| JAO `maxNetPos` | The largest import and export of each Nordic area and HVDC link under flow-based market coupling, from 30 October 2024 |

The data starts on 1 January 2023 and is stored in SQLite. SQL combines it into one table with one row per hour and area.

## Method

**Models.** Ridge regression and LightGBM are each tested in three versions:

- **Model A** uses the calendar and prices that are known before the auction. The risk measures are based on Ridge A.
- **Model N** adds yesterday's prices in the same hour in DK1, DK2, Germany, NO2, SE3 and SE4.
  Congestion on the borders moves Danish prices, and these prices are known before the auction.
  Ridge N also knows whether the day, or the day before, is a holiday in Denmark or Germany.
- **Model C** adds JAO's flow-based limits for the delivery day: the largest import and export of DK1, DK2, NO2, SE3,
  SE4 and the HVDC links from Denmark. They are published around 09:30, before the auction, and describe where the grid
  will limit trade tomorrow. Only LightGBM is used, because it can handle the missing values before 30 October 2024
  and still learn from 2023 and 2024.
- **Model CB** is model C plus the weather forecasts. It is the most accurate model, but like model B it could not
  have been traded on.
- **Model B** also uses Energinet's day-ahead forecasts of wind and solar power. They are published at 18:00, six hours
  after the auction closes, so nobody could have traded on model B. It shows roughly what good weather data is worth.

The baseline is the price in the same hour yesterday.

**Walk-forward test.** The models are trained again every week on all earlier days and then forecast the next seven days.
The test period is 426 days. Settings were chosen on January to September 2025, before the test period.

**Risk.** The position buys 10 MW for every hour of the day in DK1 at the Ridge A forecast and sells at the spot price.
VaR for each day is a quantile of the losses on the 365 days before it. The comparison is a simple historical simulation,
which uses daily price changes instead of forecast errors. A Kupiec test checks whether the number of days
with a loss above VaR fits the chosen level.

## Results

### Forecasts

Mean absolute error in EUR/MWh, on the same hours for every model:

| Model | Known before the auction | DK1 | DK2 |
|---|---|---|---|
| Yesterday's price | Yes | 32.7 | 34.8 |
| Ridge A | Yes | 29.4 | 31.4 |
| LightGBM A | Yes | 29.5 | 31.2 |
| Ridge N | Yes | 28.1 | 30.2 |
| LightGBM N | Yes | 28.9 | 30.5 |
| LightGBM C | Yes | 27.6 | 29.0 |
| LightGBM C + weather | No | 23.3 | 24.4 |
| Ridge B | No | 27.0 | 29.4 |
| LightGBM B | No | 24.0 | 25.4 |

The neighbouring prices help a little. On the validation period they only helped LightGBM,
so the larger gain for Ridge in the test period should be read with care.
They describe where the borders were congested yesterday, not where they will be tomorrow.
Holidays lower the error of Ridge N on holidays and the days after them, from 26.7 to 25.1 in DK1 and from 28.4 to 25.6
in DK2. There are only 18 such days in the test period, so the total error hardly changes. LightGBM did not gain
from holidays on the validation period, as it finds them from yesterday's low prices. Longer price averages and
forecasting the change from yesterday's average did not help either model.
The flow-based limits for the next day lower the error of LightGBM by another 4-5%. On the validation period, where
model C was chosen, the gain was smaller: 0.5% in DK1 and 3% in DK2. The limits only show how far each area can trade on its own, not how
the areas compete for the same grid capacity. The experiment below tests the full flow-based domain.

The models are weakest when prices are extreme. In DK1 hours above 200 EUR/MWh, Ridge A has an error of 64.5,
which is worse than the 56.9 of yesterday's price.

### Optional experiment: the full flow-based domain

Model D adds 28 features computed directly from the PTDFs and RAMs of JAO's non-redundant constraints for the
delivery day, which are published before the auction. For DK1 and DK2 they measure the largest export and import,
the largest trade with each neighbouring area and HVDC link, how many constraints matter for each area, their
smallest RAM, and how many constraints two areas share and so compete for.

| Model | Validation DK1 | Validation DK2 | Test DK1 | Test DK2 |
|---|---|---|---|---|
| LightGBM C | 24.0 | 24.3 | 27.6 | 29.0 |
| LightGBM D | 23.4 | 24.2 | 27.5 | 28.8 |

Model D looked better on the validation period, but the gain did not hold in the test period. It is less than
0.3 EUR/MWh, a bootstrap over the days includes zero, and model D is better in only half of the months.
The domain features and the largest net positions seem to carry the same information: replacing the net positions
with the domain features gives almost the same error. The domain says how much can be traded, not how much will be,
and that depends on wind and demand. Because the first download takes about an hour and the gain is not clear,
model D is not part of the main results.

### Where the models fail

![Error by month](figures/error_by_month.png)

The errors are largest from September to November 2026, when prices rose sharply. The weather forecasts help in
almost every month, but all models struggle when the price level changes.

![Error by hour of the day](figures/error_by_hour.png)

The errors are largest in the morning and evening peaks, when prices depend most on wind and demand.

![Price and forecasts in one week](figures/forecast_week.png)

The models follow the daily pattern but miss the price spikes, and they are slow to come down again when prices fall.

![Feature importance of LightGBM C](figures/feature_importance.png)

Yesterday's German price is the single most useful input in DK1, ahead of DK1's own price. Of the flow-based limits,
SE3, SE4 and DK1 matter most.

### VaR backtest

| Method | Level | Average VaR, EUR | Expected days above VaR | Actual days | Kupiec p-value |
|---|---|---|---|---|---|
| Ridge A errors | 95% | 9,199 | 21.3 | 19 | 0.603 |
| Ridge A errors | 99% | 14,640 | 4.3 | 6 | 0.425 |
| Historical simulation | 95% | 12,175 | 21.3 | 27 | 0.223 |
| Historical simulation | 99% | 17,725 | 4.3 | 11 | 0.006 |

A p-value below 0.05 means that the number of days above VaR does not fit the level.

### Risk at the end of the test period

Based on the 365 days up to 30 November 2026:

| Level | VaR, EUR per day | Expected Shortfall, EUR per day |
|---|---|---|
| 95% | 8,216 | 12,524 |
| 99% | 15,580 | 17,672 |

## Limitations

- **The fixed price is not a market price.** Ridge A forecasts too low on average, so the buyer earns about 2,000 EUR per day
  on paper. This is a model error and not a trading profit. It also explains part of the lower VaR.
- **Few extreme days.** At 99%, only about four days above VaR are expected, so the Kupiec test is weak.
  It also does not test whether the bad days come in clusters. Expected Shortfall is not backtested.
- **Flow-based data.** JAO only shows when a value was last changed. No value in the samples was changed after 12:00,
  but later corrections cannot be ruled out. The DK1-Germany border is not flow-based and only enters as an HVDC link.
- **Missing inputs.** The models do not use weather forecasts from before 12:00, demand forecasts, fuel and CO2 prices
  or outages.
- **Slow to adapt.** Prices rose sharply in November 2026, and in DK1 neither model A beat yesterday's price that month.

## Run it

### In the browser

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kristofferbarca-hue/power-price-risk/blob/main/notebooks/run_project.ipynb)

The button opens a notebook in Google Colab, which requires a Google account. Choose **Run all** to run every step,
or run one step at a time. The notebook explains what each step does:

1. Download the data and build the database
2. Run the tests
3. Compare the forecasts
4. Measure the risk
5. Test the risk measure and draw the figure

### On your own computer

Requires [conda](https://docs.conda.io). Run these commands from the project folder:

```bash
conda env create -f environment.yml
conda activate elpris
python -m elpris.build
pytest
```

`elpris.build` downloads the data and creates `data/elpris.db`. The first time takes about ten minutes, mostly because
JAO only allows two days per request. After that it only fetches the days since the last run, plus two days in case
they were corrected, which takes seconds. Delete `data/elpris.db` to download everything again.
If an API asks it to wait, it waits and tries again.

Then reproduce the results:

```bash
python -m elpris.models
python -m elpris.risk
python -m elpris.backtest
python -m elpris.plots
```

`elpris.models` takes about eight minutes and saves all forecasts, which `elpris.plots` uses.
`elpris.backtest` and `elpris.plots` save the figures. The test period is fixed,
but the numbers can change slightly if Energinet corrects old data.

The experiment with the full flow-based domain is optional. The first run downloads about 75 MB from JAO, which
takes about an hour:

```bash
python -m elpris.domain_experiment
```

## Structure

| Path | Content |
|---|---|
| `src/elpris/` | Download from Energinet and JAO, database, models, risk measures and backtest |
| `sql/` | Tables for the models and checks of the data |
| `notebooks/` | The whole project step by step with explanations |
| `tests/` | Tests of data, risk measures and leakage from the future |
| `figures/` | The figures above |
