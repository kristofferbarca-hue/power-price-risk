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
- Adding Open-Meteo's weather forecasts from two days before gives the best model overall: LightGBM C + Open-Meteo
  is 36% better than yesterday's price in both areas, and better than the same model with Energinet's forecasts,
  which are published after the auction.
- With the forecasts of LightGBM C + Open-Meteo, the VaR of a 10 MW position is much smaller than with Ridge A.
  A VaR from the plain quantile of the last 365 days fails a Kupiec test at 99%, because the errors grew during 2026.
  Scaling the past losses to the recent volatility fixes this: the scaled VaR passes at both 95% and 99%.

![Daily results and the 95% VaR limit](figures/var_backtest.png)

## Data

All data is public. Prices and forecasts come from Energinet's [Energi Data Service](https://www.energidataservice.dk),
flow-based limits from [JAO's publication tool](https://publicationtool.jao.eu/nordic), and weather forecasts from
[Open-Meteo](https://open-meteo.com) (CC BY 4.0).

| Dataset | Used for |
|---|---|
| `Elspotprices` | Hourly prices until 30 September 2025 |
| `DayAheadPrices` | Quarter-hourly prices from 1 October 2025, averaged to hours |
| `Forecasts_Hour` | Day-ahead forecasts of wind and solar power |
| JAO `maxNetPos` | The largest import and export of each Nordic area and HVDC link under flow-based market coupling, from 30 October 2024 |
| Open-Meteo previous model runs | Wind at 100 m, solar radiation and temperature forecast 48 hours ahead at 19 places in Denmark, Germany and Sweden, from 8 March 2024 |

The data starts on 1 January 2023 and is stored in SQLite. SQL combines it into one table with one row per hour and area.

## Method

**Models.** Ridge regression and LightGBM are tested with more and more inputs:

- **Model A** uses the calendar and prices that are known before the auction.
- **Model N** adds yesterday's prices in the same hour in DK1, DK2, Germany, NO2, SE3 and SE4.
  Congestion on the borders moves Danish prices, and these prices are known before the auction.
  Ridge N also knows whether the day, or the day before, is a holiday in Denmark or Germany.
- **Model C** adds JAO's flow-based limits for the delivery day: the largest import and export of DK1, DK2, NO2, SE3,
  SE4 and the HVDC links from Denmark. They are published around 09:30, before the auction, and describe where the grid
  will limit trade tomorrow. Only LightGBM is used, because it can handle the missing values before 30 October 2024
  and still learn from 2023 and 2024.
- **Model CW** is model C plus Open-Meteo's forecasts of wind, solar radiation and temperature at 19 places in
  Denmark, northern Germany and southern Sweden. Each value is the forecast made 48 hours before the hour, so even
  for the last hour of the delivery day it comes from a model run that started at 18:00 UTC two days before and was
  published hours before the auction. The archive starts in March 2024, so only LightGBM is used.
- **Model CB** is model C plus Energinet's weather forecasts. Like model B it could not have been traded on.
- **Model B** also uses Energinet's day-ahead forecasts of wind and solar power. They are published at 18:00, six hours
  after the auction closes, so nobody could have traded on model B. It shows roughly what good weather data is worth.

The baseline is the price in the same hour yesterday.

**Walk-forward test.** The models are trained again every week on all earlier days and then forecast the next seven days.
The test period is 426 days. Settings were chosen on January to September 2025, before the test period.

**Risk.** The position buys 10 MW for every hour of the day in DK1 at a model's forecast and sells at the spot price,
so the daily loss is the forecast error times 10 MWh. This is done for Ridge A, LightGBM C and LightGBM C + Open-Meteo.
Two kinds of VaR are tested. The plain VaR for each day is a quantile of the losses on the 365 days before it.
The filtered VaR first divides each past loss by the volatility of its day, takes the quantile of these standardised
losses, and scales it back with the volatility known before the day. The volatility is an exponentially weighted
average of past squared losses with decay 0.94, RiskMetrics' standard for daily data, chosen before looking at the
test period. The comparison is a simple historical simulation, which uses daily price changes instead of forecast
errors. A Kupiec test checks whether the number of days with a loss above VaR fits the chosen level.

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
| LightGBM C + Open-Meteo weather | Yes | 21.0 | 22.4 |
| LightGBM C + Energinet weather | No | 23.3 | 24.4 |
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

Open-Meteo's weather forecasts lower the error of LightGBM C by 24% in DK1 and 23% in DK2. On the validation period,
where the places and variables were chosen, the gain was 31% and 28%. Model CW is better than model C in every month
of the test period, and a bootstrap over the days puts the gain at 5.4 to 7.5 EUR/MWh in DK1.
It is also about 2 EUR/MWh better than the same model with Energinet's forecasts, although those are made later.
With Danish places only, the Open-Meteo model was as good as Energinet's on the validation period,
so the extra gain comes from the wind and sun in Germany and Sweden, which Energinet's Danish forecasts do not cover.

Because the gain is so large, it was checked that the forecasts were really known before the auction:

- **A day earlier still works.** With forecasts made 72 hours ahead instead of 48, model CW has an error of 22.4
  in DK1 and 23.6 in DK2. That is 1.3 EUR/MWh worse than with 48 hours, but still 5.3 better than model C, and a
  bootstrap over the days excludes zero for both differences. About 80% of the gain remains with forecasts
  made a full day before they could have been needed, so the timing cannot explain it.
- **The values come from runs at least 48 hours old.** For one week in December 2026 at three places, 94% of the
  ECMWF values at its three-hour steps are identical to the latest run that started 48 hours or more before.
  The hours in between are interpolated and do not match exactly. Older single runs are not available.
- **Open-Meteo's best match is a mix.** At the places checked it uses ICON-EU in Germany and ECMWF in Denmark,
  and it changed from ECMWF's 0.25° model to its 9 km model during the test period.

The models are weakest when prices are extreme. In DK1 hours above 200 EUR/MWh, Ridge A has an error of 64.5,
which is worse than the 56.9 of yesterday's price. Only model CW does better, with 54.7.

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
almost every month, but all models struggle when the price level changes. In November 2026 even model CW was only
slightly better than yesterday's price.

![Error by hour of the day](figures/error_by_hour.png)

The errors are largest in the morning and evening peaks, when prices depend most on wind and demand.

![Price and forecasts in one week](figures/forecast_week.png)

Both models follow the daily pattern but miss the price spikes. When the price fell on 12 and 13 November,
the model with weather forecasts came down sooner.

![Feature importance of LightGBM C + Open-Meteo](figures/feature_importance.png)

Yesterday's German price is by far the most useful input in DK1. The wind in Lower Saxony and the German Bight
matters as much as the wind in West Jutland and at Horns Rev, which fits with DK1 sharing its price with Germany
in many hours.

### VaR backtest

| Forecast | VaR | Level | Average VaR, EUR | Expected days above VaR | Actual days | Kupiec p-value |
|---|---|---|---|---|---|---|
| Ridge A | Plain | 95% | 9,202 | 21.3 | 20 | 0.770 |
| Ridge A | Plain | 99% | 14,689 | 4.3 | 5 | 0.726 |
| Ridge A | Filtered | 95% | 10,704 | 21.3 | 15 | 0.140 |
| Ridge A | Filtered | 99% | 18,870 | 4.3 | 1 | 0.056 |
| LightGBM C | Plain | 95% | 9,247 | 21.3 | 29 | 0.104 |
| LightGBM C | Plain | 99% | 13,813 | 4.3 | 9 | 0.045 |
| LightGBM C | Filtered | 95% | 10,640 | 21.3 | 21 | 0.947 |
| LightGBM C | Filtered | 99% | 16,878 | 4.3 | 5 | 0.726 |
| LightGBM C + Open-Meteo | Plain | 95% | 4,823 | 21.3 | 24 | 0.556 |
| LightGBM C + Open-Meteo | Plain | 99% | 6,825 | 4.3 | 9 | 0.045 |
| **LightGBM C + Open-Meteo** | **Filtered** | 95% | 6,374 | 21.3 | 15 | 0.140 |
| **LightGBM C + Open-Meteo** | **Filtered** | 99% | 8,896 | 4.3 | 4 | 0.898 |
| Historical simulation | Plain | 95% | 12,175 | 21.3 | 27 | 0.223 |
| Historical simulation | Plain | 99% | 17,725 | 4.3 | 11 | 0.006 |
| Historical simulation | Filtered | 95% | 13,261 | 21.3 | 23 | 0.709 |
| Historical simulation | Filtered | 99% | 20,417 | 4.3 | 5 | 0.726 |

A p-value below 0.05 means that the number of days above VaR does not fit the level.

A better forecast gives a much smaller VaR: with LightGBM C + Open-Meteo the plain VaR is about half of the VaR with
Ridge A. But the plain 99% VaR is broken on 9 days instead of the expected 4.3. The errors of this model grew through
the test period, from a standard deviation of about 2,800 EUR per day in mid-2025 to 7,900 at the end of 2026, when
prices rose. A plain VaR from the last 365 days is then based mostly on calmer days and comes out too low.
LightGBM C and the historical simulation fail at 99% for the same reason.

The filtered VaR follows the volatility and passes for every forecast. For LightGBM C + Open-Meteo it is still only
half to 60% of the filtered VaR with Ridge A, so the better forecast also means less risk. At 95% it is broken on 15 days
instead of 21.3, which is a little cautious but not rejected. For Ridge A it is too cautious at 99%, with a single day
above VaR. The decay was also checked on the validation period, January to September 2025, where the filtered VaR
passed for all forecasts. Moving the weekly retraining by a few days changes the number of days above the plain 99% VaR
by one or two, which shows how few days the test at 99% rests on.

The figure at the top shows the filtered backtest for LightGBM C + Open-Meteo.

### Risk at the end of the test period

In EUR per day. The plain numbers are based on the 365 days up to 30 November 2026. The filtered numbers are for
1 December 2026 and scaled to the volatility at the end of November, which was high:

| Forecast | Average result | Plain VaR 99% | Plain ES 99% | Filtered VaR 95% | Filtered ES 95% | Filtered VaR 99% | Filtered ES 99% |
|---|---|---|---|---|---|---|---|
| Ridge A | 2,279 | 15,774 | 18,063 | 14,597 | 19,659 | 21,392 | 26,587 |
| LightGBM C | 1,211 | 16,323 | 19,458 | 17,623 | 22,275 | 26,858 | 29,128 |
| LightGBM C + Open-Meteo | 2,044 | 8,080 | 11,700 | 10,346 | 14,233 | 15,905 | 18,034 |

## Limitations

- **The fixed price is not a market price.** All three models forecast too low on average in the last year, as prices
  rose, so the buyer earns 1,200 to 2,300 EUR per day on paper. This is a model error and not a trading profit.
  It also makes the VaR lower.
- **Few extreme days.** At 99%, only about four days above VaR are expected, so the Kupiec test is weak.
  It also does not test whether the bad days come in clusters. Expected Shortfall is not backtested.
  The filtered VaR uses one fixed decay and assumes that the standardised losses have the same distribution over time.
- **Flow-based data.** JAO only shows when a value was last changed. No value in the samples was changed after 12:00,
  but later corrections cannot be ruled out. The DK1-Germany border is not flow-based and only enters as an HVDC link.
- **Weather data.** Open-Meteo's free API is for non-commercial use. Its best-match forecast combines several weather
  models, and the mix changed during the test period. It has not been tested live whether the forecasts for tomorrow
  are always available before 12:00, or whether the archive for 2024 and 2025 is exactly what was published then. The places were chosen by hand, and the forecasts are of wind speed and
  radiation, not of power production.
- **Missing inputs.** The models do not use demand forecasts, fuel and CO2 prices or outages.
- **Hourly forecasts in a quarter-hour market.** Since 1 October 2025 the day-ahead market sets a price for every
  quarter of an hour, and the whole test period lies after that. The models forecast the average of the four quarters,
  because the prices before October 2025 are hourly. Measured against the quarter-hour prices, the errors are 1-2 EUR/MWh
  larger: 22.7 in DK1 and 24.1 in DK2 for model CW, and 28.8 and 30.3 for model C. Even a perfect hourly forecast would
  miss the quarter-hour prices by 7.1 and 7.6. The risk measures are not affected: the position buys the same amount in
  all four quarters at one price, so its result depends only on the hourly average.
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

`elpris.build` downloads the data from Energinet, JAO and Open-Meteo and creates `data/elpris.db`. The first time takes about ten minutes, mostly because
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

`elpris.models` trains the models in parallel on all cores. It takes about two minutes with ten cores and saves all
forecasts, which `elpris.plots` uses. The number of cores does not change the results.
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
