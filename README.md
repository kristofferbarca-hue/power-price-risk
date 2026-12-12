# Danish day-ahead power prices: forecasting and risk

How well can tomorrow's Danish power prices be forecast before the auction closes at 12:00,
and how much can a position lose when the forecast is wrong?

This project forecasts hourly day-ahead prices for Western and Eastern Denmark (DK1 and DK2).
The forecast errors are then used to measure the risk of 10 MW positions with Value at Risk (VaR)
and Expected Shortfall (ES).

**Main results, October 2025 to November 2026**

- Using only prices and the calendar, Ridge regression has a 10% lower error than yesterday's price in both areas.
- Adding yesterday's prices in Denmark's neighbouring areas lowers the error by another 2-4%.
- Adding JAO's flow-based limits for the next day gives the best model that could have been traded on:
  LightGBM C is 16% better than yesterday's price in DK1.
- Adding Open-Meteo's weather forecasts from two days before gives the best model overall: LightGBM C + Open-Meteo
  is 36% better than yesterday's price in both areas, and better than the same model with Energinet's forecasts,
  which are published after the auction.
- Adding the prices of gas and CO2 allowances, and forecasting the price relative to the cost of a gas plant,
  lowers the error by another 7-8%, to 19.5 EUR/MWh in DK1. It mostly fixes the autumn of 2026, when gas prices almost
  tripled and the other models stayed too low. With this model the seller's 99% VaR at the end of the test period
  falls by a third, and its filtered VaR passes the backtest on both sides.
- With the forecasts of LightGBM C + Open-Meteo, the VaR of a 10 MW position is much smaller than with Ridge A.
  A VaR from the plain quantile of the last 365 days fails a Kupiec test at 99%, because the errors grew during 2026.
  Scaling the past losses to the recent volatility fixes this: the scaled VaR passes at both 95% and 99%.
- The risk is largest for a seller at the forecast, because the model misses the price spikes, and spikes go up.
  The seller's 99% VaR is about twice the buyer's. The plain VaR fails for every seller, while the scaled VaR passes
  for LightGBM C + Open-Meteo.
- Trading 1 MW over Viking Link between DK1 and Great Britain with the forecasts of LightGBM C + Open-Meteo would earn
  about 28,500 EUR in 14 months after paying for capacity, if the British price were known and the cable had no losses.
  With the 3.7% loss on the cable the result turns negative, and the EU's carbon border charge on British power from
  2026 makes it a little worse. A safety margin in the bid, chosen on earlier data, gives a small profit that cannot be
  told apart from zero. The capacity price already reflects what the cable is worth. With the gas model and the British
  price known, the margin gives 8,800 EUR with CBAM at 1.70, the only result with costs whose interval stays above zero.
- A layer that spreads the hourly forecast over the four quarter-hours lowers the error against the quarter-hour prices
  by about 1 EUR/MWh, without changing the hourly average.

![Daily errors and the 95% VaR of a buyer and a seller](figures/var_backtest.png)

## Data

All data is public. Prices and forecasts come from Energinet's [Energi Data Service](https://www.energidataservice.dk),
flow-based limits from [JAO's publication tool](https://publicationtool.jao.eu/nordic), and weather forecasts from
[Open-Meteo](https://open-meteo.com) (CC BY 4.0). British day-ahead prices come from
[NESO's data portal](https://www.neso.energy/data-portal/day-ahead-power-exchange-prices-nordpool) (NESO Open Data Licence),
converted to EUR with the [ECB's reference rate](https://data.ecb.europa.eu), and the capacity auctions on Viking Link
from [JAO's auction results](https://www.jao.eu/auctions). Gas prices come from
[Trading Hub Europe](https://www.tradinghub.eu/en-gb/Publications/Prices/Imbalance-Prices) and CO2 prices from the
[EU ETS auctions on EEX](https://www.eex.com/en/market-data/market-data-hub/environmentals/eex-eua-primary-auction-spot-download).

| Dataset | Used for |
|---|---|
| `Elspotprices` | Hourly prices until 30 September 2025 |
| `DayAheadPrices` | Quarter-hourly prices from 1 October 2025, averaged to hours |
| `Forecasts_Hour` | Day-ahead forecasts of wind and solar power |
| JAO `maxNetPos` | The largest import and export of each Nordic area and HVDC link under flow-based market coupling, from 30 October 2024 |
| Open-Meteo previous model runs | Wind at 100 m, solar radiation and temperature forecast 48 hours ahead at 19 places in Denmark, Germany and Sweden, from 8 March 2024 |
| NESO N2EX GB day-ahead price | Hourly British prices from Nord Pool's N2EX auction, from 20 September 2021 |
| THE gas day index | The daily reference price of gas in Germany's market area, EUR/MWh, from October 2022 |
| EEX EU ETS auctions | The clearing price of the daily auctions of EU CO2 allowances, EUR/t, from October 2022 |
| JAO Viking Link auctions | Price and amount of capacity sold each hour on the cable between DK1 and Great Britain, in both directions, from 28 December 2023 |

The data starts on 1 January 2023 and is stored in SQLite. SQL combines it into one table with one row per hour and area.

### When the data is known

A forecast is only useful if its inputs are known before the auction it is used for. Three deadlines matter, all on
the day before delivery (D), in Danish time:

| Time | Deadline |
|---|---|
| 09:50 | Capacity bids on Viking Link close at JAO |
| 10:50 | The British day-ahead auction (N2EX) closes |
| 12:00 | The Nordic and European day-ahead auction (SDAC) closes, which all forecasts are made for |

| Input | Source | Known from | 09:50 | 10:50 | 12:00 |
|---|---|---|---|---|---|
| Calendar, hour, holidays | - | Always | Yes | Yes | Yes |
| Prices of the last days in DK1 and DK2, and yesterday's mean, low and high | Energi Data Service | D-2 around 13:00 | Yes | Yes | Yes |
| Yesterday's prices in DE, NO2, SE3 and SE4 | Energi Data Service | D-2 around 13:00 | Yes | Yes | Yes |
| Open-Meteo weather forecasts | Open-Meteo | 48 hours before each hour, at the latest D-2 23:00 | Yes | Yes | Yes |
| CO2 price | EEX | Auctions on D-2 or earlier, held at 11:00 | Yes | Yes | Yes |
| Gas price | THE | The gas day that ended at 06:00 on D-1, preliminary from then | Yes, preliminary | Yes | Yes |
| Flow-based limits | JAO | D-1, usually 09:20-09:35 | Most days | Yes | Yes |
| Energinet's wind and solar forecasts | Energi Data Service | D-1 18:00 | No | No | No |
| Yesterday's British price (trading only) | NESO / N2EX | D-2 around 11:00 | Yes | Yes | Yes |
| ECB rate for yesterday's British price (trading only) | ECB | The rate of D-2, published at 16:00 on D-2 | Yes | Yes | Yes |

| Model | Inputs | Usable for SDAC | Usable for capacity bids |
|---|---|---|---|
| Yesterday's price | The price at the same hour yesterday | Yes | Yes |
| Ridge A, LightGBM A | Calendar and prices | Yes | Yes |
| Ridge N, LightGBM N | + neighbouring prices (Ridge N also holidays) | Yes | Yes |
| LightGBM C, D | + flow-based limits or the full flow-based domain | Yes | Not every day |
| LightGBM C + Open-Meteo | + Open-Meteo | Yes | Not every day |
| LightGBM C + Open-Meteo + gas and CO2 | + gas, CO2 and the gas plant cost | Yes | Not every day |
| LightGBM and gas model without flow-based limits | As above, without the limits | Yes | Yes |
| Ridge B, LightGBM B and CB | + Energinet's forecasts | No, they show what better weather data is worth | No |

Three times were checked rather than assumed:

- **Flow-based limits.** JAO's own timestamps from 20 November to 11 December 2026 show that the limits came between
  09:17 and 09:35 on 19 of 22 days, and at 09:50, 10:33 and 10:34 on the other three. They are always known before
  10:50 and 12:00, but not always before the capacity bids close.
- **Gas price.** THE's price is the VTP index of a gas day, which runs from 06:00 to 06:00. THE's preliminary table
  updates it every hour while the gas day runs and shows the gas days from D-1 to D+1, so the gas day that ended at
  06:00 on D-1 was known before 09:50, at least as a preliminary value. Near the end of a gas day the index moves by a
  few cents, so the final value should be almost the same. When the final value is published was not seen.
- **Exchange rate.** The ECB publishes its rate around 16:00. Yesterday's British price is therefore converted with the
  rate of the day before it, as the rate of the same day is not known when the capacity bids close.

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

**Risk.** The positions turn the forecast errors into money. A buyer buys 10 MW for every hour of the day in DK1 at a
model's forecast and sells at the spot price, like a supplier who has promised customers a fixed price. A seller has
the opposite position, like a wind farm that has sold its power at a fixed price. The buyer loses when the price ends
below the forecast and the seller when it ends above, so the daily loss is the forecast error times 10 MWh with one sign
or the other. This is done for Ridge A, LightGBM C and LightGBM C + Open-Meteo.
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
| LightGBM C + Open-Meteo + gas and CO2 | Yes | **19.5** | **20.7** |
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

Giving recent days more weight in LightGBM C + Open-Meteo did not help either. Each training day was weighted by
0.5 to the power of its age divided by a half-life, and half-lives of 60, 120, 180, 365 and 730 days were tried on
the validation period. The best, 730 days, lowered the error from 16.46 to 16.34 in DK1 and from 17.64 to 17.61 in
DK2, too little to tell from noise, and short half-lives made it worse. In the test period it gave 21.01 and 22.33
against 21.04 and 22.37, so the model is unchanged. The validation period had no sharp rise in prices like the
autumn of 2026, so it could not show whether the weights help in such a period. `make_lightgbm` keeps the option.

Gas and CO2 prices were added because gas plants in Germany often set the price in DK1, and the price of gas almost
tripled from the summer to November 2026, from about 31 to 88 EUR/MWh. The model gets THE's gas day index, the EU ETS
auction price and the cost of power from a gas plant with 55% efficiency, gas / 0.55 + 0.37 x CO2, all from two days
before the delivery day, so they were known before the bids on Viking Link at 09:50. Simply adding them did not help
on the validation period (16.50 against 16.46 in DK1), because trees cannot forecast outside the levels they were
trained on, and gas was stable then. Model "gas" instead forecasts the price divided by the gas plant cost and
multiplies back, so a new cost level can still look like the past. On the validation period this lowered the error
from 16.46 to 16.22 in DK1 and from 17.64 to 17.29 in DK2, and was chosen there. In the test period the gain is larger,
7% in DK1 and 8% in DK2, and the error above 200 EUR/MWh falls from 54.7 to 40.7 in DK1. Monthly errors, both areas:

| Month | LightGBM CW | Model gas | Mean error CW | Mean error gas |
|---|---|---|---|---|
| Oct 2025 - Jul 2026 | 12.6 - 22.1 | 13.2 - 22.2 | -14.3 to 3.0 | -14.7 to 6.0 |
| Aug 2026 | 19.1 | 17.6 | -7.0 | 0.7 |
| Sep 2026 | 33.0 | 27.1 | -14.1 | 3.2 |
| Oct 2026 | 36.4 | 27.7 | -18.8 | 3.5 |
| Nov 2026 | 40.2 | 30.6 | -26.9 | -7.6 |

Until the summer of 2026 the two models are about equally good, and model gas is a little worse in most of those
months. The gain comes from the months when the gas price rose. That is what it was built for, but it is one episode,
so it shows that the model can follow a new price level rather than that it is better in every period.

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
almost every month, but all models without fuel prices struggle when the price level changes. In November 2026 even
model CW was only slightly better than yesterday's price. The gas model follows the CW model until August 2026 and
is 6 to 9 EUR/MWh better from September, when the gas price rose.

![Error by hour of the day](figures/error_by_hour.png)

The errors are largest in the morning and evening peaks, when prices depend most on wind and demand.

![Price and forecasts in one week](figures/forecast_week.png)

All models follow the daily pattern but miss the highest spikes. On 9 and 10 November the gas model reaches about
360 to 370 EUR/MWh in the peaks, where model CW stays near 310 or below. When the price fell on 12 and 13 November,
the models with weather forecasts came down sooner.

![Feature importance of LightGBM C + Open-Meteo](figures/feature_importance.png)

Yesterday's German price is by far the most useful input in DK1. The wind in Lower Saxony and the German Bight
matters as much as the wind in West Jutland and at Horns Rev, which fits with DK1 sharing its price with Germany
in many hours.

![Feature importance of the gas model](figures/feature_importance_gas.png)

The gas model forecasts the price divided by the gas plant cost, so its inputs explain that ratio. Yesterday's German
price is still the most useful, and the gas price comes fourth: the same gas price means a different ratio in summer
and winter, and the model uses it together with the wind and the hour.

### VaR backtest

Average VaR in EUR per day, days above VaR and the Kupiec p-value, for 426 days. 21.3 days above VaR are expected
at 95% and 4.3 at 99%.

| Forecast | VaR | Level | Buyer: VaR | Buyer: days | Buyer: p | Seller: VaR | Seller: days | Seller: p |
|---|---|---|---|---|---|---|---|---|
| Ridge A | Plain | 95% | 9,202 | 20 | 0.770 | 9,979 | 44 | 0.000 |
| Ridge A | Plain | 99% | 14,689 | 5 | 0.726 | 15,508 | 15 | 0.000 |
| Ridge A | Filtered | 95% | 10,704 | 15 | 0.140 | 11,439 | 25 | 0.423 |
| Ridge A | Filtered | 99% | 18,870 | 1 | 0.056 | 17,624 | 9 | 0.045 |
| LightGBM C | Plain | 95% | 9,247 | 29 | 0.104 | 10,277 | 36 | 0.003 |
| LightGBM C | Plain | 99% | 13,813 | 9 | 0.045 | 15,440 | 13 | 0.001 |
| LightGBM C | Filtered | 95% | 10,640 | 21 | 0.947 | 11,815 | 25 | 0.423 |
| LightGBM C | Filtered | 99% | 16,878 | 5 | 0.726 | 18,073 | 7 | 0.222 |
| LightGBM C + Open-Meteo | Plain | 95% | 4,823 | 24 | 0.556 | 7,250 | 52 | 0.000 |
| LightGBM C + Open-Meteo | Plain | 99% | 6,825 | 9 | 0.045 | 12,742 | 13 | 0.001 |
| **LightGBM C + Open-Meteo** | **Filtered** | 95% | 6,374 | 15 | 0.140 | 9,046 | 29 | 0.104 |
| **LightGBM C + Open-Meteo** | **Filtered** | 99% | 8,896 | 4 | 0.898 | 16,304 | 3 | 0.517 |
| LightGBM C + Open-Meteo + gas and CO2 | Plain | 95% | 5,340 | 34 | 0.009 | 7,247 | 32 | 0.026 |
| LightGBM C + Open-Meteo + gas and CO2 | Plain | 99% | 7,813 | 12 | 0.002 | 12,648 | 7 | 0.222 |
| **LightGBM C + Open-Meteo + gas and CO2** | **Filtered** | 95% | 6,487 | 22 | 0.877 | 8,778 | 23 | 0.709 |
| **LightGBM C + Open-Meteo + gas and CO2** | **Filtered** | 99% | 9,115 | 8 | 0.104 | 16,298 | 4 | 0.898 |
| Historical simulation | Plain | 95% | 12,175 | 27 | 0.223 | 12,751 | 35 | 0.005 |
| Historical simulation | Plain | 99% | 17,725 | 11 | 0.006 | 19,091 | 9 | 0.045 |
| Historical simulation | Filtered | 95% | 13,261 | 23 | 0.709 | 14,633 | 20 | 0.770 |
| Historical simulation | Filtered | 99% | 20,417 | 5 | 0.726 | 21,291 | 4 | 0.898 |

A p-value below 0.05 means that the number of days above VaR does not fit the level.

**Buyer.** A better forecast gives a much smaller VaR: with LightGBM C + Open-Meteo the plain VaR is about half of the
VaR with Ridge A. But the plain 99% VaR is broken on 9 days instead of the expected 4.3. The errors of this model grew
through the test period, from a standard deviation of about 2,800 EUR per day in mid-2025 to 7,900 at the end of 2026,
when prices rose. A plain VaR from the last 365 days is then based mostly on calmer days and comes out too low.
LightGBM C and the historical simulation fail at 99% for the same reason. The filtered VaR follows the volatility and
passes for every forecast. At 95% it is broken on 15 days instead of 21.3 for LightGBM C + Open-Meteo, which is a
little cautious but not rejected. For Ridge A it is too cautious at 99%, with a single day above VaR.

**Seller.** The seller's side is the riskier one. The models miss sudden price spikes, and spikes go up, so the
largest errors are losses for the seller: the worst day for LightGBM C + Open-Meteo cost the seller 23,900 EUR and the
buyer 16,800 EUR. As the models also forecast too low on average while prices rose, the plain VaR is broken far too
often for every forecast, up to 52 days instead of 21.3. The filtered VaR passes for LightGBM C + Open-Meteo, LightGBM C
and the historical simulation, but fails for Ridge A at 99%. With LightGBM C + Open-Meteo the seller's filtered 99% VaR
is about twice the buyer's, so judging the risk from one side alone would understate it.

**Gas model.** Because it no longer forecasts too low in the autumn of 2026, its errors are more balanced: 23 days
above the seller's filtered 95% VaR and 22 below the buyer's, against 29 and 15 for model CW. The filtered VaR passes
on both sides at both levels. The plain VaR now fails for the buyer, at 34 days instead of 21.3, because the buyer's
losses also grew at the end of the period. The buyer's filtered 99% VaR is broken on 8 days, which passes but is
the most of any forecast.

The decay was also checked on the validation period, January to September 2025, where the filtered VaR passed for all
forecasts on the buyer's side. Moving the weekly retraining by a few days changes the number of days above the plain
99% VaR by one or two, which shows how few days the test at 99% rests on.

The figure at the top shows the filtered backtest for LightGBM C + Open-Meteo and the gas model. The bars are the daily forecast error
in EUR for 10 MW. Up means the price ended above the forecast, a loss for the seller, and down means a loss for the buyer.

### Risk at the end of the test period

In EUR per day. The plain numbers are based on the 365 days up to 30 November 2026. The filtered numbers are for
1 December 2026 and scaled to the volatility at the end of November, which was high:

| Forecast | Side | Average result | Plain VaR 99% | Plain ES 99% | Filtered VaR 95% | Filtered ES 95% | Filtered VaR 99% | Filtered ES 99% |
|---|---|---|---|---|---|---|---|---|
| Ridge A | Buyer | 2,279 | 15,774 | 18,063 | 14,597 | 19,659 | 21,392 | 26,587 |
| Ridge A | Seller | -2,279 | 22,568 | 27,493 | 19,816 | 26,773 | 29,757 | 35,114 |
| LightGBM C | Buyer | 1,211 | 16,323 | 19,458 | 17,623 | 22,275 | 26,858 | 29,128 |
| LightGBM C | Seller | -1,211 | 22,815 | 26,424 | 18,726 | 26,098 | 29,836 | 36,345 |
| LightGBM C + Open-Meteo | Buyer | 2,044 | 8,080 | 11,700 | 10,346 | 14,233 | 15,905 | 18,034 |
| LightGBM C + Open-Meteo | Seller | -2,044 | 18,629 | 20,413 | 18,738 | 25,532 | 30,544 | 35,052 |
| LightGBM C + Open-Meteo + gas and CO2 | Buyer | 587 | 10,071 | 12,772 | 10,716 | 13,852 | 14,717 | 17,407 |
| LightGBM C + Open-Meteo + gas and CO2 | Seller | -587 | 13,446 | 15,346 | 12,672 | 17,422 | 20,458 | 26,398 |

The better forecast lowers the buyer's risk much more than the seller's. The price spikes that LightGBM C + Open-Meteo
misses are as large as for the other models, and at the end of November 2026 they dominate the seller's tail.
The gas model lowers the seller's filtered 99% VaR from 30,544 to 20,458 EUR, as it no longer forecasts too low while
prices rise. Its average result is closer to zero, and the two sides are about equally risky. The buyer's plain VaR
is higher than with model CW, as the gas model's errors to the downside grew at the end of the period.

### Quarter-hour forecasts

Since 1 October 2025 the day-ahead price is set for every quarter-hour, but the models forecast the hourly average.
`elpris.quarters` spreads the hourly forecast of LightGBM C + Open-Meteo, and of the gas model, over the four quarters
with two parts:

- **Ramp:** a straight line through the forecasts of the hours before and after, so the quarters rise into a peak and
  fall out of it. The last hour of the day only looks back, as the next day's forecast is not known at the auction.
- **Profile:** the average shape of the same hour and quarter over the last 7 days, which were known at the auction.

Both parts sum to zero over the four quarters, so the hourly average and the risk measures above do not change.
The weight of each part is fitted by least squares on all earlier days and refitted every week, like the models.
The first weights are fitted on 21 days, so the test starts on 29 October 2025.

Mean absolute error against the quarter-hour prices, 29 October 2025 to November 2026, in EUR/MWh:

| Forecast | CW: DK1 | CW: DK2 | Gas: DK1 | Gas: DK2 |
|---|---|---|---|---|
| Hourly forecast, the same in all four quarters | 23.1 | 24.6 | 21.5 | 22.7 |
| Hourly forecast + 7-day profile | 22.4 | 23.8 | 20.6 | 21.9 |
| Hourly forecast + ramp and profile | 22.2 | 23.6 | 20.4 | 21.7 |
| Perfect hourly forecast, the same in all four quarters | 7.1 | 7.6 | 7.1 | 7.6 |

The layer removes about 1 EUR/MWh, or 4%, of the error. Most of it comes from the profile. The weights end at
1.23 for the ramp and 0.53 for the profile: the quarters move more than a straight line through the hours, and only
half of last week's shape repeats. The layer gives the same gain on top of the gas model, whose ramp weight ends at
1.10. Most of the error is still in the hourly level, so a better hourly forecast is
worth far more than a better shape inside the hour.

### Trading between DK1 and Great Britain

Since Brexit, Great Britain is not part of the coupled European day-ahead market. The capacity on Viking Link, the
1.4 GW cable between DK1 and Great Britain, is sold in a daily auction at JAO, and a trader who buys it can buy power in
the cheap area and sell it in the expensive one. `elpris.trade` tests a simple rule for every hour of the test period:

1. Expect the spread, the British price minus the DK1 forecast.
2. Bid the size of this spread for 1 MW of capacity towards the expensive area. The trader then never pays more for
   capacity than it expects to earn.
3. The bid wins if it is at least the auction price, and then pays the auction price.
4. With the capacity, buy 1 MW in the cheap area and sell what arrives in the expensive one, at the actual
   day-ahead prices.

Two costs come on top of the capacity price, and the bid allows for both:

- **Losses.** Viking Link loses [3.7%](https://www.viking-link.com/auction-faqs) of the power. The capacity is measured
  at the sending end, so 1 MW bought in DK1 delivers 0.963 MW in Great Britain.
- **CBAM.** Since 1 January 2026, power imported into the EU from Great Britain pays the EU's carbon border adjustment,
  per MWh arriving in DK1. The charge is the EU's default of 0.430 t CO2/MWh for the UK times the carbon price, and the
  carbon price already paid in the UK can be deducted. In the third quarter of 2026, the CBAM certificate price was
  82.32 EUR/t ([CBAM Guide](https://cbamguide.com/news/2026-10-05-q3-2026-cbam-certificate-price/)) and the UK ETS
  auction price 58.15 GBP/t, or 67.93 EUR/t
  ([Fastmarkets](https://www.fastmarkets.com/insights/uk-cbam-to-cost-far-less-than-eus-for-most-importers-raising-re-routing-risk-as-ets-links-agreed/)).
  Two levels are tested from 1 January 2026:
  - **UK ETS deducted:** 0.430 × (82.32 − 67.93) = 6.19 EUR/MWh.
  - **Market view:** 1.70 EUR/MWh, the discount that capacity prices towards the EU have shown since January 2026
    according to [KYOS](https://www.kyos.com/pricing-of-cbam-ambiguity/).

  If the UK's Carbon Price Support of 18 GBP/t can also be deducted, the UK carbon price is above the EU price and the
  charge is zero, the same as the test with losses only. Whether it counts, and the official prices for the deduction,
  had not been settled by November 2026. A charge without any deduction, 35.40 EUR/MWh, is left out: no trader would
  expect to pay it. The prices of the third quarter are used for all of 2026. The UK and the EU have agreed to link
  their carbon markets, which is expected to remove the charge from 2028.

The capacity bids close at 09:50 Danish winter time the day before, before the British auction closes at 10:50 and
the Nordic auction at 12:00, so a trader knows neither price. The project has no British price forecast, so the first
test assumes that the British price is known. This flatters the strategy and only measures what the DK1 forecast is
worth. The second test uses yesterday's British price in the same hour, converted with the ECB rate of the day
before it, as the rate of the day itself comes at 16:00. A trader would know both. JAO's flow-based limits usually
come around 09:20-09:35, but on some days after the bids close, so the strategy is also tested with a LightGBM model
and a gas model without them.

Result in EUR for 1 MW, 1 October 2025 to 30 November 2026 (10,219 hours):

| British price | DK1 forecast | No losses or CBAM | Losses | Losses, CBAM 1.70 | Losses, CBAM 6.19 |
|---|---|---|---|---|---|
| Known | Actual DK1 price (upper limit) | 96,939 | 62,007 | 59,223 | 54,109 |
| Known | **LightGBM C + Open-Meteo** | **28,446** | **-5,964** | **-8,168** | **-12,594** |
| Known | LightGBM without flow-based limits | 27,473 | -7,055 | -9,299 | -13,217 |
| Known | LightGBM C + Open-Meteo + gas and CO2 | 32,186 | -1,323 | -3,963 | -9,190 |
| Known | Gas model without flow-based limits | 32,495 | -2,420 | -4,909 | -10,271 |
| Known | Yesterday's DK1 price | -13,186 | -42,528 | -45,033 | -50,581 |
| Yesterday's | Actual DK1 price | 30,343 | -2,927 | -5,373 | -7,825 |
| Yesterday's | LightGBM C + Open-Meteo | 3,331 | -27,567 | -29,324 | -32,513 |
| Yesterday's | LightGBM C + Open-Meteo + gas and CO2 | 5,961 | -23,915 | -25,755 | -29,182 |
| Yesterday's | Yesterday's DK1 price | -21,883 | -41,325 | -39,934 | -36,296 |

95% intervals for LightGBM C + Open-Meteo with the British price known, from resampling whole days 2,000 times:
19,000 to 38,500 EUR without costs, -15,200 to 3,500 with losses, -17,400 to 1,100 with CBAM at 1.70, and
-21,600 to -3,200 with CBAM at 6.19. For the gas model they are 22,900 to 41,300, -10,100 to 7,200,
-12,300 to 4,700 and -18,100 to 100. Buying capacity towards Britain in every hour at any price would have lost
73,700 EUR with losses.

- **The capacity price takes the spread.** Other traders bid for the same capacity and allow for the losses. Towards
  Britain, the average capacity price was 12.1 EUR/MWh, against an average value after losses of 14.1. Without the
  losses the value would be 16.5, which is why the strategy looked profitable before they were included.
- **The forecast decides who wins the capacity, and that works against us.** The trader wins the hours where its
  forecast of the spread is higher than the other bidders'. These are often hours where the forecast is too high, the
  winner's curse from auction theory, so more than half of the hours won lose money. Even a perfect DK1 forecast loses
  money when the British price has to be guessed from yesterday.
- **CBAM makes the direction towards DK1 less attractive.** The share of capacity won towards Britain rises from 68%
  with losses only to 73% with a charge of 6.19 EUR/MWh. The charge costs the strategy 2,200 to 6,600 EUR,
  much less than the losses.
- **A good DK1 forecast still matters.** With the British price known, LightGBM C + Open-Meteo loses far less than
  yesterday's DK1 price in every setting, and the model without flow-based limits, which is fully known when the bids
  close, does about as well. With yesterday's British price, the gap between the two shrinks.
- **The gas model loses less, but not enough to earn.** It improves every setting by 2,000 to 5,000 EUR, and the
  version without flow-based limits, which could be traded, does as well. With losses it still loses money.

#### A safety margin against the winner's curse

A trader can bid the expected value minus a safety margin, so it only wins capacity when it expects clearly more than
the auction price. The margin was chosen on the 21 months before the test period, January 2024 to September 2025,
with forecasts from each model made the same way, and then used unchanged in the test period. CBAM had not
started in the validation period, so the margin was chosen with losses only. Margins from 0 to 80 EUR/MWh were tried.

| British price | Margin chosen | Validation result | Test: losses | Test: losses, CBAM 1.70 | Test: losses, CBAM 6.19 | Hours won |
|---|---|---|---|---|---|---|
| Known | 0 | 7,599 | -5,964 | -8,168 | -12,594 | 7,513 |
| Known | **16** | 19,143 | **4,819** | **3,759** | **1,240** | 3,339 |
| Yesterday's | 0 | -30,574 | -27,567 | -29,324 | -32,513 | 7,265 |
| Yesterday's | **43** | 6,535 | **931** | **1,069** | **1,222** | 1,032 |

The same for the gas model:

| British price | Margin chosen | Validation result | Test: losses | Test: losses, CBAM 1.70 | Test: losses, CBAM 6.19 | Hours won |
|---|---|---|---|---|---|---|
| Known | 0 | 12,343 | -1,323 | -3,963 | -9,190 | 7,227 |
| Known | **17** | 19,278 | **10,302** | **8,829** | **6,264** | 2,771 |
| Yesterday's | 0 | -27,494 | -23,915 | -25,755 | -29,182 | 7,128 |
| Yesterday's | **44** | 5,690 | **2,152** | **2,038** | **2,020** | 882 |

Hours won are for CBAM at 1.70. 95% intervals with CBAM at 1.70: -4,200 to 11,700 EUR with the British price known
and margin 16, and -4,700 to 6,600 with yesterday's British price and margin 43. For the gas model: 2,100 to 15,900
with the British price known and margin 17, and -4,300 to 7,700 with yesterday's British price and margin 44.

![Cumulative result of trading 1 MW over Viking Link](figures/viking_trading.png)

- **The margin turns the loss into a small profit.** With the British price known, it bids in less than half as many
  hours and avoids most of the hours where its forecast was too optimistic. The result in the test period is positive
  for every CBAM level, though less than on the validation period.
- **With yesterday's British price, the margin mostly stops the trading.** A margin of 43 EUR/MWh leaves about
  1,000 of 10,219 hours. The result is close to zero, which is better than losing 29,000 EUR, but it is not a strategy.
- **None of the results can be told apart from zero.** Every interval with costs includes zero, and most of the
  profit comes from a few days. With the British price known and margin 16, the five best days earned about 5,100 EUR,
  and the result without them would be -1,400 EUR.
- **The gas model with the British price known is the exception.** Its interval with CBAM at 1.70 stays above zero,
  and without its five best days it still earns 3,800 EUR. With CBAM at 6.19 the interval includes zero again. It is
  the best of several settings tried on the same test period, and it needs the British price, which a trader does not
  have, so it shows what the DK1 forecast is worth rather than a strategy that could be traded.

The left panel of the figure shows what the costs take without a margin. Most of the profit comes from a few days in
late May 2026, and from the autumn of 2026, when prices rose and the forecasts got worse, the strategy loses steadily.
The middle panel shows that even a perfect DK1 forecast needs the British price, and compares model CW with the gas
model. The right panel shows the margin for both models. Model CW loses most of its profit with the margin in
November 2026, when it forecast too low, while the gas model keeps it.

To trade on Viking Link, a trader would need a British forecast at least as good as the DK1 forecast, and an edge over
the other bidders after losses. The trader is assumed to be too small to move the auction price or the day-ahead
prices. Fees, the cost of collateral, the risk of a cable fault after the auction and the British auction at EPEX are
left out.

## Limitations

- **The fixed price is not a market price.** All three models forecast too low on average in the last year, as prices
  rose, so the buyer earns 1,200 to 2,300 EUR per day on paper and the seller loses the same. This is a model error and
  not a trading result. It makes the buyer's VaR lower and the seller's higher.
- **Few extreme days.** At 99%, only about four days above VaR are expected, so the Kupiec test is weak.
  It also does not test whether the bad days come in clusters. Expected Shortfall is not backtested.
  The filtered VaR uses one fixed decay and assumes that the standardised losses have the same distribution over time.
- **Flow-based data.** JAO only shows when a value was last changed. No value in the samples was changed after 12:00,
  but later corrections cannot be ruled out. The DK1-Germany border is not flow-based and only enters as an HVDC link.
- **Weather data.** Open-Meteo's free API is for non-commercial use. Its best-match forecast combines several weather
  models, and the mix changed during the test period. A live test started in December 2026: `elpris.live` saves the forecasts for
  tomorrow every morning before 12:00 and later compares them with the archive. Until it has run for some weeks, it is
  not shown that the forecasts are always available in time, and the archive for 2024 and 2025 cannot be checked this way. The places were chosen by hand, and the forecasts are of wind speed and
  radiation, not of power production.
- **Missing inputs.** The models do not use demand forecasts or outages.
- **No live record yet.** All results are backtests. From 13 December 2026, `elpris.live` also trains the gas models
  on all days up to today every morning before 09:50, forecasts tomorrow and saves the forecasts with the time they
  were made, so they can be scored against the prices later. It also saves THE's preliminary gas table, to confirm
  that the gas price was known in time.
- **Hourly forecasts in a quarter-hour market.** Since 1 October 2025 the day-ahead market sets a price for every
  quarter of an hour, and the whole test period lies after that. The models forecast the average of the four quarters,
  because the prices before October 2025 are hourly. Measured against the quarter-hour prices, the errors are 1-2 EUR/MWh
  larger: 22.7 in DK1 and 24.1 in DK2 for model CW, and 28.8 and 30.3 for model C. Even a perfect hourly forecast would
  miss the quarter-hour prices by 7.1 and 7.6. The risk measures are not affected: the position buys the same amount in
  all four quarters at one price, so its result depends only on the hourly average. A layer on top of the hourly
  forecast recovers part of the shape inside the hour, see below.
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

`elpris.build` downloads the data from Energinet, JAO, Open-Meteo, NESO and the ECB and creates `data/elpris.db`. The first time takes about ten minutes, mostly because
JAO only allows two days per request. After that it only fetches the days since the last run, plus two days in case
they were corrected, which takes seconds. Delete `data/elpris.db` to download everything again.
If an API asks it to wait, it waits and tries again.

Then reproduce the results:

```bash
python -m elpris.models
python -m elpris.risk
python -m elpris.backtest
python -m elpris.plots
python -m elpris.quarters
python -m elpris.trade
```

`elpris.models` trains the models in parallel on all cores. It takes about two minutes with ten cores and saves all
forecasts, which `elpris.plots` uses. The number of cores does not change the results.
`elpris.backtest` and `elpris.plots` save the figures. `elpris.quarters` uses the saved forecasts and takes seconds. `elpris.trade` trains two DK1 models and takes about a minute. The test period is fixed,
but the numbers can change slightly if Energinet corrects old data.

The experiment with the full flow-based domain is optional. The first run downloads about 75 MB from JAO, which
takes about an hour:

```bash
python -m elpris.domain_experiment
```

The live test runs every morning before 09:50. It saves tomorrow's Open-Meteo forecasts in `data/live/`, THE's
preliminary gas table in `data/live/gas/`, and the price forecasts of model CW, the gas model and the gas model without
flow-based limits in `data/live/forecasts/`, with the time they were made. `compare` checks the weather forecasts
against the archive, and `score` gives the error of the price forecasts once the prices are known:

```bash
python -m elpris.live snapshot
python -m elpris.live compare
python -m elpris.live score
```

## Structure

| Path | Content |
|---|---|
| `src/elpris/` | Download from Energinet, JAO, Open-Meteo, NESO, THE and EEX, database, models, risk measures, backtest and trading |
| `sql/` | Tables for the models and checks of the data |
| `notebooks/` | The whole project step by step with explanations |
| `tests/` | Tests of data, risk measures, the quarter-hour layer and leakage from the future |
| `figures/` | The figures above |
