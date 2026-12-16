# Danish day-ahead power prices: forecasting and risk

How well can tomorrow's Danish power prices be forecast before the auction closes at 12:00,
and how much can a position lose when the forecast is wrong?

The project forecasts hourly day-ahead prices in Western and Eastern Denmark (DK1 and DK2) with Ridge regression and
LightGBM. It measures the risk of 10 MW positions with Value at Risk (VaR) and Expected Shortfall (ES), and tests
trading between DK1 and Great Britain over the Viking Link cable. All data is public, and every result comes from
a walk-forward test on 426 days the models had not seen: 1 October 2025 to 30 November 2026.

## Main results

- **Forecasts.** The best model that could have been traded on has a mean absolute error of 19.1 EUR/MWh in DK1 and
  20.4 in DK2, 41% lower than yesterday's price. Most of the gain comes from two things: Open-Meteo weather forecasts
  made two days ahead, which beat Energinet's own forecasts published after the auction, and forecasting the price
  relative to the cost of a gas plant. The second kept the model on track when gas prices almost tripled in the autumn
  of 2026. A correction for the usual error in each hour takes another 0.3-1.0 EUR/MWh.
- **Risk.** A better forecast cuts the buyer's VaR by about 40%. A VaR from the plain quantile of the last 365 days
  fails the Kupiec test, because the errors grew during 2026. Scaling past losses to the recent volatility (filtered
  VaR) fixes this for the best models at 95% and 99%.
- **The seller carries more risk.** The models miss price spikes, and spikes go up, so the seller's 99% VaR is 65-75%
  higher than the buyer's. The gas model cuts the seller's 99% VaR at the end of the period by a fifth.
- **Trading on Viking Link does not pay.** With the British price known, trading 1 MW on the forecasts earns about
  34,000 EUR in 14 months after paying for capacity. The cable's 3.7% loss takes all of it, and the EU's carbon border
  charge makes it a loss, because the capacity price already reflects what the cable is worth. A safety margin chosen
  on earlier data gives a small profit, but it all comes from May 2026, and it needs the British price, which a trader
  does not have when the bids close.
- **Quarter hours.** Every model also forecasts the four quarter-hours of each hour. A layer fitted on the
  quarter-hour prices adds the shape inside the hour and lowers the error by about 1 EUR/MWh, to 20.0 in DK1 for the
  gas model. Training the models themselves on quarter-hours did not do better.
- **Live test.** Since 13 December 2026 the models forecast tomorrow every day, and the forecasts are saved with the time
  they were made, to be scored against the prices. The first one made before the capacity bids close at 09:50 is from
  16 December.

![Daily errors and the 95% VaR of a buyer and a seller](figures/var_backtest.png)

*Daily forecast error for 10 MW in DK1 and the filtered 95% VaR of each side, for model CW (top) and the gas model
(bottom). Up means the price ended above the forecast, a loss for the seller.*

## Models

Each model adds inputs to the one before it. The short names are used in the rest of this README.

| Model | Inputs | Known before the auction |
|---|---|---|
| Yesterday's price | The price in the same hour yesterday (baseline) | Yes |
| A (Ridge, LightGBM) | Calendar and the latest prices in DK1 and DK2 | Yes |
| N (Ridge, LightGBM) | + yesterday's prices in Germany, NO2, SE3 and SE4 (Ridge N also holidays) | Yes |
| C (LightGBM) | + JAO's flow-based limits for the delivery day | Yes |
| **CW** (LightGBM C + Open-Meteo) | + Open-Meteo weather forecasts made 48 hours ahead | Yes |
| **Gas** (LightGBM C + Open-Meteo + gas and CO2) | + gas price, CO2 price and the cost of a gas plant; forecasts the price divided by that cost | Yes |
| CW and Gas without flow-based | CW and Gas without JAO's flow-based limits | Yes, also before the capacity bids |
| B (Ridge, LightGBM), CB | Energinet's wind and solar forecasts instead of Open-Meteo | No, published at 18:00 |

- **N.** Congestion on the borders moves Danish prices, so yesterday's neighbouring prices say something about tomorrow.
- **C.** The flow-based limits are the largest import and export of DK1, DK2, NO2, SE3, SE4 and the HVDC links from
  Denmark under flow-based market coupling. They show where the grid will limit trade tomorrow. They start on 30
  October 2024, so only LightGBM is used, as it handles the missing values before that.
- **CW.** Wind at 100 m, solar radiation and temperature at 19 places in Denmark, northern Germany and southern
  Sweden. Each value is the forecast made 48 hours before the hour, so it was published hours before the auction.
- **Gas.** Gas plants in Germany often set the price in DK1. The cost of power from a gas plant with 55% efficiency is
  gas / 0.55 + 0.37 × CO2. Trees cannot forecast outside the levels they were trained on, so the model forecasts the
  price divided by this cost and multiplies back. A new price level can then still look like the past.
- **Correction per hour.** CW and Gas, also without flow-based, forecast too low in the peaks. Half of the average
  error in the same hour over the last 28 days is therefore subtracted from them. Only days before the delivery day
  are used. [The peaks](#where-the-models-fail) shows how it was chosen.
- **B and CB** show what better weather data is worth. Nobody could have traded on them.

**Walk-forward test.** The models are retrained every week on all earlier days and forecast the next seven days.
Inputs, settings and places were chosen on January to September 2025, before the test period.

## Data

| Source | Data | From |
|---|---|---|
| [Energi Data Service](https://www.energidataservice.dk) (Energinet) | Hourly prices (`Elspotprices`) until 30 September 2025, quarter-hourly prices (`DayAheadPrices`) after, averaged to hours | 2023 |
| | Energinet's day-ahead forecasts of wind and solar power (`Forecasts_Hour`) | 2023 |
| [JAO publication tool](https://publicationtool.jao.eu/nordic) | Flow-based limits (`maxNetPos`) of each Nordic area and HVDC link | 30 Oct 2024 |
| [Open-Meteo](https://open-meteo.com) (CC BY 4.0) | Previous model runs: weather forecast 48 hours ahead at 19 places | 8 Mar 2024 |
| [Trading Hub Europe](https://www.tradinghub.eu/en-gb/Publications/Prices/Imbalance-Prices) | Gas day index of Germany's market area, EUR/MWh | Oct 2022 |
| [EEX](https://www.eex.com/en/market-data/market-data-hub/environmentals/eex-eua-primary-auction-spot-download) | Clearing price of the daily EU ETS auctions, EUR/t | Oct 2022 |
| [NESO data portal](https://www.neso.energy/data-portal/day-ahead-power-exchange-prices-nordpool) (NESO Open Data Licence) | British day-ahead prices from Nord Pool's N2EX auction | Sep 2021 |
| [ECB](https://data.ecb.europa.eu) | EUR/GBP reference rate | Sep 2021 |
| [JAO auction results](https://www.jao.eu/auctions) | Price and amount of capacity sold each hour on Viking Link, both directions | 28 Dec 2023 |

The data is stored in SQLite, and SQL combines it into one table with one row per hour and area, from 1 January 2023.

### When the data is known

A forecast is only useful if its inputs are known before the auction. Three deadlines matter, all on the day before
delivery (D-1), in Danish time: capacity bids on Viking Link close at **09:50**, the British auction (N2EX) at
**10:50**, and the Nordic and European auction (SDAC), which all forecasts are made for, at **12:00**.

| Input | Known from | Before 09:50 | Before 12:00 |
|---|---|---|---|
| Calendar and holidays | Always | Yes | Yes |
| Danish and neighbouring prices up to yesterday | D-2 around 13:00 | Yes | Yes |
| Open-Meteo forecasts | 48 hours before each hour, at the latest D-2 23:00 | Yes | Yes |
| CO2 price | Auctions at 11:00 on D-2 or earlier | Yes | Yes |
| Gas price | The gas day that ended at 06:00 on D-1, preliminary from then | Yes, preliminary | Yes |
| Flow-based limits | D-1, usually 09:20-09:35 | Most days | Yes |
| Yesterday's British price and its ECB rate (trading only) | Price D-2 around 11:00, rate of D-2 at 16:00 | Yes | Yes |
| Energinet's wind and solar forecasts | D-1 18:00 | No | No |

So every model except B and CB can be used for the SDAC auction. For the capacity bids, models C, CW and Gas lack
the flow-based limits on some days, so CW and Gas are also trained without them.

Three times were checked rather than assumed:

- **Flow-based limits.** JAO's timestamps from 20 November to 11 December 2026 show the limits arriving between 09:17
  and 09:35 on 19 of 22 days, and at 09:50, 10:33 and 10:34 on the other three.
- **Gas price.** THE's index covers a gas day from 06:00 to 06:00. Its preliminary table is updated every hour and
  shows the gas days from D-1 to D+1, so the gas day that ended at 06:00 on D-1 was known before 09:50. Near the end
  of a gas day the index moves by a few cents, so the final value should be almost the same. The time the final value
  is published was not seen.
- **Exchange rate.** The ECB publishes around 16:00, so yesterday's British price is converted with the rate of the
  day before it.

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
| CW | Yes | 20.0 | 21.4 |
| **Gas** | Yes | **19.1** | **20.4** |
| CW without flow-based | Yes, also before the capacity bids | 20.2 | 21.4 |
| Gas without flow-based | Yes, also before the capacity bids | 19.3 | 20.5 |
| CW before the correction | Yes | 21.0 | 22.4 |
| Gas before the correction | Yes | 19.5 | 20.7 |
| LightGBM C + Energinet weather (CB) | No | 23.3 | 24.4 |
| Ridge B | No | 27.0 | 29.4 |
| LightGBM B | No | 24.0 | 25.4 |

The other models are not corrected, so the points below compare the inputs before the correction.

- **Neighbouring prices** lower the error by 2-4%. On the validation period they only helped LightGBM, so the larger
  gain for Ridge should be read with care. Holidays lower Ridge N's error on holidays and the days after them, from
  26.7 to 25.1 in DK1 and 28.4 to 25.6 in DK2, but there are only 18 such days.
- **Flow-based limits** lower LightGBM's error by another 4-5%, against 0.5% in DK1 and 3% in DK2 on the validation
  period. Once the weather is in, they matter much less: without them CW is 0.3-0.4 EUR/MWh worse and Gas 0.1-0.2,
  or 1-2%. After the correction the difference is at most 0.2 for both. The weather seems to carry most of what the limits say. The exception is November 2026, when Gas without
  the limits was about 2 EUR/MWh worse, also after the correction.
- **Open-Meteo** lowers the error of model C by 24% in DK1 and 23% in DK2 (31% and 28% on the validation period). CW
  beats C in every month, and a bootstrap over the days puts the gain at 5.4 to 7.5 EUR/MWh in DK1. It is also about
  2 EUR/MWh better than CB, with Energinet's later forecasts. With Danish places only, Open-Meteo was as good as
  Energinet on the validation period, so the extra gain comes from the wind and sun in Germany and Sweden.
- **Gas and CO2** lower the error by another 7% in DK1 and 8% in DK2. Simply adding them as inputs did not help on the
  validation period (16.50 against 16.46 in DK1), as gas was stable then. Forecasting the price relative to the gas
  plant cost did (16.22 in DK1, 17.29 against 17.64 in DK2), and was chosen there. The gain comes from the autumn
  of 2026, when gas rose from about 31 to 88 EUR/MWh:

| Month, before the correction | Error CW | Error Gas | Mean error CW | Mean error Gas |
|---|---|---|---|---|
| Oct 2025 - Jul 2026 | 12.6 - 22.1 | 13.2 - 22.2 | -14.3 to 3.0 | -14.7 to 6.0 |
| Aug 2026 | 19.1 | 17.6 | -7.0 | 0.7 |
| Sep 2026 | 33.0 | 27.1 | -14.1 | 3.2 |
| Oct 2026 | 36.4 | 27.7 | -18.8 | 3.5 |
| Nov 2026 | 40.2 | 30.6 | -26.9 | -7.6 |

Both areas together. Until the summer of 2026 the two models are about equally good, and the gas model is a little
worse in most months. It is one episode, so it shows that the model can follow a new price level, not that it is
better in every period.

What did not help:

- **Recent days weighted more.** Half-lives from 60 to 730 days were tried on the validation period. The best, 730
  days, lowered CW's error from 16.46 to 16.34 in DK1, too little to tell from noise, and in the test period it changed
  21.04 to 21.01. The validation period had no sharp price rise, so it could not show whether weights help in one.
- **The full flow-based domain.** Model D adds 28 features computed from JAO's PTDFs and RAMs: the largest trade with
  each neighbour, the binding constraints and the capacity two areas compete for. It was 0.6 EUR/MWh better than C
  in DK1 on the validation period, but less than 0.3 better in the test period (27.5 against 27.6), with a bootstrap
  interval including zero. The domain and the flow-based limits seem to carry the same information.
- **Longer price averages** and forecasting the change from yesterday's average.

**Is the weather gain real?** Because it is so large, it was checked that the forecasts were known in time:

- With forecasts made 72 hours ahead instead of 48, CW's error before the correction is 22.4 in DK1 and 23.6 in DK2: 1.3 worse, but still
  5.3 better than model C. About 80% of the gain remains with forecasts made a full day before they were needed.
- For one week in December 2026 at three places, 94% of the ECMWF values at its three-hour steps are identical to the
  latest run that started 48 hours or more before. Older single runs are not available.
- Open-Meteo's best match mixes ICON-EU in Germany and ECMWF in Denmark, and switched from ECMWF's 0.25° model to its
  9 km model during the test period.

### Where the models fail

![Error by month](figures/error_by_month.png)

The errors are largest from September to November 2026, when prices rose. In November CW was 8 to 9 EUR/MWh better than
yesterday's price, and the gas model was 4 to 6 EUR/MWh better than CW from September.

![Error by hour of the day](figures/error_by_hour.png)

The errors are largest in the morning and evening peaks, when prices depend most on wind and demand.

![Price and forecasts in one week](figures/forecast_week.png)

All models follow the daily pattern but miss the highest spikes. In DK1 hours above 200 EUR/MWh, Ridge A's error is
64.5, worse than yesterday's price at 56.9, CW's is 46.5 and the gas model's 39.4.

![Feature importance of CW](figures/feature_importance.png)

Yesterday's German price is by far the most useful input in DK1. The wind in Lower Saxony and the German Bight matters
as much as the wind in West Jutland and at Horns Rev, which fits with DK1 sharing its price with Germany in many hours.

![Feature importance of the gas model](figures/feature_importance_gas.png)

In the gas model the inputs explain the price relative to the gas plant cost. Yesterday's German price is still the
most useful, and the gas price comes fourth: the same gas price means a different ratio in summer and winter.

**The peaks.** The models know the hour of the day, but still forecast too low in the peaks. Before the correction, the
hours from 07:00 to 09:00 and 17:00 to 21:00 were on average 8 EUR/MWh too low for the gas model in the test period,
and 16-17 for CW. `elpris.peak_experiment` tests three remedies, chosen on January to September 2025. The gas model:

| Forecast | Validation DK1 | Validation DK2 | Test DK1 | Test DK2 | Test, bias in peaks DK1 / DK2 |
|---|---|---|---|---|---|
| Uncorrected | 16.15 | 17.52 | 19.53 | 20.68 | -8.3 / -8.6 |
| Squared instead of absolute errors | 18.07 | 19.24 | 21.44 | 22.10 | -0.7 / -0.6 |
| **+ correction per hour (used)** | 16.00 | 17.35 | 19.10 | 20.37 | -4.1 / -4.0 |
| + load forecasts | 16.13 | 17.08 | 19.06 | 20.06 | -7.1 / -8.0 |
| + load forecasts and correction | 15.88 | 16.87 | 18.79 | 19.86 | -3.4 / -3.6 |

- **Squared errors** aim for the mean instead of the median. That removes the bias, so the skewed peak prices explain
  it, but the error in all hours rises by about 2 EUR/MWh on the validation period.
- **The correction** halves the bias and lowers the error in both periods. In the test period the gain is 1.0 EUR/MWh
  for CW and 0.3-0.4 for Gas, with bootstrap intervals above zero. On the validation period it was only 0.0-0.2 and not
  clear of noise.
- **Load forecasts** for Denmark and Germany from [energy-charts.info](https://energy-charts.info) lower the error
  mostly in DK2. They are not used yet, as it is not known whether they are published before the auctions: at 10:11
  on 16 December 2026, after the capacity bids had closed, the next day was still missing.

The correction is slow to forget. On 3 December 2026, after the test period, the price in DK1 reached 946 EUR/MWh, and
the models were about 300 too low on average that day. That one error lifted the forecasts for the following weeks.
From 1 to 16 December the correction halved the bias in the peaks in DK1, but raised the error in all hours from 54.5
to 57.1 for CW and from 61.9 to 64.8 for Gas. A median instead of an average would be less sensitive, but it removed
much less of the bias on the validation period.

### Risk

**Positions.** A buyer buys 10 MW for every hour of the day in DK1 at a model's forecast and sells at the spot price,
like a supplier who has promised customers a fixed price. A seller has the opposite position, like a wind farm that
has sold its power at a fixed price. The daily loss is the forecast error times 10 MWh, with one sign or the other.

**VaR.** The plain VaR for each day is a quantile of the losses on the 365 days before it. The filtered VaR divides each
past loss by the volatility of its day, takes the quantile, and scales it back with the volatility known before the
day. The volatility is an exponentially weighted average of past squared losses with RiskMetrics' decay of 0.94,
chosen before the test. The comparison is a historical simulation on daily price changes. A Kupiec test checks whether
the number of days with a loss above VaR fits the level.

Average VaR in EUR per day, days above VaR and the Kupiec p-value over 426 days. 21.3 days are expected at 95% and
4.3 at 99%; a p-value below 0.05 rejects the VaR.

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
| CW | Plain | 95% | 5,218 | 30 | 0.068 | 6,811 | 43 | 0.000 |
| CW | Plain | 99% | 7,592 | 12 | 0.002 | 12,139 | 10 | 0.017 |
| **CW** | **Filtered** | 95% | 6,765 | 22 | 0.877 | 8,420 | 27 | 0.223 |
| **CW** | **Filtered** | 99% | 9,027 | 4 | 0.898 | 15,761 | 4 | 0.898 |
| Gas | Plain | 95% | 5,497 | 33 | 0.016 | 6,913 | 34 | 0.009 |
| Gas | Plain | 99% | 8,577 | 11 | 0.006 | 12,314 | 7 | 0.222 |
| **Gas** | **Filtered** | 95% | 6,714 | 23 | 0.709 | 8,493 | 23 | 0.709 |
| **Gas** | **Filtered** | 99% | 9,511 | 6 | 0.425 | 15,623 | 4 | 0.898 |
| Historical simulation | Plain | 95% | 12,175 | 27 | 0.223 | 12,751 | 35 | 0.005 |
| Historical simulation | Plain | 99% | 17,725 | 11 | 0.006 | 19,091 | 9 | 0.045 |
| Historical simulation | Filtered | 95% | 13,261 | 23 | 0.709 | 14,633 | 20 | 0.770 |
| Historical simulation | Filtered | 99% | 20,417 | 5 | 0.726 | 21,291 | 4 | 0.898 |

- **Buyer.** With CW the plain 95% VaR is 43% lower than with Ridge A, but the plain 99% VaR is broken on 12 days
  instead of 4.3. CW's daily errors grew from a standard deviation of about 2,700 EUR in the summer of 2025 to 7,700
  in the autumn of 2026, so a VaR from the last 365 days rests mostly on calmer days. The filtered VaR follows the
  volatility and passes for every forecast, though it is cautious for Ridge A at 99%, with a single day above it.
- **Seller.** The models miss sudden spikes, and spikes go up: CW's worst day cost the seller 22,200 EUR and the buyer
  18,600. As the models also forecast too low while prices rose, the plain 95% VaR fails for every forecast, with up
  to 44 days instead of 21.3. The filtered VaR passes for every forecast except Ridge A at 99%.
- **Gas model.** Its errors are balanced, with 23 days above the filtered 95% VaR on both sides, and the filtered VaR
  passes on both sides at both levels. The correction brings CW close to this: 22 days for the buyer and 27 for the
  seller, against 15 and 29 before it.

On the validation period, January to September 2025, the filtered VaR passed for all forecasts on both sides.
Moving the weekly retraining by a few days changes the days above the plain 99% VaR by one or two, which shows how few
days the test at 99% rests on.

**Risk at the end of the test period**, in EUR per day. The plain numbers use the 365 days up to 30 November 2026. The
filtered numbers are for 1 December 2026, scaled to the high volatility at the end of November:

| Forecast | Side | Average result | Plain VaR 99% | Plain ES 99% | Filtered VaR 95% | Filtered ES 95% | Filtered VaR 99% | Filtered ES 99% |
|---|---|---|---|---|---|---|---|---|
| Ridge A | Buyer | 2,279 | 15,774 | 18,063 | 14,597 | 19,659 | 21,392 | 26,587 |
| Ridge A | Seller | -2,279 | 22,568 | 27,493 | 19,816 | 26,773 | 29,757 | 35,114 |
| LightGBM C | Buyer | 1,211 | 16,323 | 19,458 | 17,623 | 22,275 | 26,858 | 29,128 |
| LightGBM C | Seller | -1,211 | 22,815 | 26,424 | 18,726 | 26,098 | 29,836 | 36,345 |
| CW | Buyer | 1,083 | 9,967 | 13,916 | 11,221 | 13,371 | 14,390 | 16,143 |
| CW | Seller | -1,083 | 16,815 | 18,843 | 15,061 | 20,787 | 25,291 | 29,331 |
| Gas | Buyer | 290 | 9,959 | 12,682 | 10,584 | 13,685 | 15,719 | 17,548 |
| Gas | Seller | -290 | 13,784 | 15,194 | 12,878 | 17,120 | 19,791 | 26,170 |

A better forecast lowers the buyer's risk more than the seller's, as the models miss the spikes. The gas model lowers
the seller's filtered 99% VaR from 25,291 to 19,791 EUR, and leaves the seller with about 25% more risk than the buyer.

### Quarter-hour forecasts

Since 1 October 2025 the day-ahead price is set for every quarter-hour. The models forecast the hourly average, which
they can learn from all years, and `elpris.quarters` turns every hourly forecast into four quarter-hour forecasts. It
adds two parts that both sum to zero within the hour, so the hourly average and the risk measures do not change:

- **Ramp:** a straight line through the forecasts of the hours before and after, so the quarters rise into a peak and
  fall out of it. The last hour of the day only looks back.
- **Profile:** the average shape of the same hour and quarter over the last 7 days.

The weight of each part is fitted by least squares on the quarter-hour prices of all earlier days and refitted every
week. The first fit needs 21 days, so the test starts on 29 October 2025. Mean absolute error against the quarter-hour
prices in EUR/MWh:

| Forecast | CW: DK1 | CW: DK2 | Gas: DK1 | Gas: DK2 |
|---|---|---|---|---|
| Hourly forecast, the same in all four quarters | 22.1 | 23.5 | 21.1 | 22.5 |
| + 7-day profile | 21.2 | 22.7 | 20.2 | 21.6 |
| + ramp and profile | 21.1 | 22.5 | 20.0 | 21.4 |
| Perfect hourly forecast, the same in all four quarters | 7.1 | 7.6 | 7.1 | 7.6 |

The layer removes about 5% of the error, mostly through the profile. For CW the weights end at 1.23 for the ramp and
0.47 for the profile: the quarters move more than a straight line, and only about half of last week's shape repeats. Most of
the error is still in the hourly level, so a better hourly forecast is worth far more than a better shape.

The same layer is put on every model, and the quarter forecasts are saved for the dashboard and the live test. Against
the quarter-hour prices, with the price of the same quarter yesterday as the baseline:

| Model | DK1 | DK2 |
|---|---|---|
| Yesterday's price, same quarter | 33.4 | 35.5 |
| LightGBM C | 28.3 | 29.9 |
| CW | 21.1 | 22.5 |
| CW without flow-based | 21.1 | 22.5 |
| **Gas** | **20.0** | **21.4** |
| Gas without flow-based | 20.1 | 21.6 |

**Training on quarter-hours.** `elpris.quarter_experiment` tests two ways of learning more from the quarter-hour
prices with the gas model, all without the correction per hour. There are no quarter-hour prices before the test period, so the choice is made on its
first two months, 29 October to 31 December 2025, and January to November 2026 is the test:

- **Trained on quarter-hours:** the model itself gets one row per quarter-hour, with the quarter-hour price as the
  target where it exists and the hourly price before. It also gets the quarter, a flag for the quarter-hour market,
  the price of the same quarter yesterday and the weather forecasts interpolated to each quarter.
- **Shape model:** LightGBM learns the shape inside the hour from the quarter-hour prices alone, with the ramp, the
  profile, yesterday's shape in the area and in Germany, and how fast the wind and solar forecasts change.

| Forecast | Validation DK1 | Validation DK2 | Test DK1 | Test DK2 |
|---|---|---|---|---|
| Hourly forecast, flat | 14.02 | 15.57 | 22.53 | 23.75 |
| **Ramp and profile** (`elpris.quarters`) | 13.64 | 15.16 | **21.36** | 22.64 |
| Shape model | 13.60 | 15.12 | 21.42 | 22.68 |
| Trained on quarter-hours | 13.84 | 15.60 | 21.90 | 22.96 |
| Trained on quarter-hours, its hourly average + ramp and profile | 13.51 | 15.36 | 21.42 | **22.57** |

Training the whole model on quarter-hours is worse in both periods. It has only one year of quarter-hour prices
against three years of hours, and learning the level and the shape at once seems to cost more than it gains. The shape
model was 0.04 EUR/MWh better on the validation period, too little to replace two weights with a tree model, and it
is 0.04-0.06 worse in the test. The ramp and profile are therefore kept. JAO publishes the flow-based limits per
quarter-hour, but from October 2025 to November 2026 they never changed within an hour, so they say nothing about
the shape.

### Trading between DK1 and Great Britain

Since Brexit, Great Britain is outside the coupled European day-ahead market. Capacity on Viking Link, the 1.4 GW cable
between DK1 and Great Britain, is sold in a daily auction at JAO. `elpris.trade` tests a simple rule in every hour:

1. Expect the spread: the British price minus the DK1 forecast, after costs.
2. Bid that value for 1 MW of capacity towards the expensive area, so the trader never pays more than it expects to earn.
3. The bid wins if it is at least the auction price, and then pays the auction price.
4. Buy 1 MW in the cheap area and sell what arrives in the expensive one, at the actual day-ahead prices.

Two costs come on top of the capacity price:

- **Losses.** Viking Link loses [3.7%](https://www.viking-link.com/auction-faqs) of the power, so 1 MW bought in DK1
  delivers 0.963 MW in Great Britain.
- **CBAM.** Since 1 January 2026, power imported into the EU from Great Britain pays the EU's carbon border charge:
  0.430 t CO2/MWh times the carbon price, minus the carbon price already paid in the UK. Two levels are tested:
  - **UK ETS deducted:** 0.430 × (82.32 − 67.93) = 6.19 EUR/MWh, with the CBAM certificate price for the third quarter
    of 2026 ([CBAM Guide](https://cbamguide.com/news/2026-10-05-q3-2026-cbam-certificate-price/)) and the UK ETS price
    of 58.15 GBP/t ([Fastmarkets](https://www.fastmarkets.com/insights/uk-cbam-to-cost-far-less-than-eus-for-most-importers-raising-re-routing-risk-as-ets-links-agreed/)).
  - **Market view:** 1.70 EUR/MWh, the discount that capacity prices towards the EU have shown since January 2026
    ([KYOS](https://www.kyos.com/pricing-of-cbam-ambiguity/)).

  If the UK's Carbon Price Support can also be deducted, the charge is zero, which is the test with losses only. This
  had not been settled by November 2026. A link between the UK and EU carbon markets is expected to remove the charge
  from 2028.

The bids close at 09:50 the day before, before both day-ahead auctions, so a trader knows neither price. The project
has no British forecast, so the first test assumes the British price is known. This flatters the strategy and only
measures what the DK1 forecast is worth. The second test uses yesterday's British price, which a trader would know.

Result in EUR for 1 MW, 1 October 2025 to 30 November 2026 (10,219 hours):

| British price | DK1 forecast | No losses or CBAM | Losses | Losses, CBAM 1.70 | Losses, CBAM 6.19 |
|---|---|---|---|---|---|
| Known | Actual DK1 price (upper limit) | 96,939 | 62,007 | 59,223 | 54,109 |
| Known | **CW** | **33,465** | **-1,311** | **-4,223** | **-9,435** |
| Known | CW without flow-based limits | 32,899 | -1,880 | -4,339 | -9,659 |
| Known | Gas | 34,522 | 1,855 | -892 | -6,264 |
| Known | Gas without flow-based limits | 33,632 | 234 | -2,613 | -8,056 |
| Known | Yesterday's DK1 price | -13,186 | -42,528 | -45,033 | -50,581 |
| Yesterday's | Actual DK1 price | 30,343 | -2,927 | -5,373 | -7,825 |
| Yesterday's | CW | 8,946 | -23,814 | -25,675 | -29,565 |
| Yesterday's | Gas | 8,967 | -21,849 | -23,364 | -28,065 |
| Yesterday's | Yesterday's DK1 price | -21,883 | -41,325 | -39,934 | -36,296 |

95% intervals with the British price known, from resampling whole days 2,000 times:

| Forecast | No losses or CBAM | Losses | Losses, CBAM 1.70 | Losses, CBAM 6.19 |
|---|---|---|---|---|
| CW | 24,400 to 42,800 | -10,400 to 7,600 | -13,100 to 5,200 | -18,200 to -800 |
| Gas | 26,100 to 43,700 | -6,400 to 10,700 | -9,400 to 7,300 | -14,300 to 2,600 |

- **The capacity price takes the spread.** Other traders bid for the same capacity and allow for the losses. Towards
  Britain the average capacity price was 12.1 EUR/MWh, against an average value of 14.1 after losses and 16.5 before.
- **The winner's curse.** The trader wins the hours where its forecast of the spread is higher than the other
  bidders', which are often hours where it is too high. More than half of the hours won lose money. Even a perfect DK1
  forecast loses money when the British price has to be guessed from yesterday.
- **A good DK1 forecast still matters.** With the British price known, CW and the gas model lose far less than
  yesterday's DK1 price, and the versions without flow-based limits, which are always known when the bids close, do
  as well. CBAM costs 2,700 to 8,100 EUR, much less than the losses.

#### A safety margin against the winner's curse

The trader can bid the expected value minus a margin, so it only wins capacity when it expects clearly more than the
auction price. Margins from 0 to 80 EUR/MWh were tried on January 2024 to September 2025, with losses only as CBAM had
not started, and the best was used unchanged in the test period:

| Forecast | British price | Margin | Validation result | Test: losses | Test: CBAM 1.70 | Test: CBAM 6.19 | Hours won | 95% interval, CBAM 1.70 |
|---|---|---|---|---|---|---|---|---|
| CW | Known | 0 | 9,274 | -1,311 | -4,223 | -9,435 | 7,340 | |
| CW | Known | **14** | 20,782 | **7,176** | **5,383** | **2,506** | 3,446 | -2,500 to 14,100 |
| CW | Yesterday's | 0 | -26,709 | -23,814 | -25,675 | -29,565 | 7,133 | |
| CW | Yesterday's | **39** | 7,634 | **1,647** | **1,478** | **1,509** | 1,089 | -4,100 to 7,600 |
| Gas | Known | 0 | 12,371 | 1,855 | -892 | -6,264 | 7,089 | |
| Gas | Known | **18** | 21,453 | **10,301** | **8,729** | **6,119** | 2,502 | 1,900 to 15,700 |
| Gas | Yesterday's | 0 | -25,387 | -21,849 | -23,364 | -28,065 | 7,047 | |
| Gas | Yesterday's | **35** | 6,513 | **1,058** | **709** | **434** | 1,287 | -6,100 to 7,400 |

Hours won are for CBAM at 1.70.

![Cumulative result of trading 1 MW over Viking Link](figures/viking_trading.png)

*Left: what the costs take without a margin. Middle: a perfect DK1 forecast still needs the British price. Right: the
margin chosen on the validation period, for CW and the gas model.*

- **With the British price known, the margin turns the loss into a small profit.** It bids in less than half as many
  hours and avoids most of the hours where the forecast was too optimistic.
- **With yesterday's British price, the margin mostly stops the trading.** 1,100 to 1,300 of 10,219 hours are left, and
  the result is close to zero. That beats losing 23,000 to 26,000 EUR, but it is not a strategy.
- **The profit is one month.** With the British price known and CBAM at 1.70, May 2026 earned 10,000 EUR for CW and 9,800
  for Gas, more than the whole profit. All the other months together lost money. CW lost 5,800 EUR from September to
  November 2026.
- **Most results cannot be told apart from zero.** The gas model with the British price known is the only one with an
  interval above zero with CBAM at 1.70. But it is the best of several settings tried on the same test period, it rests
  on that one month, and it needs the British price. It shows what the DK1 forecast is worth rather than a tradable
  strategy.

To trade on Viking Link, a trader would need a British forecast as good as the DK1 forecast, and an edge over the other
bidders after losses. The trader is assumed too small to move prices. Fees, collateral, cable faults after the auction
and the British auction at EPEX are left out.

## Limitations

- **The fixed price is not a market price.** The models forecast too low on average in the last year as prices rose,
  so the buyer earns 300 to 2,300 EUR per day on paper and the seller loses the same. This is a model error, not a
  trading result, and it lowers the buyer's VaR and raises the seller's.
- **Few extreme days.** Only about four days above the 99% VaR are expected, so the Kupiec test is weak. It does not
  test whether bad days cluster, and Expected Shortfall is not backtested. The filtered VaR uses one fixed decay.
- **One gas episode.** The gas model was chosen on a calm period and gains in a single rise in gas prices.
- **The correction follows a spike too long.** One extreme day moves the corrected forecasts for four weeks, which made
  them worse in the first half of December 2026.
- **Flow-based data.** JAO only shows when a value was last changed. No value in the samples changed after 12:00, but
  later corrections cannot be ruled out. The DK1-Germany border is not flow-based and only enters as an HVDC link.
- **Weather data.** Open-Meteo's free API is for non-commercial use, and its mix of weather models changed during the
  test period. The places were chosen by hand, and the inputs are wind and radiation, not power production.
- **Missing inputs.** The models do not use demand forecasts or outages.
- **Quarter-hours from one year.** The shape inside the hour can only be learnt from the quarter-hour prices since
  October 2025, and there was no period before the test to choose the method on. The risk measures and the trading
  test use the hourly average, as the positions buy the same amount in all four quarters and Viking Link's capacity
  is sold per hour.
- **No live record yet.** All results are backtests. The live test below started on 13 December 2026, and until it
  has run for some weeks it is not shown that every input is available in time every day.

## Run it

### In the browser

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kristofferbarca-hue/power-price-risk/blob/main/notebooks/run_project.ipynb)

The notebook in Google Colab, which requires a Google account, runs every step with explanations: download the data,
run the tests, compare the forecasts, measure the risk and draw the figures. Choose **Run all**.

### On your own computer

Requires [conda](https://docs.conda.io). From the project folder:

```bash
conda env create -f environment.yml
conda activate elpris
python -m elpris.build
pytest
```

`elpris.build` downloads all data and creates `data/elpris.db`. The first run takes about ten minutes, mostly because
JAO allows two days per request. Later runs only fetch the days since the last run, plus two days in case they were
corrected, and take seconds. Delete `data/elpris.db` to download everything again.

Reproduce the results:

```bash
python -m elpris.models
python -m elpris.risk
python -m elpris.backtest
python -m elpris.plots
python -m elpris.quarters
python -m elpris.trade
python -m elpris.dashboard
```

| Command | Does | Time |
|---|---|---|
| `elpris.models` | Trains all models in parallel and saves the forecasts | About 2 minutes on 10 cores |
| `elpris.risk` | VaR and ES at the end of the test period | Seconds |
| `elpris.backtest` | VaR backtest and the figure at the top | Seconds |
| `elpris.plots` | Error and feature-importance figures | Seconds |
| `elpris.quarters` | Quarter-hour forecasts of every model | Seconds |
| `elpris.trade` | Viking Link trading, trains its own DK1 models | About a minute |
| `elpris.dashboard` | One HTML page with all results, see below | Seconds |

The number of cores does not change the results, but they can change slightly if Energinet corrects old data.

Two experiments are optional. The full flow-based domain downloads about 75 MB from JAO, which takes about an hour
the first time, and training on quarter-hours takes about three minutes:

```bash
python -m elpris.domain_experiment
```

```bash
python -m elpris.quarter_experiment
```

The experiment with the price peaks takes about two minutes:

```bash
python -m elpris.peak_experiment
```

### Dashboard

`elpris.dashboard` collects what the other commands saved in one page, `data/dashboard.html`, which opens in any
browser without a server. It has four tabs:

- **Live test:** the error of each saved live forecast per day, and the price against the forecasts on the last chosen day.
- **Forecasts:** the error of every model in the test period, per day and per time of day, in DK1 or DK2.
- **Risk:** the daily error against the VaR of the buyer and the seller, for any forecast, method and level, and a
  Kupiec test of every VaR.
- **Trading:** the cumulative result on Viking Link for every forecast, British price, cost setting and margin.

The first two can be shown per hour or per quarter-hour. Every tab has a period filter, from all days down to a single day, and the arrows step to the period before or after.
All numbers and charts are calculated again for the chosen days. With 14 days or fewer, the forecast tab also shows the
price against the forecasts for every hour or quarter-hour.

Every chart has a table view, and the page follows the system's light or dark mode. Run `elpris.dashboard` again after
`elpris.live` to update the live tab.

### Live test

Every morning before 09:50, `snapshot` saves tomorrow's Open-Meteo forecasts, THE's preliminary gas table, and the
price forecasts of CW, the gas model and the gas model without flow-based limits in `data/live/`, per hour and per
quarter-hour, with the time they were made. The quarter-hour layer uses the weights fitted on the backtest. The forecasts for 14 to
17 December 2026 were made before the correction per hour was added. `compare`
checks the saved weather forecasts against the archive, and `score` gives the error of the price forecasts per hour
and per quarter-hour once the prices are known, and whether they were made before the bids closed:

```bash
python -m elpris.live snapshot
python -m elpris.live compare
python -m elpris.live score
```

## Structure

| Path | Content |
|---|---|
| `src/elpris/` | Downloads, database, models, risk measures, backtest, quarter-hour layer, trading, live test and dashboard |
| `sql/` | Tables for the models and checks of the data |
| `notebooks/` | The whole project step by step with explanations |
| `tests/` | Tests of data, features, models, risk measures, trading and leakage from the future |
| `figures/` | The figures above |
