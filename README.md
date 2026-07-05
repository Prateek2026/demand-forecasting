# Demand Forecasting & Inventory Recommendations

Daily sales forecasting for retail stores, benchmarked against a seasonal
naive baseline, translated into reorder-point inventory recommendations.

## Business question

Can a time-series model meaningfully beat a naive "same day last week"
forecast, and if so, how much safety stock does a store actually need to
avoid stockouts at a given service level?

## Data

[Rossmann Store Sales](https://www.kaggle.com/competitions/rossmann-store-sales)
(via public fast.ai mirror): daily sales for 1,115 German drug stores,
Jan 2013–Jul 2015.

## Method

1. **Data prep** (`notebooks/01_data_prep.py`) — drop closed-store days
   (zero sales on closed days is a calendar artifact, not a demand signal).
   Selected the top 5 stores by total sales within StoreType 'a' (the most
   common type, ~55% of stores) to keep results representative rather than
   cherry-picking an outlier store.
2. **Baseline** — seasonal naive: forecast = actual sales from the same
   weekday 7 days prior. This is the correct naive baseline for daily retail
   data, where weekly seasonality (weekday/weekend pattern) dominates; a
   plain lag-1 baseline would be trivially bad and inflate any model's
   apparent lift.
3. **Prophet model** (`notebooks/02_forecast_models.py`) — univariate Prophet
   with weekly + yearly seasonality, trained on all but the last 6 weeks per
   store, evaluated on that 6-week (42-day) holdout — matching the horizon a
   store manager would actually plan inventory around.
4. **Inventory recommendations** (`notebooks/03_inventory_recommendations.py`)
   — reorder point = 7-day forecast + safety stock, where safety stock =
   1.65 × forecast RMSE × √7 (newsvendor-style buffer targeting ~95% service
   level).
5. **Dashboard export** (`notebooks/04_export_dashboard_data.py`) — three
   CSVs for Power BI: model comparison, forecast-vs-actual, inventory recs.

## Result

- Avg seasonal-naive MAPE: **23.4%**, Avg Prophet MAPE: **12.7%**
- Prophet reduces forecast error (MAE) by **~45%** on average across the 5 stores
- Recommended safety stock is **~9–11% of the 7-day forecast**, varying by
  store based on that store's own forecast error (RMSE), not a flat rule of thumb

| Store | Naive MAPE | Prophet MAPE | MAE improvement | Safety stock (% of 7d forecast) |
|-------|-----------|--------------|------------------|----------------------------------|
| 251   | 24.2%     | 14.2%        | 41.7%            | 10.6%                            |
| 513   | 28.6%     | 15.0%        | 47.7%            | 10.9%                            |
| 788   | 25.6%     | 12.9%        | 43.6%            | 9.9%                             |
| 817   | 17.6%     | 9.7%         | 49.5%            | 8.9%                             |
| 1114  | 20.7%     | 12.0%        | 40.5%            | 9.8%                             |

## Recommendation

Replace same-day-last-week planning with Prophet-based forecasts: it cuts
forecast error roughly in half, which directly reduces both overstock
(tied-up capital, markdowns) and stockout risk. Size safety stock per-store
using that store's own forecast RMSE rather than a blanket buffer — stores
with noisier demand (e.g. Store 513, RMSE-driven 10.9% buffer) need
meaningfully more cushion than more predictable ones (Store 817, 8.9%).

## Repo structure

```
data/                 raw Rossmann CSVs (not committed — see .gitignore)
notebooks/            data prep, forecasting, inventory calc, dashboard export
output/               intermediate CSVs (model comparison, forecast detail, recs)
dashboard_data/       final CSVs consumed by the Power BI dashboard
```

## Power BI dashboard

Built from the CSVs in `dashboard_data/`:
1. **Model comparison** — naive vs. Prophet MAPE/MAE by store (bar chart)
2. **Forecast vs. actual** — time series line chart per store over the test window
3. **Inventory recommendations** — reorder point and safety stock by store

## What I'd do differently with more time/data

Add promo/holiday as Prophet regressors (currently univariate for a clean
baseline comparison) and validate the 95% service-level choice against
actual stockout cost vs. holding cost instead of assuming it.
