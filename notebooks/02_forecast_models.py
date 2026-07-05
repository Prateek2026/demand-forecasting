"""
Forecast daily sales per store: naive seasonal baseline vs. Prophet.

Baseline: seasonal naive (sales = same day-of-week's value from 1 week prior).
This is the right naive baseline for daily retail data -- weekly seasonality
dominates (weekday/weekend pattern), so a plain last-value or lag-1 baseline
would be trivially bad and inflate Prophet's apparent lift.

Test window: last 6 weeks (42 days) of each store's history, matching the
6-week-ahead horizon a store manager would actually plan inventory around.
"""
import pandas as pd
import numpy as np
from prophet import Prophet
import logging

logging.getLogger("cmdstanpy").setLevel(logging.WARNING)
logging.getLogger("prophet").setLevel(logging.WARNING)

OUTPUT_DIR = "../output"
TEST_DAYS = 42

df = pd.read_csv(f"{OUTPUT_DIR}/selected_stores_daily_sales.csv", parse_dates=["Date"])

def seasonal_naive_forecast(history: pd.DataFrame, horizon_dates: pd.DatetimeIndex) -> pd.Series:
    lookup = history.set_index("Date")["Sales"]
    preds = []
    for d in horizon_dates:
        lag_date = d - pd.Timedelta(days=7)
        preds.append(lookup.get(lag_date, np.nan))
    return pd.Series(preds, index=horizon_dates)

def mae(actual, pred):
    return np.mean(np.abs(actual - pred))

def mape(actual, pred):
    mask = actual != 0
    return np.mean(np.abs((actual[mask] - pred[mask]) / actual[mask])) * 100

results = []
forecast_rows = []

for store_id, g in df.groupby("Store"):
    g = g.sort_values("Date").reset_index(drop=True)
    cutoff = g["Date"].max() - pd.Timedelta(days=TEST_DAYS)
    train_g = g[g["Date"] <= cutoff]
    test_g = g[g["Date"] > cutoff]

    # --- Seasonal naive baseline ---
    # Lag lookup uses g (train+test), not just train_g: forecasting day t only
    # ever needs day t-7, which is always in the past relative to t, so this
    # isn't leakage -- it's the standard rolling seasonal-naive definition.
    naive_pred = seasonal_naive_forecast(g, test_g["Date"])
    naive_mae = mae(test_g["Sales"].values, naive_pred.values)
    naive_mape = mape(test_g["Sales"].values, naive_pred.values)

    # --- Prophet ---
    prophet_train = train_g.rename(columns={"Date": "ds", "Sales": "y"})[["ds", "y"]]
    m = Prophet(weekly_seasonality=True, yearly_seasonality=True, daily_seasonality=False)
    m.fit(prophet_train)

    future = test_g.rename(columns={"Date": "ds"})[["ds"]]
    fc = m.predict(future)
    prophet_pred = fc["yhat"].values
    prophet_mae = mae(test_g["Sales"].values, prophet_pred)
    prophet_mape = mape(test_g["Sales"].values, prophet_pred)

    results.append({
        "Store": store_id,
        "naive_mae": naive_mae, "naive_mape": naive_mape,
        "prophet_mae": prophet_mae, "prophet_mape": prophet_mape,
        "mae_improvement_pct": (naive_mae - prophet_mae) / naive_mae * 100,
    })

    for date, actual, np_, pp_ in zip(test_g["Date"], test_g["Sales"], naive_pred.values, prophet_pred):
        forecast_rows.append({
            "Store": store_id, "Date": date, "Actual": actual,
            "Naive": np_, "Prophet": pp_,
        })

    print(f"Store {store_id}: naive MAE={naive_mae:.0f} ({naive_mape:.1f}%), "
          f"prophet MAE={prophet_mae:.0f} ({prophet_mape:.1f}%)")

results_df = pd.DataFrame(results)
forecast_df = pd.DataFrame(forecast_rows)

results_df.to_csv(f"{OUTPUT_DIR}/model_comparison.csv", index=False)
forecast_df.to_csv(f"{OUTPUT_DIR}/forecast_detail.csv", index=False)

print("\n=== Summary across stores ===")
print(results_df.describe())
print(f"\nAvg naive MAPE: {results_df['naive_mape'].mean():.1f}%")
print(f"Avg prophet MAPE: {results_df['prophet_mape'].mean():.1f}%")
print(f"Avg MAE improvement: {results_df['mae_improvement_pct'].mean():.1f}%")
