"""
Translate the Prophet forecast into inventory recommendations: a safety-stock
buffer sized to each store's forecast error, so under-stock risk is
quantified rather than guessed.

Reorder point = forecasted demand over the horizon + safety stock, where
safety stock = z * forecast RMSE * sqrt(horizon_days). This is the standard
newsvendor-style buffer: z=1.65 targets ~95% service level (accepting stockout
in ~1 week out of 20).
"""
import pandas as pd
import numpy as np

OUTPUT_DIR = "../output"
Z_SCORE_95 = 1.65

forecast_df = pd.read_csv(f"{OUTPUT_DIR}/forecast_detail.csv", parse_dates=["Date"])

rows = []
for store_id, g in forecast_df.groupby("Store"):
    g = g.sort_values("Date")
    residuals = g["Actual"] - g["Prophet"]
    rmse = np.sqrt((residuals ** 2).mean())

    next_week_forecast = g["Prophet"].tail(7).sum()
    safety_stock = Z_SCORE_95 * rmse * np.sqrt(7)
    reorder_point = next_week_forecast + safety_stock

    rows.append({
        "Store": store_id,
        "forecast_rmse": round(rmse, 1),
        "next_7d_forecast_units": round(next_week_forecast, 0),
        "safety_stock_units": round(safety_stock, 0),
        "reorder_point_units": round(reorder_point, 0),
        "safety_stock_pct_of_forecast": round(safety_stock / next_week_forecast * 100, 1),
    })

rec_df = pd.DataFrame(rows).sort_values("Store")
rec_df.to_csv(f"{OUTPUT_DIR}/inventory_recommendations.csv", index=False)
print(rec_df.to_string(index=False))
