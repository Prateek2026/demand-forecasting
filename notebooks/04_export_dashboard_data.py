"""Export CSVs for the Power BI dashboard: model comparison and forecast-vs-actual."""
import pandas as pd

OUTPUT_DIR = "../output"
DASHBOARD_DIR = "../dashboard_data"

model_comparison = pd.read_csv(f"{OUTPUT_DIR}/model_comparison.csv")
forecast_detail = pd.read_csv(f"{OUTPUT_DIR}/forecast_detail.csv")
inventory = pd.read_csv(f"{OUTPUT_DIR}/inventory_recommendations.csv")

model_comparison.to_csv(f"{DASHBOARD_DIR}/model_comparison.csv", index=False)
forecast_detail.to_csv(f"{DASHBOARD_DIR}/forecast_vs_actual.csv", index=False)
inventory.to_csv(f"{DASHBOARD_DIR}/inventory_recommendations.csv", index=False)

print("Exported 3 CSVs to dashboard_data/")
