"""
Load Rossmann train.csv + store.csv, clean, and select stores for forecasting.

Selection: top 5 stores by total historical sales, restricted to StoreType 'a'
(most common type, ~55% of stores) so results generalize to a realistic subset
rather than cherry-picking an outlier store.
"""
import pandas as pd

DATA_DIR = "../data"
OUTPUT_DIR = "../output"

train = pd.read_csv(f"{DATA_DIR}/train.csv", low_memory=False, parse_dates=["Date"])
store = pd.read_csv(f"{DATA_DIR}/store.csv")

# Drop closed days -- zero sales on closed days isn't a demand signal, it's a
# calendar artifact, and would distort both the baseline and Prophet's trend/seasonality.
train = train[train["Open"] == 1].drop(columns=["Open"])

df = train.merge(store[["Store", "StoreType"]], on="Store", how="left")

top_stores = (
    df[df["StoreType"] == "a"]
    .groupby("Store")["Sales"].sum()
    .sort_values(ascending=False)
    .head(5)
    .index.tolist()
)
print("Selected stores (StoreType a, top 5 by total sales):", top_stores)

subset = df[df["Store"].isin(top_stores)][
    ["Store", "Date", "Sales", "Customers", "Promo", "StateHoliday", "SchoolHoliday"]
].sort_values(["Store", "Date"])

subset.to_csv(f"{OUTPUT_DIR}/selected_stores_daily_sales.csv", index=False)
print(subset.shape)
print(subset.groupby("Store")["Date"].agg(["min", "max", "count"]))
