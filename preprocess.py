"""
preprocess.py
-------------
Loads the Superstore dataset and prepares time-series dataframes
for Prophet and XGBoost training.
"""

import pandas as pd
import numpy as np


def load_data(filepath: str) -> pd.DataFrame:
    """Load raw Superstore CSV and parse dates."""
    df = pd.read_csv(filepath, encoding="latin-1")
    df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")

    # Superstore uses 'order_date' — handle both MM/DD/YYYY and YYYY-MM-DD
    df["order_date"] = pd.to_datetime(df["order_date"])
    return df


def aggregate_daily_sales(df: pd.DataFrame, category: str = "All") -> pd.DataFrame:
    """
    Aggregate sales to daily level.
    If category != 'All', filter to that product category first.
    Returns a DataFrame with columns [ds, y] ready for Prophet.
    """
    if category != "All":
        df = df[df["category"] == category]

    daily = (
        df.groupby("order_date")["sales"]
        .sum()
        .reset_index()
        .rename(columns={"order_date": "ds", "sales": "y"})
        .sort_values("ds")
    )

    # Fill missing dates with 0 (store was open but no sales)
    full_range = pd.date_range(daily["ds"].min(), daily["ds"].max(), freq="D")
    daily = daily.set_index("ds").reindex(full_range, fill_value=0).reset_index()
    daily.columns = ["ds", "y"]
    return daily


def add_xgb_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Engineer time-based features for XGBoost from a [ds, y] DataFrame.
    Features: year, month, day, day_of_week, quarter, week_of_year,
              lag_7, lag_14, lag_30, rolling_mean_7, rolling_mean_30
    """
    df = df.copy()
    df["year"]         = df["ds"].dt.year
    df["month"]        = df["ds"].dt.month
    df["day"]          = df["ds"].dt.day
    df["day_of_week"]  = df["ds"].dt.dayofweek
    df["quarter"]      = df["ds"].dt.quarter
    df["week_of_year"] = df["ds"].dt.isocalendar().week.astype(int)

    # Lag features
    df["lag_7"]  = df["y"].shift(7)
    df["lag_14"] = df["y"].shift(14)
    df["lag_30"] = df["y"].shift(30)

    # Rolling mean features
    df["rolling_mean_7"]  = df["y"].shift(1).rolling(7).mean()
    df["rolling_mean_30"] = df["y"].shift(1).rolling(30).mean()

    return df


XGB_FEATURES = [
    "year", "month", "day", "day_of_week", "quarter", "week_of_year",
    "lag_7", "lag_14", "lag_30", "rolling_mean_7", "rolling_mean_30"
]
