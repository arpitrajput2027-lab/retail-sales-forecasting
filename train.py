"""
train.py
--------
Trains Prophet and XGBoost models on Superstore daily sales data.
Saves trained models to the /models directory.

Usage:
    python train.py --data data/superstore.csv --category All --horizon 90
"""

import argparse
import os
import pickle
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error
from xgboost import XGBRegressor
from prophet import Prophet

from preprocess import load_data, aggregate_daily_sales, add_xgb_features, XGB_FEATURES


# ─────────────────────────────────────────────
# Evaluation helper
# ─────────────────────────────────────────────

def evaluate(y_true, y_pred, model_name: str) -> dict:
    mae  = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mape = np.mean(np.abs((y_true - y_pred) / (y_true + 1e-9))) * 100
    print(f"\n{'─'*40}")
    print(f"  {model_name} Evaluation")
    print(f"{'─'*40}")
    print(f"  MAE  : {mae:,.2f}")
    print(f"  RMSE : {rmse:,.2f}")
    print(f"  MAPE : {mape:.2f}%")
    return {"model": model_name, "MAE": mae, "RMSE": rmse, "MAPE": mape}


# ─────────────────────────────────────────────
# Prophet
# ─────────────────────────────────────────────

def train_prophet(daily: pd.DataFrame, horizon: int, models_dir: str) -> dict:
    """Train Facebook Prophet with US holidays and weekly/yearly seasonality."""
    split_idx = int(len(daily) * 0.85)
    train_df  = daily.iloc[:split_idx]
    test_df   = daily.iloc[split_idx:]

    model = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=True,
        daily_seasonality=False,
        seasonality_mode="multiplicative",
        changepoint_prior_scale=0.05,
    )
    model.add_country_holidays(country_name="US")
    model.fit(train_df[["ds", "y"]])

    # In-sample validation
    future_test = model.make_future_dataframe(periods=len(test_df))
    forecast    = model.predict(future_test)
    y_pred_test = forecast.iloc[split_idx:]["yhat"].values
    y_true_test = test_df["y"].values

    metrics = evaluate(y_true_test, y_pred_test, "Prophet")

    # Retrain on full data for deployment
    model_full = Prophet(
        yearly_seasonality=True,
        weekly_seasonality=True,
        daily_seasonality=False,
        seasonality_mode="multiplicative",
        changepoint_prior_scale=0.05,
    )
    model_full.add_country_holidays(country_name="US")
    model_full.fit(daily[["ds", "y"]])

    # Save
    path = os.path.join(models_dir, "prophet_model.pkl")
    with open(path, "wb") as f:
        pickle.dump(model_full, f)
    print(f"\n  Prophet model saved → {path}")

    return metrics


# ─────────────────────────────────────────────
# XGBoost
# ─────────────────────────────────────────────

def train_xgboost(daily: pd.DataFrame, horizon: int, models_dir: str) -> dict:
    """Train XGBoost with time-series features."""
    df = add_xgb_features(daily).dropna()

    split_idx = int(len(df) * 0.85)
    train_df  = df.iloc[:split_idx]
    test_df   = df.iloc[split_idx:]

    X_train = train_df[XGB_FEATURES]
    y_train = train_df["y"]
    X_test  = test_df[XGB_FEATURES]
    y_test  = test_df["y"]

    model = XGBRegressor(
        n_estimators=500,
        learning_rate=0.05,
        max_depth=5,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        early_stopping_rounds=50,
        eval_metric="rmse",
    )
    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        verbose=False,
    )

    y_pred = model.predict(X_test)
    metrics = evaluate(y_test.values, y_pred, "XGBoost")

    # Save model + last known data (needed for recursive forecasting)
    path = os.path.join(models_dir, "xgb_model.pkl")
    with open(path, "wb") as f:
        pickle.dump({"model": model, "last_data": daily}, f)
    print(f"  XGBoost model saved → {path}")

    return metrics


# ─────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data",     default="data/superstore.csv")
    parser.add_argument("--category", default="All",
                        choices=["All", "Furniture", "Office Supplies", "Technology"])
    parser.add_argument("--horizon",  type=int, default=90,
                        help="Forecast horizon in days")
    args = parser.parse_args()

    os.makedirs("models", exist_ok=True)

    print(f"\n{'═'*40}")
    print(f"  Superstore Sales Forecasting")
    print(f"  Category : {args.category}")
    print(f"  Horizon  : {args.horizon} days")
    print(f"{'═'*40}")

    # Load & aggregate
    df    = load_data(args.data)
    daily = aggregate_daily_sales(df, category=args.category)
    print(f"\n  Date range : {daily['ds'].min().date()} → {daily['ds'].max().date()}")
    print(f"  Total days : {len(daily)}")

    # Train both models
    prophet_metrics = train_prophet(daily, args.horizon, "models")
    xgb_metrics     = train_xgboost(daily, args.horizon, "models")

    # Save metrics for Streamlit display
    metrics_df = pd.DataFrame([prophet_metrics, xgb_metrics])
    metrics_df.to_csv("models/metrics.csv", index=False)

    print(f"\n{'═'*40}")
    print("  Training complete. Run the app with:")
    print("  streamlit run app.py")
    print(f"{'═'*40}\n")


if __name__ == "__main__":
    main()
