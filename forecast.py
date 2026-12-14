"""
forecast.py
-----------
Inference helpers used by app.py.
Loads saved models and generates future forecasts.
"""

import pickle
import numpy as np
import pandas as pd

from preprocess import add_xgb_features, XGB_FEATURES


def load_prophet(path: str = "models/prophet_model.pkl"):
    with open(path, "rb") as f:
        return pickle.load(f)


def load_xgboost(path: str = "models/xgb_model.pkl"):
    with open(path, "rb") as f:
        return pickle.load(f)


def prophet_forecast(model, periods: int) -> pd.DataFrame:
    """
    Generate a forecast DataFrame from a trained Prophet model.
    Returns columns: ds, yhat, yhat_lower, yhat_upper
    """
    future   = model.make_future_dataframe(periods=periods, freq="D")
    forecast = model.predict(future)
    return forecast[["ds", "yhat", "yhat_lower", "yhat_upper"]].tail(periods)


def xgb_forecast(xgb_bundle: dict, periods: int) -> pd.DataFrame:
    """
    Recursive multi-step forecast using XGBoost.
    Uses the last known data window to iteratively predict future days.
    """
    model     = xgb_bundle["model"]
    history   = xgb_bundle["last_data"].copy()

    preds = []
    last_date = history["ds"].max()

    for i in range(1, periods + 1):
        next_date = last_date + pd.Timedelta(days=i)

        # Build a single-row feature frame
        row = pd.DataFrame({"ds": [next_date], "y": [np.nan]})
        full = pd.concat([history, row], ignore_index=True)
        full = add_xgb_features(full)
        feat_row = full.iloc[[-1]][XGB_FEATURES]

        pred = model.predict(feat_row)[0]
        pred = max(pred, 0)   # sales can't be negative

        preds.append({"ds": next_date, "yhat": pred})

        # Append prediction to history so next step uses it as a lag
        history = pd.concat(
            [history, pd.DataFrame({"ds": [next_date], "y": [pred]})],
            ignore_index=True
        )

    return pd.DataFrame(preds)
