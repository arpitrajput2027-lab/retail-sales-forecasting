"""
app.py
------
Streamlit dashboard for Superstore Sales Forecasting.

Run:
    streamlit run app.py
"""

import os
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from preprocess import load_data, aggregate_daily_sales
from forecast  import load_prophet, load_xgboost, prophet_forecast, xgb_forecast

# ─────────────────────────────────────────────
# Page config
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Superstore Sales Forecast",
    page_icon="📈",
    layout="wide",
)

# ─────────────────────────────────────────────
# Custom CSS — minimal, clean
# ─────────────────────────────────────────────
st.markdown("""
<style>
    .metric-card {
        background: #f0f4ff;
        border-radius: 10px;
        padding: 16px 20px;
        text-align: center;
    }
    .metric-label { font-size: 13px; color: #666; margin-bottom: 4px; }
    .metric-value { font-size: 26px; font-weight: 700; color: #1a3a6b; }
    .metric-sub   { font-size: 12px; color: #888; margin-top: 2px; }
    .section-title { font-size: 18px; font-weight: 600; color: #1a3a6b; margin-bottom: 8px; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# Load data & models (cached)
# ─────────────────────────────────────────────
@st.cache_data
def get_data(category):
    df = load_data("superstore.csv/Sample - Superstore.csv")
    daily = aggregate_daily_sales(df, category=category)
    return daily

@st.cache_resource
def get_models():
    prophet_model = load_prophet("models/prophet_model.pkl")
    xgb_bundle    = load_xgboost("models/xgb_model.pkl")
    return prophet_model, xgb_bundle


# ─────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────
with st.sidebar:
    st.title("⚙️ Settings")
    st.markdown("---")

    category = st.selectbox(
        "Product Category",
        ["All", "Furniture", "Office Supplies", "Technology"],
    )

    horizon = st.slider(
        "Forecast Horizon (days)",
        min_value=30, max_value=365, value=90, step=30,
    )

    model_choice = st.radio(
        "Model",
        ["Prophet", "XGBoost", "Both (compare)"],
        index=2,
    )

    st.markdown("---")
    st.markdown("**About**")
    st.markdown(
        "This app forecasts daily sales from the Superstore dataset "
        "using **Prophet** (Facebook) and **XGBoost** with time-series "
        "feature engineering."
    )


# ─────────────────────────────────────────────
# Header
# ─────────────────────────────────────────────
st.title("📈 Superstore Sales Forecasting")
st.markdown(f"Forecasting **{horizon} days** ahead · Category: **{category}**")
st.markdown("---")

# ─────────────────────────────────────────────
# Check models exist
# ─────────────────────────────────────────────
models_exist = (
    os.path.exists("models/prophet_model.pkl") and
    os.path.exists("models/xgb_model.pkl")
)

if not models_exist:
    st.warning(
        "⚠️ No trained models found. "
        "Run `python train.py --data data/superstore.csv` first."
    )
    st.stop()

# ─────────────────────────────────────────────
# Load
# ─────────────────────────────────────────────
with st.spinner("Loading data and models..."):
    daily                  = get_data(category)
    prophet_model, xgb_bundle = get_models()

# ─────────────────────────────────────────────
# KPI Cards
# ─────────────────────────────────────────────
total_sales    = daily["y"].sum()
avg_daily      = daily["y"].mean()
peak_day       = daily.loc[daily["y"].idxmax(), "ds"].strftime("%b %d, %Y")
peak_sales     = daily["y"].max()
date_range_str = f"{daily['ds'].min().strftime('%b %Y')} – {daily['ds'].max().strftime('%b %Y')}"

c1, c2, c3, c4 = st.columns(4)
with c1:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Total Sales</div>
        <div class="metric-value">${total_sales:,.0f}</div>
        <div class="metric-sub">{date_range_str}</div>
    </div>""", unsafe_allow_html=True)
with c2:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Avg Daily Sales</div>
        <div class="metric-value">${avg_daily:,.0f}</div>
        <div class="metric-sub">per day</div>
    </div>""", unsafe_allow_html=True)
with c3:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Peak Day</div>
        <div class="metric-value">${peak_sales:,.0f}</div>
        <div class="metric-sub">{peak_day}</div>
    </div>""", unsafe_allow_html=True)
with c4:
    st.markdown(f"""
    <div class="metric-card">
        <div class="metric-label">Forecast Horizon</div>
        <div class="metric-value">{horizon}d</div>
        <div class="metric-sub">days ahead</div>
    </div>""", unsafe_allow_html=True)

st.markdown("<br>", unsafe_allow_html=True)


# ─────────────────────────────────────────────
# Historical Sales Chart
# ─────────────────────────────────────────────
st.markdown('<div class="section-title">Historical Daily Sales</div>', unsafe_allow_html=True)

# Show last 365 days for clarity
hist_display = daily.tail(365)
fig_hist = go.Figure()
fig_hist.add_trace(go.Scatter(
    x=hist_display["ds"], y=hist_display["y"],
    mode="lines",
    name="Daily Sales",
    line=dict(color="#2E86C1", width=1.5),
    fill="tozeroy",
    fillcolor="rgba(46,134,193,0.08)",
))

# 30-day rolling average
rolling = hist_display["y"].rolling(30, min_periods=1).mean()
fig_hist.add_trace(go.Scatter(
    x=hist_display["ds"], y=rolling,
    mode="lines",
    name="30-day MA",
    line=dict(color="#E74C3C", width=2, dash="dot"),
))

fig_hist.update_layout(
    height=320,
    margin=dict(l=0, r=0, t=10, b=0),
    legend=dict(orientation="h", yanchor="bottom", y=1.02),
    plot_bgcolor="white",
    yaxis=dict(gridcolor="#f0f0f0", tickprefix="$"),
    xaxis=dict(gridcolor="#f0f0f0"),
)
st.plotly_chart(fig_hist, use_container_width=True)


# ─────────────────────────────────────────────
# Forecast Chart
# ─────────────────────────────────────────────
st.markdown('<div class="section-title">Forecast</div>', unsafe_allow_html=True)

with st.spinner("Generating forecast..."):
    prophet_fc = prophet_forecast(prophet_model, horizon) if model_choice in ["Prophet", "Both (compare)"] else None
    xgb_fc     = xgb_forecast(xgb_bundle, horizon)       if model_choice in ["XGBoost", "Both (compare)"] else None

fig_fc = go.Figure()

# Historical (last 180 days as context)
hist_ctx = daily.tail(180)
fig_fc.add_trace(go.Scatter(
    x=hist_ctx["ds"], y=hist_ctx["y"],
    mode="lines",
    name="Historical Sales",
    line=dict(color="#95A5A6", width=1),
))

# Prophet forecast
if prophet_fc is not None:
    fig_fc.add_trace(go.Scatter(
        x=prophet_fc["ds"], y=prophet_fc["yhat"],
        mode="lines",
        name="Prophet Forecast",
        line=dict(color="#1A5276", width=2.5),
    ))
    fig_fc.add_trace(go.Scatter(
        x=pd.concat([prophet_fc["ds"], prophet_fc["ds"].iloc[::-1]]),
        y=pd.concat([prophet_fc["yhat_upper"], prophet_fc["yhat_lower"].iloc[::-1]]),
        fill="toself",
        fillcolor="rgba(26,82,118,0.10)",
        line=dict(color="rgba(255,255,255,0)"),
        name="Prophet 80% CI",
        showlegend=True,
    ))

# XGBoost forecast
if xgb_fc is not None:
    fig_fc.add_trace(go.Scatter(
        x=xgb_fc["ds"], y=xgb_fc["yhat"],
        mode="lines",
        name="XGBoost Forecast",
        line=dict(color="#E74C3C", width=2.5, dash="dash"),
    ))

# Vertical line at forecast start
forecast_start = daily["ds"].max()
fig_fc.add_vline(
    x=forecast_start.to_pydatetime(),
    line_dash="dot"
)
fig_fc.update_layout(
    height=380,
    margin=dict(l=0, r=0, t=10, b=0),
    legend=dict(orientation="h", yanchor="bottom", y=1.02),
    plot_bgcolor="white",
    yaxis=dict(gridcolor="#f0f0f0", tickprefix="$"),
    xaxis=dict(gridcolor="#f0f0f0"),
)
st.plotly_chart(fig_fc, use_container_width=True)


# ─────────────────────────────────────────────
# Forecast Summary Table
# ─────────────────────────────────────────────
st.markdown('<div class="section-title">Forecast Summary</div>', unsafe_allow_html=True)

summary_rows = []

if prophet_fc is not None:
    summary_rows.append({
        "Model": "Prophet",
        "Forecast Period": f"{prophet_fc['ds'].min().strftime('%b %d')} – {prophet_fc['ds'].max().strftime('%b %d, %Y')}",
        "Total Forecasted Sales": f"${prophet_fc['yhat'].sum():,.0f}",
        "Avg Daily": f"${prophet_fc['yhat'].mean():,.0f}",
        "Peak Day Forecast": f"${prophet_fc['yhat'].max():,.0f}",
    })

if xgb_fc is not None:
    summary_rows.append({
        "Model": "XGBoost",
        "Forecast Period": f"{xgb_fc['ds'].min().strftime('%b %d')} – {xgb_fc['ds'].max().strftime('%b %d, %Y')}",
        "Total Forecasted Sales": f"${xgb_fc['yhat'].sum():,.0f}",
        "Avg Daily": f"${xgb_fc['yhat'].mean():,.0f}",
        "Peak Day Forecast": f"${xgb_fc['yhat'].max():,.0f}",
    })

if summary_rows:
    st.dataframe(pd.DataFrame(summary_rows), use_container_width=True, hide_index=True)


# ─────────────────────────────────────────────
# Model Metrics
# ─────────────────────────────────────────────
if os.path.exists("models/metrics.csv"):
    st.markdown("---")
    st.markdown('<div class="section-title">Model Evaluation (Test Set)</div>', unsafe_allow_html=True)

    metrics_df = pd.read_csv("models/metrics.csv")
    metrics_df["MAE"]  = metrics_df["MAE"].apply(lambda x: f"${x:,.2f}")
    metrics_df["RMSE"] = metrics_df["RMSE"].apply(lambda x: f"${x:,.2f}")
    metrics_df["MAPE"] = metrics_df["MAPE"].apply(lambda x: f"{x:.2f}%")

    st.dataframe(metrics_df, use_container_width=True, hide_index=True)

    st.caption(
        "MAE = Mean Absolute Error · RMSE = Root Mean Squared Error · "
        "MAPE = Mean Absolute Percentage Error · Lower is better for all metrics."
    )


# ─────────────────────────────────────────────
# Seasonality Insights (Prophet only)
# ─────────────────────────────────────────────
if model_choice in ["Prophet", "Both (compare)"]:
    st.markdown("---")
    st.markdown('<div class="section-title">Seasonality Insights (Prophet)</div>', unsafe_allow_html=True)

    future_full  = prophet_model.make_future_dataframe(periods=horizon)
    forecast_all = prophet_model.predict(future_full)

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**Weekly Pattern**")
        weekly = forecast_all[["ds", "weekly"]].copy()
        weekly["day"] = weekly["ds"].dt.day_name()
        weekly_avg = weekly.groupby("day")["weekly"].mean().reindex(
            ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
        )
        fig_w = go.Figure(go.Bar(
            x=weekly_avg.index, y=weekly_avg.values,
            marker_color=["#2E86C1" if v >= 0 else "#E74C3C" for v in weekly_avg.values]
        ))
        fig_w.update_layout(height=260, margin=dict(l=0,r=0,t=10,b=0),
                             plot_bgcolor="white", yaxis=dict(gridcolor="#f0f0f0"))
        st.plotly_chart(fig_w, use_container_width=True)

    with col2:
        st.markdown("**Yearly Pattern**")
        yearly = forecast_all[["ds", "yearly"]].copy()
        yearly["month"] = yearly["ds"].dt.month
        yearly_avg = yearly.groupby("month")["yearly"].mean()
        months = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
        fig_y = go.Figure(go.Bar(
            x=months, y=yearly_avg.values,
            marker_color=["#2E86C1" if v >= 0 else "#E74C3C" for v in yearly_avg.values]
        ))
        fig_y.update_layout(height=260, margin=dict(l=0,r=0,t=10,b=0),
                             plot_bgcolor="white", yaxis=dict(gridcolor="#f0f0f0"))
        st.plotly_chart(fig_y, use_container_width=True)


# ─────────────────────────────────────────────
# Footer
# ─────────────────────────────────────────────
st.markdown("---")
st.caption("Built with Prophet · XGBoost · Streamlit · Plotly — Yash Saxena")
