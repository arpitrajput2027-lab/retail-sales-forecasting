# %% [markdown]
# # Superstore Sales — Exploratory Data Analysis
# **Author:** Yash Saxena  
# **Dataset:** Sample Superstore (Kaggle)  
# **Goal:** Understand sales patterns, seasonality, and trends before building forecasting models.

# %%
import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns

sns.set_theme(style="whitegrid", palette="Blues_d")
plt.rcParams["figure.dpi"] = 120

# %%
# ── 1. LOAD DATA ──────────────────────────────────────────────────────────────
df = pd.read_csv("superstore.csv", encoding="latin-1")
df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")
df["order_date"] = pd.to_datetime(df["order_date"], infer_datetime_format=True)
df["ship_date"]  = pd.to_datetime(df["ship_date"],  infer_datetime_format=True)

print(f"Shape       : {df.shape}")
print(f"Date range  : {df['order_date'].min().date()} → {df['order_date'].max().date()}")
print(f"Columns     : {list(df.columns)}")
df.head()

# %%
# ── 2. MISSING VALUES ─────────────────────────────────────────────────────────
missing = df.isnull().sum()
print("Missing values:\n", missing[missing > 0])

# %%
# ── 3. OVERALL SALES DISTRIBUTION ─────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 4))

axes[0].hist(df["sales"], bins=60, color="#2E86C1", edgecolor="white")
axes[0].set_title("Sales Distribution (Raw)")
axes[0].set_xlabel("Sales ($)")
axes[0].xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:,.0f}"))

axes[1].hist(np.log1p(df["sales"]), bins=60, color="#1A5276", edgecolor="white")
axes[1].set_title("Sales Distribution (Log Scale)")
axes[1].set_xlabel("log(Sales + 1)")

plt.tight_layout()
plt.show()

print(f"\nSales stats:\n{df['sales'].describe().round(2)}")

# %%
# ── 4. DAILY SALES TREND ──────────────────────────────────────────────────────
daily = (
    df.groupby("order_date")["sales"]
    .sum()
    .reset_index()
    .rename(columns={"order_date": "date", "sales": "daily_sales"})
    .sort_values("date")
)

# Fill missing dates
full_range = pd.date_range(daily["date"].min(), daily["date"].max(), freq="D")
daily = daily.set_index("date").reindex(full_range, fill_value=0).reset_index()
daily.columns = ["date", "daily_sales"]
daily["rolling_30"] = daily["daily_sales"].rolling(30, min_periods=1).mean()

fig, ax = plt.subplots(figsize=(16, 4))
ax.fill_between(daily["date"], daily["daily_sales"], alpha=0.3, color="#2E86C1")
ax.plot(daily["date"], daily["daily_sales"], color="#2E86C1", lw=0.8, label="Daily Sales")
ax.plot(daily["date"], daily["rolling_30"],  color="#E74C3C", lw=2,   label="30-day MA")
ax.set_title("Daily Sales Over Time")
ax.set_ylabel("Sales ($)")
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:,.0f}"))
ax.legend()
plt.tight_layout()
plt.show()

# %%
# ── 5. MONTHLY SALES ──────────────────────────────────────────────────────────
df["year"]  = df["order_date"].dt.year
df["month"] = df["order_date"].dt.month

monthly = df.groupby(["year", "month"])["sales"].sum().reset_index()
monthly["period"] = pd.to_datetime(monthly[["year", "month"]].assign(day=1))

fig, ax = plt.subplots(figsize=(16, 4))
ax.bar(monthly["period"], monthly["sales"], width=20, color="#2E86C1", edgecolor="white")
ax.set_title("Monthly Total Sales")
ax.set_ylabel("Sales ($)")
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:,.0f}"))
plt.tight_layout()
plt.show()

# %%
# ── 6. SALES BY CATEGORY ──────────────────────────────────────────────────────
cat_sales = df.groupby("category")["sales"].sum().sort_values(ascending=True)

fig, ax = plt.subplots(figsize=(8, 3))
bars = ax.barh(cat_sales.index, cat_sales.values, color=["#AED6F1","#2E86C1","#1A5276"])
ax.set_title("Total Sales by Category")
ax.set_xlabel("Sales ($)")
ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:,.0f}"))
for bar, val in zip(bars, cat_sales.values):
    ax.text(val + 1000, bar.get_y() + bar.get_height()/2,
            f"${val:,.0f}", va="center", fontsize=9)
plt.tight_layout()
plt.show()

# %%
# ── 7. SALES BY SUB-CATEGORY ─────────────────────────────────────────────────
subcat = df.groupby("sub-category")["sales"].sum().sort_values(ascending=True)

fig, ax = plt.subplots(figsize=(10, 6))
ax.barh(subcat.index, subcat.values, color="#2E86C1", edgecolor="white")
ax.set_title("Total Sales by Sub-Category")
ax.set_xlabel("Sales ($)")
ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:,.0f}"))
plt.tight_layout()
plt.show()

# %%
# ── 8. SEASONALITY — DAY OF WEEK ─────────────────────────────────────────────
df["day_of_week"] = df["order_date"].dt.day_name()
dow_order = ["Monday","Tuesday","Wednesday","Thursday","Friday","Saturday","Sunday"]
dow_sales = df.groupby("day_of_week")["sales"].mean().reindex(dow_order)

fig, ax = plt.subplots(figsize=(10, 4))
colors = ["#1A5276" if d in ["Friday","Saturday"] else "#2E86C1" for d in dow_order]
ax.bar(dow_sales.index, dow_sales.values, color=colors, edgecolor="white")
ax.set_title("Average Sales by Day of Week")
ax.set_ylabel("Avg Sales ($)")
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:,.0f}"))
plt.tight_layout()
plt.show()

# %%
# ── 9. SEASONALITY — MONTH ───────────────────────────────────────────────────
month_names = ["Jan","Feb","Mar","Apr","May","Jun","Jul","Aug","Sep","Oct","Nov","Dec"]
month_sales = df.groupby("month")["sales"].mean()

fig, ax = plt.subplots(figsize=(12, 4))
ax.plot(month_names, month_sales.values, marker="o", color="#1A5276", lw=2.5)
ax.fill_between(month_names, month_sales.values, alpha=0.15, color="#2E86C1")
ax.set_title("Average Sales by Month (Yearly Seasonality)")
ax.set_ylabel("Avg Sales ($)")
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:,.0f}"))
plt.tight_layout()
plt.show()

# %%
# ── 10. YEAR-OVER-YEAR COMPARISON ─────────────────────────────────────────────
yoy = df.groupby(["year","month"])["sales"].sum().reset_index()

fig, ax = plt.subplots(figsize=(14, 5))
for yr, grp in yoy.groupby("year"):
    ax.plot(grp["month"], grp["sales"], marker="o", label=str(yr), lw=2)

ax.set_title("Year-over-Year Monthly Sales Comparison")
ax.set_xlabel("Month")
ax.set_ylabel("Sales ($)")
ax.set_xticks(range(1, 13))
ax.set_xticklabels(month_names)
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:,.0f}"))
ax.legend(title="Year")
plt.tight_layout()
plt.show()

# %%
# ── 11. TOP 10 STATES BY SALES ────────────────────────────────────────────────
state_sales = df.groupby("state")["sales"].sum().sort_values(ascending=False).head(10)

fig, ax = plt.subplots(figsize=(10, 4))
ax.bar(state_sales.index, state_sales.values, color="#2E86C1", edgecolor="white")
ax.set_title("Top 10 States by Total Sales")
ax.set_ylabel("Sales ($)")
ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"${x:,.0f}"))
plt.xticks(rotation=30)
plt.tight_layout()
plt.show()

# %%
# ── 12. CORRELATION — SALES vs PROFIT & DISCOUNT ─────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(14, 4))

axes[0].scatter(df["discount"], df["sales"], alpha=0.3, color="#2E86C1", s=15)
axes[0].set_title("Discount vs Sales")
axes[0].set_xlabel("Discount")
axes[0].set_ylabel("Sales ($)")

axes[1].scatter(df["profit"], df["sales"], alpha=0.3, color="#1A5276", s=15)
axes[1].set_title("Profit vs Sales")
axes[1].set_xlabel("Profit ($)")
axes[1].set_ylabel("Sales ($)")

plt.tight_layout()
plt.show()

corr = df[["sales","profit","discount","quantity"]].corr()
print("\nCorrelation Matrix:\n", corr.round(3))

# %%
# ── 13. KEY INSIGHTS SUMMARY ──────────────────────────────────────────────────
print("=" * 55)
print("  KEY EDA INSIGHTS")
print("=" * 55)
print(f"  Total Revenue      : ${df['sales'].sum():>12,.2f}")
print(f"  Total Profit       : ${df['profit'].sum():>12,.2f}")
print(f"  Profit Margin      : {df['profit'].sum()/df['sales'].sum()*100:>11.1f}%")
print(f"  Avg Order Value    : ${df['sales'].mean():>12,.2f}")
print(f"  Top Category       : {df.groupby('category')['sales'].sum().idxmax()}")
print(f"  Top State          : {df.groupby('state')['sales'].sum().idxmax()}")
print(f"  Best Month (avg)   : {month_names[month_sales.idxmax() - 1]}")
print(f"  Peak Day of Week   : {dow_sales.idxmax()}")
print("=" * 55)
