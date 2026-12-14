# 📈 Superstore Sales Forecasting

End-to-end time-series forecasting project using the Kaggle Superstore dataset.  
Predicts future daily sales using **Prophet** and **XGBoost**, deployed via a **Streamlit** dashboard.

---

## 📌 Problem Statement

Retail businesses need accurate sales forecasts to manage inventory, plan staffing, and set revenue targets.  
This project builds and compares two forecasting models — a statistical model (Prophet) and a tree-based ML model (XGBoost) — on 4 years of Superstore transaction data.

---

## 🗂️ Project Structure

```
superstore_forecast/
│
├── data/
│   └── superstore.csv          # Raw dataset (download from Kaggle)
│
├── models/                     # Saved models (generated after training)
│   ├── prophet_model.pkl
│   ├── xgb_model.pkl
│   └── metrics.csv
│
├── notebooks/
│   └── eda.py                  # Exploratory Data Analysis (run as Jupyter notebook)
│
├── preprocess.py               # Data loading & feature engineering
├── train.py                    # Model training script
├── forecast.py                 # Inference helpers
├── app.py                      # Streamlit dashboard
└── requirements.txt
```

---

## 🚀 Getting Started

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Download the dataset
Download `Sample - Superstore.csv` from [Kaggle](https://www.kaggle.com/datasets/vivek468/superstore-dataset-final),  
rename it to `superstore.csv`, and place it in the `data/` folder.

### 3. Train the models
```bash
python train.py --data data/superstore.csv --category All --horizon 90
```

Optional flags:
- `--category` : `All` | `Furniture` | `Office Supplies` | `Technology`
- `--horizon`  : forecast horizon in days (default: 90)

### 4. Run the Streamlit app
```bash
streamlit run app.py
```

---

## 🧠 Models

### Prophet (Facebook/Meta)
- Handles trend, weekly seasonality, yearly seasonality, and US holidays automatically
- Uses multiplicative seasonality mode for better fit on retail data
- Provides 80% confidence intervals on forecasts

### XGBoost
- Engineered time-series features: year, month, day, day-of-week, quarter, week-of-year
- Lag features: 7-day, 14-day, 30-day lags
- Rolling mean features: 7-day and 30-day rolling averages
- Recursive multi-step forecasting for future dates

---

## 📊 Features & EDA

The EDA notebook (`notebooks/eda.py`) covers:
- Sales distribution (raw and log-scaled)
- Daily sales trend with 30-day moving average
- Monthly and yearly seasonality patterns
- Year-over-year comparison
- Sales by category, sub-category, and state
- Correlation between sales, profit, discount, and quantity

---

## 📉 Evaluation Metrics

| Metric | Description |
|--------|-------------|
| MAE    | Mean Absolute Error — average dollar error per day |
| RMSE   | Root Mean Squared Error — penalises large errors more |
| MAPE   | Mean Absolute Percentage Error — scale-independent |

Models are evaluated on a held-out test set (last 15% of data).

---

## 🖥️ Dashboard Features

- Adjustable forecast horizon (30–365 days)
- Filter by product category
- Side-by-side Prophet vs XGBoost comparison
- Historical sales chart with 30-day moving average
- Forecast summary table with total and average forecasted sales
- Seasonality decomposition charts (weekly + yearly patterns)
- Model evaluation metrics table

---

## 📦 Tech Stack

`Python` · `Prophet` · `XGBoost` · `Pandas` · `Scikit-learn` · `Streamlit` · `Plotly` · `Matplotlib` · `Seaborn`

---

## 👤 Author

**Yash Saxena**  
B.Tech CSE — SRM Institute of Science and Technology  
[LinkedIn](https://www.linkedin.com/in/yashsaxena-816441321)
