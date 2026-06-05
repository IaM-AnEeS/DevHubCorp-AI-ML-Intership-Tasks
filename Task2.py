import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
import seaborn as sns
import warnings
import os

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

warnings.filterwarnings("ignore")

# 0. Setup
OUTPUT_DIR = "Output Img/Task2"
os.makedirs(OUTPUT_DIR, exist_ok=True)

sns.set_theme(style="whitegrid")
plt.rcParams.update({"figure.dpi": 120, "font.size": 11})

print("=" * 60)
print("TASK 2 — STOCK PRICE PREDICTION")
print("=" * 60)

# 1. Load Stock Data  (yfinance, fallback to synthetic)

TICKER = "AAPL"

try:
    import yfinance as yf
    print(f"\n[1] Fetching {TICKER} data from Yahoo Finance (2 years)...")
    stock = yf.Ticker(TICKER)
    df_raw = stock.history(period="2y")
    if df_raw.empty:
        raise ValueError("Empty dataframe returned")
    df_raw = df_raw.reset_index()
    print(f"    Downloaded {len(df_raw)} trading days")
except Exception as e:
    print(f"    yfinance failed ({e}); generating realistic synthetic data...")
    np.random.seed(42)
    n = 504  # ~2 years of trading days
    dates = pd.bdate_range(end=pd.Timestamp.today(), periods=n)
    price = 150.0
    closes = []
    for _ in range(n):
        price *= np.exp(np.random.normal(0.0003, 0.013))
        closes.append(price)
    closes = np.array(closes)
    highs  = closes * (1 + np.abs(np.random.normal(0, 0.008, n)))
    lows   = closes * (1 - np.abs(np.random.normal(0, 0.008, n)))
    opens  = np.roll(closes, 1); opens[0] = closes[0]
    volumes = np.random.randint(50_000_000, 120_000_000, n).astype(float)
    df_raw = pd.DataFrame({
        "Date": dates, "Open": opens, "High": highs,
        "Low": lows, "Close": closes, "Volume": volumes
    })
    print(f"    Generated {len(df_raw)} synthetic trading days for {TICKER}")

df = df_raw[["Date", "Open", "High", "Low", "Close", "Volume"]].copy()
df["Date"] = pd.to_datetime(df["Date"])
df.sort_values("Date", inplace=True)
df.reset_index(drop=True, inplace=True)

print(f"\n[2] Date Range : {df['Date'].min().date()} → {df['Date'].max().date()}")
print(f"    Shape      : {df.shape}")
print(f"\n[3] First 5 Rows:\n{df.head().to_string()}")
print(f"\n[4] Statistics:\n{df.describe().round(2).to_string()}")

# 2. Feature Engineering
print("\n[5] Engineering features...")

df["Price_Change"]    = df["Close"].diff()
df["Daily_Return"]    = df["Close"].pct_change()
df["Range"]           = df["High"] - df["Low"]
df["MA_5"]            = df["Close"].rolling(5).mean()
df["MA_20"]           = df["Close"].rolling(20).mean()
df["MA_50"]           = df["Close"].rolling(50).mean()
df["Volatility_10"]   = df["Daily_Return"].rolling(10).std()
df["Volume_MA5"]      = df["Volume"].rolling(5).mean()
df["Lag_1_Close"]     = df["Close"].shift(1)
df["Lag_2_Close"]     = df["Close"].shift(2)
df["Lag_3_Close"]     = df["Close"].shift(3)
# RSI computed below

def _compute_rsi_standalone(series, window=14):
    """Compute the Relative Strength Index (RSI) for a price series."""
    delta = series.diff()
    gain  = delta.clip(lower=0).rolling(window).mean()
    loss  = (-delta.clip(upper=0)).rolling(window).mean()
    rs    = gain / (loss + 1e-9)
    return 100 - (100 / (1 + rs))

df["RSI"] = _compute_rsi_standalone(df["Close"], 14)

# Target: next day's close
df["Target"] = df["Close"].shift(-1)

# Drop NaN rows
df.dropna(inplace=True)
print(f"    Features created. Usable rows: {len(df)}")

FEATURES = ["Open", "High", "Low", "Close", "Volume",
            "Price_Change", "Range", "MA_5", "MA_20",
            "Volatility_10", "Volume_MA5",
            "Lag_1_Close", "Lag_2_Close", "Lag_3_Close", "RSI"]

X = df[FEATURES].values
y = df["Target"].values

# 3. Train / Test Split  (chronological — no shuffle)
split = int(len(X) * 0.80)
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]
dates_test = df["Date"].values[split:]

scaler  = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test  = scaler.transform(X_test)

print(f"\n[6] Train samples: {len(X_train)}  |  Test samples: {len(X_test)}")

# 4. Model Training

lr = LinearRegression()
lr.fit(X_train, y_train)
pred_lr = lr.predict(X_test)

rf = RandomForestRegressor(n_estimators=200, max_depth=8,
                            random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)
pred_rf = rf.predict(X_test)

# 5. Evaluation

def evaluate(name, actual, predicted):
    mae  = mean_absolute_error(actual, predicted)
    rmse = np.sqrt(mean_squared_error(actual, predicted))
    r2   = r2_score(actual, predicted)
    mape = np.mean(np.abs((actual - predicted) / (actual + 1e-9))) * 100
    print(f"\n  [{name}]")
    print(f"    MAE  : ${mae:.2f}")
    print(f"    RMSE : ${rmse:.2f}")
    print(f"    R²   : {r2:.4f}")
    print(f"    MAPE : {mape:.2f}%")
    return {"MAE": mae, "RMSE": rmse, "R2": r2, "MAPE": mape}

print("\n[7] Model Evaluation:")
metrics_lr = evaluate("Linear Regression",  y_test, pred_lr)
metrics_rf = evaluate("Random Forest",       y_test, pred_rf)

# 6. Visualization — Figure 1: Price History

fig, axes = plt.subplots(3, 1, figsize=(16, 14), sharex=False)
fig.suptitle(f"{TICKER} — Stock Price Analysis & Predictions", fontsize=15, fontweight="bold")

# Panel 1: Full price history + moving averages
ax = axes[0]
ax.plot(df["Date"], df["Close"], color="#2196F3", linewidth=1.2, label="Close Price", alpha=0.9)
ax.plot(df["Date"], df["MA_5"],  color="#FF9800", linewidth=1,   label="MA 5",  linestyle="--", alpha=0.8)
ax.plot(df["Date"], df["MA_20"], color="#4CAF50", linewidth=1,   label="MA 20", linestyle="--", alpha=0.8)
ax.plot(df["Date"], df["MA_50"], color="#F44336", linewidth=1,   label="MA 50", linestyle=":",  alpha=0.8)
ax.set_title("Full Price History with Moving Averages", fontsize=11)
ax.set_ylabel("Price (USD)")
ax.legend(fontsize=9)
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
plt.setp(ax.xaxis.get_majorticklabels(), rotation=30, ha="right")

# Panel 2: Actual vs Predicted (Linear Regression)
ax = axes[1]
ax.plot(dates_test, y_test,   color="#2196F3", linewidth=1.5, label="Actual",            alpha=0.9)
ax.plot(dates_test, pred_lr,  color="#FF9800", linewidth=1.5, label="Linear Regression", alpha=0.85, linestyle="--")
ax.plot(dates_test, pred_rf,  color="#4CAF50", linewidth=1.5, label="Random Forest",     alpha=0.85, linestyle="-.")
ax.set_title("Actual vs Predicted Closing Price (Test Set)", fontsize=11)
ax.set_ylabel("Price (USD)")
ax.legend(fontsize=9)
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=1))
plt.setp(ax.xaxis.get_majorticklabels(), rotation=30, ha="right")

# Panel 3: Prediction errors
ax = axes[2]
err_lr = y_test - pred_lr
err_rf = y_test - pred_rf
ax.plot(dates_test, err_lr, color="#FF9800", linewidth=1, label="LR Error",  alpha=0.8)
ax.plot(dates_test, err_rf, color="#4CAF50", linewidth=1, label="RF Error",  alpha=0.8)
ax.axhline(0, color="black", linewidth=0.8, linestyle="--")
ax.fill_between(dates_test, err_lr, 0, alpha=0.15, color="#FF9800")
ax.fill_between(dates_test, err_rf, 0, alpha=0.15, color="#4CAF50")
ax.set_title("Prediction Errors (Actual − Predicted)", fontsize=11)
ax.set_ylabel("Error (USD)")
ax.legend(fontsize=9)
ax.xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
ax.xaxis.set_major_locator(mdates.MonthLocator(interval=1))
plt.setp(ax.xaxis.get_majorticklabels(), rotation=30, ha="right")

plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/fig1_price_predictions.png", bbox_inches="tight")
plt.close()
print("\n[Saved] fig1_price_predictions.png")

# 7. Visualization — Figure 2: Scatter Actual vs Predicted

fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle("Actual vs Predicted — Scatter Comparison", fontsize=14, fontweight="bold")

for ax, (name, preds, color) in zip(axes, [
    ("Linear Regression", pred_lr, "#FF9800"),
    ("Random Forest",     pred_rf, "#4CAF50")
]):
    ax.scatter(y_test, preds, alpha=0.5, color=color, s=25, edgecolors="white", linewidths=0.3)
    lims = [min(y_test.min(), preds.min()), max(y_test.max(), preds.max())]
    ax.plot(lims, lims, "k--", linewidth=1.2, label="Perfect Prediction")
    ax.set_xlabel("Actual Close ($)")
    ax.set_ylabel("Predicted Close ($)")
    ax.set_title(name)
    ax.legend()
    # Add R² annotation
    r2 = r2_score(y_test, preds)
    ax.text(0.05, 0.92, f"R² = {r2:.4f}", transform=ax.transAxes,
            fontsize=11, bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5))

plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/fig2_scatter_actual_vs_pred.png", bbox_inches="tight")
plt.close()
print("[Saved] fig2_scatter_actual_vs_pred.png")

# 8. Visualization — Figure 3: Feature Importance (RF)

importances = pd.Series(rf.feature_importances_, index=FEATURES).sort_values(ascending=True)
fig, ax = plt.subplots(figsize=(10, 7))
colors = plt.cm.RdYlGn(np.linspace(0.3, 0.9, len(importances)))
importances.plot(kind="barh", ax=ax, color=colors)
ax.set_title("Random Forest — Feature Importances", fontsize=13, fontweight="bold")
ax.set_xlabel("Importance Score")
for bar, val in zip(ax.patches, importances.values):
    ax.text(val + 0.001, bar.get_y() + bar.get_height()/2,
            f"{val:.3f}", va="center", fontsize=9)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/fig3_feature_importance.png", bbox_inches="tight")
plt.close()
print("[Saved] fig3_feature_importance.png")

# 9. Visualization — Figure 4: Metrics Comparison

metrics_df = pd.DataFrame({
    "Linear Regression": metrics_lr,
    "Random Forest":     metrics_rf
}).T[["MAE", "RMSE", "MAPE"]]

fig, axes = plt.subplots(1, 3, figsize=(14, 5))
fig.suptitle("Model Metrics Comparison", fontsize=13, fontweight="bold")
for ax, col in zip(axes, ["MAE", "RMSE", "MAPE"]):
    bars = ax.bar(metrics_df.index, metrics_df[col],
                  color=["#FF9800", "#4CAF50"], edgecolor="white", linewidth=1.2)
    ax.set_title(col)
    ax.set_ylabel("USD" if col != "MAPE" else "%")
    for bar, val in zip(bars, metrics_df[col]):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01 * bar.get_height(),
                f"{val:.3f}", ha="center", fontsize=11, fontweight="bold")

plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/fig4_metrics_comparison.png", bbox_inches="tight")
plt.close()
print("[Saved] fig4_metrics_comparison.png")

print("\n" + "=" * 60)
print("Task 2 Complete! All outputs saved to:", OUTPUT_DIR)
print("=" * 60)