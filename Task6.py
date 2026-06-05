import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
import warnings
import os

from sklearn.linear_model import LinearRegression, Ridge
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

warnings.filterwarnings("ignore")

OUTPUT_DIR = "Output Img/Task6"
os.makedirs(OUTPUT_DIR, exist_ok=True)
sns.set_theme(style="whitegrid")
plt.rcParams.update({"figure.dpi": 120, "font.size": 11})

print("=" * 65)
print("TASK 6 — HOUSE PRICE PREDICTION")
print("=" * 65)


print("\n[1] Generating a realistic house price dataset...")
np.random.seed(42)
N = 1_460  # Same size as Kaggle House Prices dataset

NEIGHBORHOODS = ["NoRidge", "NridgHt", "StoneBr", "Timber", "Somerst",
                 "CollgCr", "Crawfor", "ClearCr", "Blmngtn", "NAmes",
                 "BrkSide", "OldTown", "IDOTRR",  "MeadowV"]
NEIGH_MULT = {"NoRidge": 1.35, "NridgHt": 1.30, "StoneBr": 1.25, "Timber": 1.15,
              "Somerst": 1.10, "CollgCr": 1.05, "Crawfor": 1.02, "ClearCr": 1.00,
              "Blmngtn": 0.98, "NAmes": 0.92, "BrkSide": 0.85, "OldTown": 0.80,
              "IDOTRR":  0.72, "MeadowV": 0.68}

neigh = np.random.choice(NEIGHBORHOODS, N)
yr_built = np.random.randint(1900, 2011, N)
overall_qual = np.clip(np.random.normal(6, 1.5, N).astype(int), 1, 10)
above_grade_sf = np.random.normal(1500, 500, N).clip(400, 4000).astype(int)
basement_sf = np.random.normal(800, 350, N).clip(0, 3000).astype(int)
total_sf = above_grade_sf + basement_sf
bedrooms = np.random.choice([1,2,3,4,5,6], N, p=[0.02,0.12,0.38,0.33,0.12,0.03])
bathrooms = np.clip(bedrooms * 0.6 + np.random.normal(0, 0.5, N), 1, 5).round(1)
garage_cars = np.random.choice([0,1,2,3,4], N, p=[0.03,0.18,0.60,0.15,0.04])
garage_area = garage_cars * np.random.normal(300, 40, N).clip(200, 440)
lot_area = np.random.lognormal(9.2, 0.5, N).clip(1500, 215245).astype(int)
yr_remod = np.maximum(yr_built, np.random.randint(1950, 2011, N))
age = 2010 - yr_built

neigh_multiplier = np.array([NEIGH_MULT[n] for n in neigh])
noise = np.random.normal(1.0, 0.06, N)

sale_price = (
    38000
    + total_sf       * 55
    + overall_qual   * 8500
    + garage_area    * 20
    + lot_area       * 0.8
    - age            * 180
    + (yr_remod - yr_built) * 120
    + bedrooms       * 2000
    + bathrooms      * 5500
) * neigh_multiplier * noise

sale_price = np.clip(sale_price, 35000, 755000).astype(int)

df = pd.DataFrame({
    "Neighborhood":  neigh,
    "YearBuilt":     yr_built,
    "YearRemodAdd":  yr_remod,
    "OverallQual":   overall_qual,
    "GrLivArea":     above_grade_sf,
    "TotalBsmtSF":   basement_sf,
    "TotalSF":       total_sf,
    "BedroomAbvGr":  bedrooms,
    "FullBath":      bathrooms.astype(int),
    "GarageCars":    garage_cars,
    "GarageArea":    garage_area.astype(int),
    "LotArea":       lot_area,
    "HouseAge":      age,
    "SalePrice":     sale_price,
})

# Add a few intentional missing values (as in real data)
for col in ["TotalBsmtSF", "GarageArea"]:
    idx = np.random.choice(df.index, size=int(0.02 * N), replace=False)
    df.loc[idx, col] = np.nan

print(f"    Dataset: {df.shape[0]} rows × {df.shape[1]} columns")
print(f"\n[2] First 5 rows:\n{df.head().to_string()}")
print(f"\n[3] Descriptive stats:\n{df.describe().round(0).to_string()}")
print(f"\n[4] Missing values:\n{df.isnull().sum()[df.isnull().sum()>0].to_string()}")


# 2. Preprocessing

print("\n[5] Preprocessing...")

# Encode neighborhood
le = LabelEncoder()
df["Neighborhood_Enc"] = le.fit_transform(df["Neighborhood"])

NUM_FEATURES = ["OverallQual", "GrLivArea", "TotalBsmtSF", "TotalSF",
                "BedroomAbvGr", "FullBath", "GarageCars", "GarageArea",
                "LotArea", "HouseAge", "YearRemodAdd", "Neighborhood_Enc"]

X = df[NUM_FEATURES].copy()
y = df["SalePrice"].copy()

# Impute missing values
imputer = SimpleImputer(strategy="median")
X_imp   = pd.DataFrame(imputer.fit_transform(X), columns=NUM_FEATURES)

X_train, X_test, y_train, y_test = train_test_split(
    X_imp, y, test_size=0.20, random_state=42)

scaler  = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

print(f"    Train: {len(X_train)}  |  Test: {len(X_test)}")


def evaluate(name, y_true, y_pred):
    mae   = mean_absolute_error(y_true, y_pred)
    rmse  = np.sqrt(mean_squared_error(y_true, y_pred))
    r2    = r2_score(y_true, y_pred)
    mape  = np.mean(np.abs((y_true - y_pred) / (y_true + 1))) * 100
    print(f"    {name:<28} MAE=${mae:,.0f}  RMSE=${rmse:,.0f}  R²={r2:.4f}  MAPE={mape:.1f}%")
    return {"MAE": mae, "RMSE": rmse, "R2": r2, "MAPE": mape}

print("\n[6] Training models...")

models = {
    "Linear Regression":    LinearRegression(),
    "Ridge Regression":     Ridge(alpha=10),
    "Gradient Boosting":    GradientBoostingRegressor(
                                n_estimators=300, max_depth=4,
                                learning_rate=0.05, random_state=42,
                                subsample=0.8),
    "Random Forest":        RandomForestRegressor(
                                n_estimators=200, max_depth=10,
                                random_state=42, n_jobs=-1),
}

results = {}
for name, model in models.items():
    model.fit(X_train_sc, y_train)
    preds = model.predict(X_test_sc)
    results[name] = {"model": model, "preds": preds,
                     **evaluate(name, y_test.values, preds)}

# 4. Visualisations
fmt_usd = mticker.FuncFormatter(lambda x, _: f"${x/1000:.0f}K")

# Fig 1: Sale Price Distribution
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("House Price Dataset — Price Distribution", fontsize=14, fontweight="bold")

axes[0].hist(df["SalePrice"], bins=50, color="#2196F3", edgecolor="white", alpha=0.85)
axes[0].set_title("Raw Sale Price Distribution")
axes[0].set_xlabel("Sale Price (USD)")
axes[0].set_ylabel("Count")
axes[0].xaxis.set_major_formatter(fmt_usd)

log_prices = np.log1p(df["SalePrice"])
axes[1].hist(log_prices, bins=50, color="#4CAF50", edgecolor="white", alpha=0.85)
axes[1].set_title("Log-Transformed Sale Price")
axes[1].set_xlabel("log(1 + SalePrice)")
axes[1].set_ylabel("Count")

plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/fig1_price_distribution.png", bbox_inches="tight")
plt.close()
print("\n    [Saved] fig1_price_distribution.png")

# Fig 2: Feature Correlations with SalePrice
fig, ax = plt.subplots(figsize=(10, 6))
corr_with_price = (df[NUM_FEATURES + ["SalePrice"]]
                   .corr()["SalePrice"]
                   .drop("SalePrice")
                   .sort_values())
colors = ["#F44336" if v < 0 else "#4CAF50" for v in corr_with_price]
corr_with_price.plot(kind="barh", ax=ax, color=colors, edgecolor="white")
ax.axvline(0, color="black", linewidth=0.8)
ax.set_title("Feature Correlation with Sale Price", fontsize=13, fontweight="bold")
ax.set_xlabel("Pearson Correlation Coefficient")
for bar, val in zip(ax.patches, corr_with_price.values):
    ax.text(val + 0.005 if val >= 0 else val - 0.005,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.2f}", va="center", fontsize=9,
            ha="left" if val >= 0 else "right")
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/fig2_feature_correlations.png", bbox_inches="tight")
plt.close()
print("    [Saved] fig2_feature_correlations.png")

# Fig 3: Actual vs Predicted (top 2 models)
top_models = sorted(results, key=lambda n: results[n]["RMSE"])[:2]
fig, axes = plt.subplots(1, 2, figsize=(14, 6))
fig.suptitle("Actual vs Predicted House Prices (Test Set)", fontsize=14, fontweight="bold")

for ax, name in zip(axes, top_models):
    preds = results[name]["preds"]
    ax.scatter(y_test, preds, alpha=0.4, s=20, color="#2196F3", edgecolors="none")
    lims = [min(y_test.min(), preds.min()) * 0.95,
            max(y_test.max(), preds.max()) * 1.05]
    ax.plot(lims, lims, "r--", linewidth=1.5, label="Perfect Prediction")
    ax.set_xlabel("Actual Price")
    ax.set_ylabel("Predicted Price")
    ax.set_title(name)
    ax.xaxis.set_major_formatter(fmt_usd)
    ax.yaxis.set_major_formatter(fmt_usd)
    r2 = results[name]["R2"]
    mae = results[name]["MAE"]
    ax.text(0.05, 0.92, f"R²={r2:.4f}\nMAE=${mae:,.0f}", transform=ax.transAxes,
            fontsize=10, bbox=dict(boxstyle="round", facecolor="wheat", alpha=0.5))
    ax.legend(fontsize=9)

plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/fig3_actual_vs_predicted.png", bbox_inches="tight")
plt.close()
print("    [Saved] fig3_actual_vs_predicted.png")

# Fig 4: Prediction errors histogram
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Prediction Error Distribution (Test Set)", fontsize=14, fontweight="bold")
for ax, name in zip(axes, top_models):
    errors = y_test.values - results[name]["preds"]
    ax.hist(errors, bins=50, color="#9C27B0", edgecolor="white", alpha=0.8)
    ax.axvline(0, color="red", linestyle="--", linewidth=1.5)
    ax.axvline(errors.mean(), color="blue", linestyle="-.", linewidth=1.5, label=f"Mean: ${errors.mean():,.0f}")
    ax.set_title(f"{name}")
    ax.set_xlabel("Residual (Actual − Predicted)")
    ax.set_ylabel("Count")
    ax.xaxis.set_major_formatter(fmt_usd)
    ax.legend()
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/fig4_residuals.png", bbox_inches="tight")
plt.close()
print("    [Saved] fig4_residuals.png")

# Fig 5: Feature Importance (Gradient Boosting)
gb_model = results["Gradient Boosting"]["model"]
fi = pd.Series(gb_model.feature_importances_, index=NUM_FEATURES).sort_values(ascending=True)
fig, ax = plt.subplots(figsize=(10, 7))
colors = plt.cm.RdYlGn(np.linspace(0.2, 0.9, len(fi)))
fi.plot(kind="barh", ax=ax, color=colors)
ax.set_title("Gradient Boosting — Feature Importances", fontsize=13, fontweight="bold")
ax.set_xlabel("Importance Score")
for bar, val in zip(ax.patches, fi.values):
    ax.text(val + 0.001, bar.get_y() + bar.get_height()/2,
            f"{val:.3f}", va="center", fontsize=9)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/fig5_feature_importance.png", bbox_inches="tight")
plt.close()
print("    [Saved] fig5_feature_importance.png")

# Fig 6: Model comparison
metrics_df = pd.DataFrame({k: {m: results[m][k] for m in results}
                            for k in ["MAE", "RMSE"]})
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
fig.suptitle("Model Performance Comparison", fontsize=14, fontweight="bold")
bar_colors = ["#2196F3", "#FF9800", "#4CAF50", "#9C27B0"]
for ax, metric in zip(axes, ["MAE", "RMSE"]):
    bars = ax.bar(metrics_df.index, metrics_df[metric], color=bar_colors, edgecolor="white")
    ax.set_title(metric)
    ax.set_ylabel("USD")
    ax.yaxis.set_major_formatter(fmt_usd)
    plt.setp(ax.xaxis.get_majorticklabels(), rotation=20, ha="right")
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 200,
                f"${bar.get_height():,.0f}", ha="center", fontsize=9, fontweight="bold")
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/fig6_model_comparison.png", bbox_inches="tight")
plt.close()
print("    [Saved] fig6_model_comparison.png")

# Fig 7: Price by neighbourhood
fig, ax = plt.subplots(figsize=(14, 6))
neigh_median = (df.groupby("Neighborhood")["SalePrice"]
                  .median()
                  .sort_values(ascending=False))
bar_c = plt.cm.RdYlGn(np.linspace(0.1, 0.9, len(neigh_median)))
neigh_median.plot(kind="bar", ax=ax, color=bar_c, edgecolor="white")
ax.set_title("Median Sale Price by Neighborhood", fontsize=13, fontweight="bold")
ax.set_xlabel("Neighborhood")
ax.set_ylabel("Median Sale Price")
ax.yaxis.set_major_formatter(fmt_usd)
plt.setp(ax.xaxis.get_majorticklabels(), rotation=35, ha="right")
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/fig7_price_by_neighborhood.png", bbox_inches="tight")
plt.close()
print("    [Saved] fig7_price_by_neighborhood.png")

print("\n" + "=" * 65)
print("Task 6 Complete! All outputs saved to:", OUTPUT_DIR)
print("=" * 65)