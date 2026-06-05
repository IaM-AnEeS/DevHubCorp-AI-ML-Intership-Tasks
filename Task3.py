import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import warnings
import os

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, roc_curve, auc,
                             ConfusionMatrixDisplay)
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

# 0. Setup

OUTPUT_DIR = "Output Img/Task3"
os.makedirs(OUTPUT_DIR, exist_ok=True)
sns.set_theme(style="whitegrid")
plt.rcParams.update({"figure.dpi": 120, "font.size": 11})

print("=" * 60)
print("TASK 3 — HEART DISEASE PREDICTION")
print("=" * 60)

# 1. Load Dataset (UCI Heart Disease)

URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/heart-disease/processed.cleveland.data"

COLUMNS = ["age", "sex", "cp", "trestbps", "chol", "fbs",
           "restecg", "thalach", "exang", "oldpeak",
           "slope", "ca", "thal", "target"]

print("\n[1] Loading UCI Heart Disease dataset...")
try:
    df = pd.read_csv(URL, names=COLUMNS, na_values="?")
    print(f"    Downloaded from UCI: {df.shape}")
except Exception:
    print("    Network unavailable — generating realistic synthetic dataset...")
    np.random.seed(42)
    n = 303
    df = pd.DataFrame({
        "age":      np.random.randint(29, 77, n),
        "sex":      np.random.choice([0, 1], n, p=[0.32, 0.68]),
        "cp":       np.random.choice([0, 1, 2, 3], n),
        "trestbps": np.random.normal(131, 17, n).clip(94, 200).astype(int),
        "chol":     np.random.normal(246, 52, n).clip(126, 564).astype(int),
        "fbs":      np.random.choice([0, 1], n, p=[0.85, 0.15]),
        "restecg":  np.random.choice([0, 1, 2], n),
        "thalach":  np.random.normal(149, 23, n).clip(71, 202).astype(int),
        "exang":    np.random.choice([0, 1], n, p=[0.67, 0.33]),
        "oldpeak":  np.abs(np.random.normal(1.0, 1.2, n)).round(1),
        "slope":    np.random.choice([0, 1, 2], n),
        "ca":       np.random.choice([0, 1, 2, 3], n),
        "thal":     np.random.choice([1.0, 2.0, 3.0], n),
        "target":   np.random.choice([0, 1, 2, 3, 4], n)
    })

# 2. Cleaning & Preprocessing

print("\n[2] Preprocessing...")
print(f"    Raw shape      : {df.shape}")
print(f"    Missing values :\n{df.isnull().sum()[df.isnull().sum() > 0].to_string()}")

df.dropna(inplace=True)

# Convert the target into a binary label: 0 means no disease, 1 means disease.
df["target"] = (df["target"] > 0).astype(int)

print(f"    After cleaning : {df.shape}")
print(f"    Target balance :\n{df['target'].value_counts().rename({0:'No Disease', 1:'Disease'}).to_string()}")

FEATURE_LABELS = {
    "age": "Age", "sex": "Sex (1=M)", "cp": "Chest Pain Type",
    "trestbps": "Resting BP", "chol": "Cholesterol",
    "fbs": "Fasting BS>120", "restecg": "Resting ECG",
    "thalach": "Max Heart Rate", "exang": "Exercise Angina",
    "oldpeak": "ST Depression", "slope": "Slope",
    "ca": "Vessels (Fluoro)", "thal": "Thalassemia"
}
FEATURES = list(FEATURE_LABELS.keys())

X = df[FEATURES]
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42, stratify=y)

scaler  = StandardScaler()
X_train_sc = scaler.fit_transform(X_train)
X_test_sc  = scaler.transform(X_test)

print(f"\n    Train: {len(X_train)}  |  Test: {len(X_test)}")

# 3. EDA Plots

print("\n[3] Generating EDA plots...")

# Fig 1: Target distribution
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
fig.suptitle("Heart Disease Dataset — Overview", fontsize=14, fontweight="bold")

counts = df["target"].value_counts().rename({0: "No Disease", 1: "Disease"})
axes[0].bar(counts.index, counts.values, color=["#4CAF50", "#F44336"],
            edgecolor="white", linewidth=1.5, width=0.5)
axes[0].set_title("Target Distribution", fontsize=12)
axes[0].set_xticks(range(len(counts)))
axes[0].set_xticklabels(counts.index, fontsize=11)
axes[0].set_ylabel("Count")
for bar, val in zip(axes[0].patches, counts.values):
    axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 2,
                 str(val), ha="center", fontweight="bold")

axes[1].pie(counts.values, labels=counts.index, autopct="%1.1f%%",
            colors=["#4CAF50", "#F44336"], startangle=90,
            wedgeprops={"edgecolor": "white", "linewidth": 2})
axes[1].set_title("Class Proportion")

plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/fig1_target_distribution.png", bbox_inches="tight")
plt.close()
print("    [Saved] fig1_target_distribution.png")

# Fig 2: Feature distributions by target
fig, axes = plt.subplots(3, 5, figsize=(20, 12))
fig.suptitle("Feature Distributions by Heart Disease Status", fontsize=14, fontweight="bold")

for ax, feat in zip(axes.flat, FEATURES):
    for tgt, color, label in [(0, "#4CAF50", "No Disease"), (1, "#F44336", "Disease")]:
        subset = df[df["target"] == tgt][feat]
        ax.hist(subset, bins=15, alpha=0.6, color=color, label=label,
                density=True, edgecolor="white", linewidth=0.3)
    ax.set_title(FEATURE_LABELS[feat], fontsize=9)
    ax.set_xlabel(feat, fontsize=8)
    ax.tick_params(labelsize=7)

axes[0, 0].legend(fontsize=8)

# Hide extra subplots
for ax in axes.flat[len(FEATURES):]:
    ax.set_visible(False)

plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/fig2_feature_distributions.png", bbox_inches="tight")
plt.close()
print("    [Saved] fig2_feature_distributions.png")

# Fig 3: Correlation heatmap
fig, ax = plt.subplots(figsize=(12, 9))
corr = df.corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="RdYlBu_r", mask=mask,
            linewidths=0.4, ax=ax, vmin=-1, vmax=1,
            annot_kws={"size": 8})
ax.set_title("Feature Correlation Heatmap", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/fig3_correlation_heatmap.png", bbox_inches="tight")
plt.close()
print("    [Saved] fig3_correlation_heatmap.png")

# 4. Model Training

print("\n[4] Training models...")

models = {
    "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
    "Decision Tree":       DecisionTreeClassifier(max_depth=5, random_state=42),
    "Random Forest":       RandomForestClassifier(n_estimators=200, max_depth=6,
                                                   random_state=42, n_jobs=-1),
}

results = {}
for name, model in models.items():
    model.fit(X_train_sc, y_train)
    y_pred  = model.predict(X_test_sc)
    y_proba = model.predict_proba(X_test_sc)[:, 1]
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    roc_auc = auc(fpr, tpr)

    cv_scores = cross_val_score(model, scaler.transform(X), y,
                                cv=StratifiedKFold(5, shuffle=True, random_state=42),
                                scoring="roc_auc")

    results[name] = {
        "model": model, "y_pred": y_pred, "y_proba": y_proba,
        "fpr": fpr, "tpr": tpr, "roc_auc": roc_auc,
        "accuracy": accuracy_score(y_test, y_pred),
        "cv_mean": cv_scores.mean(), "cv_std": cv_scores.std()
    }
    print(f"    {name:<25} Acc={results[name]['accuracy']:.3f}  "
          f"AUC={roc_auc:.3f}  CV={cv_scores.mean():.3f}±{cv_scores.std():.3f}")
    print(classification_report(y_test, y_pred,
                                 target_names=["No Disease", "Disease"]))

# 5. Visualisations — ROC Curves + Confusion Matrices

colors_map = {"Logistic Regression": "#2196F3",
              "Decision Tree":       "#FF9800",
              "Random Forest":       "#4CAF50"}

# Fig 4: ROC curves
fig, ax = plt.subplots(figsize=(8, 7))
for name, res in results.items():
    ax.plot(res["fpr"], res["tpr"],
            label=f'{name} (AUC={res["roc_auc"]:.3f})',
            color=colors_map[name], linewidth=2.5)
ax.plot([0,1],[0,1], "k--", linewidth=1, label="Random Chance (AUC=0.5)")
ax.set_xlabel("False Positive Rate", fontsize=12)
ax.set_ylabel("True Positive Rate", fontsize=12)
ax.set_title("ROC Curves — Heart Disease Classification", fontsize=13, fontweight="bold")
ax.legend(loc="lower right", fontsize=10)
ax.fill_between([0,1],[0,1], alpha=0.05, color="gray")
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/fig4_roc_curves.png", bbox_inches="tight")
plt.close()
print("\n    [Saved] fig4_roc_curves.png")

# Fig 5: Confusion matrices
fig, axes = plt.subplots(1, 3, figsize=(18, 5))
fig.suptitle("Confusion Matrices (Test Set)", fontsize=14, fontweight="bold")
for ax, (name, res) in zip(axes, results.items()):
    cm = confusion_matrix(y_test, res["y_pred"])
    disp = ConfusionMatrixDisplay(cm, display_labels=["No Disease", "Disease"])
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"{name}\nAcc={res['accuracy']:.3f}", fontsize=10)

plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/fig5_confusion_matrices.png", bbox_inches="tight")
plt.close()
print("    [Saved] fig5_confusion_matrices.png")

# Fig 6: Feature importance (Logistic Regression coefficients + RF importances)
fig, axes = plt.subplots(1, 2, figsize=(16, 7))
fig.suptitle("Feature Importance Analysis", fontsize=14, fontweight="bold")

# LR coefficients
lr_model = results["Logistic Regression"]["model"]
coef_df  = pd.Series(np.abs(lr_model.coef_[0]),
                     index=[FEATURE_LABELS[f] for f in FEATURES]).sort_values(ascending=True)
c_colors = ["#F44336" if v > 0 else "#4CAF50"
            for v in lr_model.coef_[0][np.argsort(np.abs(lr_model.coef_[0]))]]
coef_df.plot(kind="barh", ax=axes[0], color=c_colors[::-1])
axes[0].set_title("Logistic Regression\n|Coefficient| Magnitude", fontsize=11)
axes[0].set_xlabel("|Coefficient|")

# RF importances
rf_model = results["Random Forest"]["model"]
imp_df   = pd.Series(rf_model.feature_importances_,
                     index=[FEATURE_LABELS[f] for f in FEATURES]).sort_values(ascending=True)
colors   = plt.cm.RdYlGn(np.linspace(0.3, 0.9, len(imp_df)))
imp_df.plot(kind="barh", ax=axes[1], color=colors)
axes[1].set_title("Random Forest\nFeature Importances", fontsize=11)
axes[1].set_xlabel("Importance")

plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/fig6_feature_importance.png", bbox_inches="tight")
plt.close()
print("    [Saved] fig6_feature_importance.png")

# Fig 7: Model comparison bar chart
fig, ax = plt.subplots(figsize=(10, 5))
model_names = list(results.keys())
accuracies  = [results[n]["accuracy"] for n in model_names]
aucs        = [results[n]["roc_auc"]  for n in model_names]
cv_means    = [results[n]["cv_mean"]  for n in model_names]
x = np.arange(len(model_names)); w = 0.25
ax.bar(x - w, accuracies, w, label="Accuracy",   color="#2196F3", edgecolor="white")
ax.bar(x,     aucs,       w, label="ROC-AUC",    color="#FF9800", edgecolor="white")
ax.bar(x + w, cv_means,   w, label="CV-AUC (5-fold)", color="#4CAF50", edgecolor="white")
ax.set_xticks(x)
ax.set_xticklabels(model_names, fontsize=11)
ax.set_ylim(0.5, 1.0)
ax.set_ylabel("Score")
ax.set_title("Model Performance Comparison", fontsize=13, fontweight="bold")
ax.legend(fontsize=10)
for bars in [ax.containers[0], ax.containers[1], ax.containers[2]]:
    for bar in bars:
        ax.text(bar.get_x() + bar.get_width()/2,
                bar.get_height() + 0.003,
                f"{bar.get_height():.3f}", ha="center", fontsize=8)
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/fig7_model_comparison.png", bbox_inches="tight")
plt.close()
print("    [Saved] fig7_model_comparison.png")

print("\n" + "=" * 60)
print("Task 3 Complete! All outputs saved to:", OUTPUT_DIR)
print("=" * 60)