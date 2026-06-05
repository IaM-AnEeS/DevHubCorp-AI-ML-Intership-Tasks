import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
import os

# 0. Setup
OUTPUT_DIR = "Output Img/Task1"
os.makedirs(OUTPUT_DIR, exist_ok=True)

sns.set_theme(style="whitegrid", palette="Set2")
plt.rcParams.update({"figure.dpi": 120, "font.size": 11})

# 1. Load Dataset

print("=" * 60)
print("TASK 1 — IRIS DATASET EXPLORATION & VISUALIZATION")
print("=" * 60)

df = sns.load_dataset("iris")          # loads from seaborn's bundled datasets


# 2. Basic Inspection

print("\n[1] Dataset Shape:", df.shape)
print("[2] Column Names :", list(df.columns))

print("\n[3] First 5 Rows:")
print(df.head().to_string())

print("\n[4] Dataset Info:")
df.info()

print("\n[5] Descriptive Statistics:")
print(df.describe().round(2).to_string())

print("\n[6] Class Distribution:")
print(df["species"].value_counts().to_string())

print("\n[7] Missing Values:")
print(df.isnull().sum().to_string())


# 3. Visualization — Figure 1: Scatter Plots

features = ["sepal_length", "sepal_width", "petal_length", "petal_width"]
palette  = {"setosa": "#4C72B0", "versicolor": "#DD8452", "virginica": "#55A868"}

fig, axes = plt.subplots(2, 3, figsize=(16, 10))
fig.suptitle("Iris Dataset — Scatter Plot Matrix (Feature Relationships)", fontsize=15, fontweight="bold")

pairs = [(f1, f2) for i, f1 in enumerate(features) for f2 in features[i+1:]]
for ax, (fx, fy) in zip(axes.flat, pairs):
    for species, grp in df.groupby("species"):
        ax.scatter(grp[fx], grp[fy], label=species, alpha=0.75,
                   color=palette[species], edgecolors="white", linewidths=0.4, s=55)
    ax.set_xlabel(fx.replace("_", " ").title(), fontsize=10)
    ax.set_ylabel(fy.replace("_", " ").title(), fontsize=10)
    ax.set_title(f"{fx.split('_')[0].title()} vs {fy.split('_')[0].title()}", fontsize=10)
    ax.legend(fontsize=8)

plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/fig1_scatter_plots.png", bbox_inches="tight")
plt.close()
print("\n[Saved] fig1_scatter_plots.png")


# 4. Visualization — Figure 2: Histograms

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("Iris Dataset — Feature Value Distributions (Histograms)", fontsize=15, fontweight="bold")

for ax, feat in zip(axes.flat, features):
    for species, grp in df.groupby("species"):
        ax.hist(grp[feat], bins=15, alpha=0.65, label=species,
                color=palette[species], edgecolor="white", linewidth=0.5)
    ax.set_xlabel(feat.replace("_", " ").title(), fontsize=11)
    ax.set_ylabel("Frequency", fontsize=11)
    ax.set_title(f"Distribution of {feat.replace('_', ' ').title()}", fontsize=11)
    ax.legend(fontsize=9)
    # Overlay KDE
    for species, grp in df.groupby("species"):
        grp[feat].plot(kind="kde", ax=ax, color=palette[species], linewidth=2)

plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/fig2_histograms.png", bbox_inches="tight")
plt.close()
print("[Saved] fig2_histograms.png")

# 5. Visualization — Figure 3: Box Plots

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("Iris Dataset — Box Plots (Outlier Detection per Species)", fontsize=15, fontweight="bold")

for ax, feat in zip(axes.flat, features):
    sns.boxplot(data=df, x="species", y=feat, ax=ax,
                palette=palette, width=0.5, linewidth=1.5,
                flierprops=dict(marker="o", markersize=5, markerfacecolor="red", alpha=0.6))
    ax.set_title(feat.replace("_", " ").title(), fontsize=11)
    ax.set_xlabel("Species", fontsize=10)
    ax.set_ylabel(feat.replace("_", " ").title(), fontsize=10)

plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/fig3_boxplots.png", bbox_inches="tight")
plt.close()
print("[Saved] fig3_boxplots.png")

# 6. Visualization — Figure 4: Correlation Heatmap

fig, ax = plt.subplots(figsize=(8, 6))
corr = df[features].corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", mask=mask,
            linewidths=0.5, ax=ax, vmin=-1, vmax=1,
            annot_kws={"size": 12, "weight": "bold"})
ax.set_title("Feature Correlation Heatmap", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/fig4_correlation_heatmap.png", bbox_inches="tight")
plt.close()
print("[Saved] fig4_correlation_heatmap.png")

# 7. Visualization — Figure 5: Pair Plot

pairplot_fig = sns.pairplot(df, hue="species", palette=palette,
                            diag_kind="kde", plot_kws={"alpha": 0.65, "s": 40})
pairplot_fig.fig.suptitle("Iris Dataset — Pair Plot (All Feature Combinations)", y=1.02,
                           fontsize=14, fontweight="bold")
pairplot_fig.savefig(f"{OUTPUT_DIR}/fig5_pairplot.png", bbox_inches="tight")
plt.close()
print("[Saved] fig5_pairplot.png")

# 8. Visualization — Figure 6: Violin Plots

fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("Iris Dataset — Violin Plots (Distribution Shape per Species)", fontsize=15, fontweight="bold")

for ax, feat in zip(axes.flat, features):
    sns.violinplot(data=df, x="species", y=feat, ax=ax,
                   palette=palette, inner="box", linewidth=1.2)
    ax.set_title(feat.replace("_", " ").title(), fontsize=11)
    ax.set_xlabel("Species", fontsize=10)
    ax.set_ylabel(feat.replace("_", " ").title(), fontsize=10)

plt.tight_layout()
plt.savefig(f"{OUTPUT_DIR}/fig6_violin_plots.png", bbox_inches="tight")
plt.close()
print("[Saved] fig6_violin_plots.png")

print("\n" + "=" * 60)
print("Task 1 Complete! All outputs saved to:", OUTPUT_DIR)
print("=" * 60)