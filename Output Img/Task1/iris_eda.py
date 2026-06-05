import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

# create output folder
output_dir = "Task 1/output Images"
os.makedirs(output_dir, exist_ok=True)

# basic styling
sns.set_theme(style="whitegrid", palette="Set2")
plt.rcParams.update({"figure.dpi": 120, "font.size": 11})

# ──────────────────────────────────────────────
# Load the dataset
# ──────────────────────────────────────────────
df = sns.load_dataset("iris")

print("IRIS DATASET — EXPLORATORY DATA ANALYSIS")
print("-" * 50)

print("\nShape:", df.shape)
print("Columns:", list(df.columns))

print("\nFirst 5 rows:")
print(df.head().to_string())

print("\nBasic stats:")
print(df.describe().round(2).to_string())

print("\nSpecies count:")
print(df["species"].value_counts().to_string())

print("\nMissing values:")
print(df.isnull().sum().to_string())


# colour map used throughout
palette = {
    "setosa":     "#4C72B0",
    "versicolor": "#DD8452",
    "virginica":  "#55A868"
}
features = ["sepal_length", "sepal_width", "petal_length", "petal_width"]


# ──────────────────────────────────────────────
# Figure 1 — scatter plots for every feature pair
# ──────────────────────────────────────────────
fig, axes = plt.subplots(2, 3, figsize=(16, 10))
fig.suptitle("Scatter Plot Matrix — Feature Relationships", fontsize=14, fontweight="bold")

pairs = [(f1, f2) for i, f1 in enumerate(features) for f2 in features[i+1:]]

for ax, (fx, fy) in zip(axes.flat, pairs):
    for species, grp in df.groupby("species"):
        ax.scatter(
            grp[fx], grp[fy],
            label=species, alpha=0.75,
            color=palette[species],
            edgecolors="white", linewidths=0.4, s=55
        )
    ax.set_xlabel(fx.replace("_", " ").title(), fontsize=10)
    ax.set_ylabel(fy.replace("_", " ").title(), fontsize=10)
    ax.set_title(f"{fx.split('_')[0].title()} vs {fy.split('_')[0].title()}", fontsize=10)
    ax.legend(fontsize=8)

plt.tight_layout()
plt.savefig(f"{output_dir}/fig1_scatter_plots.png", bbox_inches="tight")
plt.close()
print("\nSaved → fig1_scatter_plots.png")


# ──────────────────────────────────────────────
# Figure 2 — histograms + KDE overlay
# ──────────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("Feature Distributions — Histograms with KDE", fontsize=14, fontweight="bold")

for ax, feat in zip(axes.flat, features):
    for species, grp in df.groupby("species"):
        ax.hist(
            grp[feat], bins=15, alpha=0.6,
            label=species, color=palette[species],
            edgecolor="white", linewidth=0.5
        )
        grp[feat].plot(kind="kde", ax=ax, color=palette[species], linewidth=2)

    ax.set_xlabel(feat.replace("_", " ").title(), fontsize=11)
    ax.set_ylabel("Frequency", fontsize=11)
    ax.set_title(f"Distribution of {feat.replace('_', ' ').title()}", fontsize=11)
    ax.legend(fontsize=9)

plt.tight_layout()
plt.savefig(f"{output_dir}/fig2_histograms.png", bbox_inches="tight")
plt.close()
print("Saved → fig2_histograms.png")


# ──────────────────────────────────────────────
# Figure 3 — box plots (good for spotting outliers)
# ──────────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("Box Plots — Outlier Detection per Species", fontsize=14, fontweight="bold")

for ax, feat in zip(axes.flat, features):
    sns.boxplot(
        data=df, x="species", y=feat, ax=ax,
        palette=palette, width=0.5, linewidth=1.5,
        flierprops=dict(marker="o", markersize=5, markerfacecolor="red", alpha=0.6)
    )
    ax.set_title(feat.replace("_", " ").title(), fontsize=11)
    ax.set_xlabel("Species", fontsize=10)
    ax.set_ylabel(feat.replace("_", " ").title(), fontsize=10)

plt.tight_layout()
plt.savefig(f"{output_dir}/fig3_boxplots.png", bbox_inches="tight")
plt.close()
print("Saved → fig3_boxplots.png")


# ──────────────────────────────────────────────
# Figure 4 — correlation heatmap (lower triangle only)
# ──────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(8, 6))
corr = df[features].corr()
mask = np.triu(np.ones_like(corr, dtype=bool))  # hide upper triangle

sns.heatmap(
    corr, annot=True, fmt=".2f",
    cmap="coolwarm", mask=mask,
    linewidths=0.5, ax=ax,
    vmin=-1, vmax=1,
    annot_kws={"size": 12, "weight": "bold"}
)
ax.set_title("Feature Correlation Heatmap", fontsize=14, fontweight="bold")
plt.tight_layout()
plt.savefig(f"{output_dir}/fig4_correlation_heatmap.png", bbox_inches="tight")
plt.close()
print("Saved → fig4_correlation_heatmap.png")


# ──────────────────────────────────────────────
# Figure 5 — seaborn pair plot
# ──────────────────────────────────────────────
pp = sns.pairplot(df, hue="species", palette=palette,
                  diag_kind="kde", plot_kws={"alpha": 0.65, "s": 40})
pp.fig.suptitle("Pair Plot — All Feature Combinations", y=1.02,
                fontsize=14, fontweight="bold")
pp.savefig(f"{output_dir}/fig5_pairplot.png", bbox_inches="tight")
plt.close()
print("Saved → fig5_pairplot.png")


# ──────────────────────────────────────────────
# Figure 6 — violin plots
# ──────────────────────────────────────────────
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("Violin Plots — Distribution Shape per Species", fontsize=14, fontweight="bold")

for ax, feat in zip(axes.flat, features):
    sns.violinplot(
        data=df, x="species", y=feat, ax=ax,
        palette=palette, inner="box", linewidth=1.2
    )
    ax.set_title(feat.replace("_", " ").title(), fontsize=11)
    ax.set_xlabel("Species", fontsize=10)
    ax.set_ylabel(feat.replace("_", " ").title(), fontsize=10)

plt.tight_layout()
plt.savefig(f"{output_dir}/fig6_violin_plots.png", bbox_inches="tight")
plt.close()
print("Saved → fig6_violin_plots.png")

print("\nAll done! Figures saved to:", output_dir)
