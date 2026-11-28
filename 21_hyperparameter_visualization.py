
import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# 1. Project paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(BASE_DIR, "results")

INPUT_FILE = os.path.join(
    RESULTS_DIR,
    "hyperparameter_experiments.csv"
)

OUTPUT_FILE = os.path.join(
    RESULTS_DIR,
    "hyperparameter_experiments_comparison.png"
)

# 2. Load experiment results
df = pd.read_csv(INPUT_FILE)

# 3. Convert columns to numeric
df["Vector Size"] = pd.to_numeric(df["Vector Size"])
df["Window Size"] = pd.to_numeric(df["Window Size"])
df["Pearson"] = pd.to_numeric(df["Pearson"])
df["Spearman"] = pd.to_numeric(df["Spearman"])

# 4. Separate dimension and window experiments
dimension_data = df[df["Experiment"].str.startswith("Dim_")]
window_data = df[df["Experiment"].str.startswith("Window_")]

# 5. Create two side-by-side charts
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# Chart A: Vector dimensions
x1 = np.arange(len(dimension_data))
width = 0.35

axes[0].bar(
    x1 - width / 2,
    dimension_data["Pearson"],
    width,
    label="Pearson"
)

axes[0].bar(
    x1 + width / 2,
    dimension_data["Spearman"],
    width,
    label="Spearman"
)

axes[0].set_title("Effect of Vector Dimensions")
axes[0].set_xlabel("Vector Size")
axes[0].set_ylabel("Correlation Coefficient")
axes[0].set_xticks(x1)
axes[0].set_xticklabels(dimension_data["Vector Size"])
axes[0].set_ylim(0, 0.8)
axes[0].legend()
axes[0].grid(axis="y", linestyle="--", alpha=0.4)

# Chart B: Context window sizes
x2 = np.arange(len(window_data))

axes[1].bar(
    x2 - width / 2,
    window_data["Pearson"],
    width,
    label="Pearson"
)

axes[1].bar(
    x2 + width / 2,
    window_data["Spearman"],
    width,
    label="Spearman"
)

axes[1].set_title("Effect of Context Window Size")
axes[1].set_xlabel("Window Size")
axes[1].set_ylabel("Correlation Coefficient")
axes[1].set_xticks(x2)
axes[1].set_xticklabels(window_data["Window Size"])
axes[1].set_ylim(0, 0.8)
axes[1].legend()
axes[1].grid(axis="y", linestyle="--", alpha=0.4)

# 6. Main title and layout
fig.suptitle(
    "Effect of Hyperparameters on WordSim-353 Correlations",
    fontsize=13
)

plt.tight_layout()

# 7. Save figure
plt.savefig(
    OUTPUT_FILE,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("Chart saved successfully:")
print(OUTPUT_FILE)
