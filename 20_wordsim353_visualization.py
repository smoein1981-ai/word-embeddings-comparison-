
import os
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# 1. Project paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(BASE_DIR, "results")

INPUT_FILE = os.path.join(
    RESULTS_DIR,
    "wordsim353_correlations.csv"
)

OUTPUT_FILE = os.path.join(
    RESULTS_DIR,
    "wordsim353_correlation_comparison.png"
)

# 2. Load correlation results
df = pd.read_csv(INPUT_FILE)

# 3. Prepare chart data
models = df["Model"]
pearson = df["Pearson"].astype(float)
spearman = df["Spearman"].astype(float)

x = np.arange(len(models))
width = 0.35

# 4. Create chart
plt.figure(figsize=(11, 6))

bars1 = plt.bar(
    x - width / 2,
    pearson,
    width,
    label="Pearson"
)

bars2 = plt.bar(
    x + width / 2,
    spearman,
    width,
    label="Spearman"
)

# 5. Add values above bars
for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        plt.text(
            bar.get_x() + bar.get_width() / 2,
            height + 0.008,
            f"{height:.3f}",
            ha="center",
            va="bottom",
            fontsize=9
        )

# 6. Chart formatting
plt.title(
    "WordSim-353: Model Correlation with Human Ratings",
    fontsize=13
)

plt.xlabel("Embedding Models")
plt.ylabel("Correlation Coefficient")

plt.xticks(x, models, rotation=15)
plt.ylim(0, 0.8)

plt.legend()
plt.grid(axis="y", linestyle="--", alpha=0.4)

plt.tight_layout()

# 7. Save chart
plt.savefig(
    OUTPUT_FILE,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("Chart saved successfully:")
print(OUTPUT_FILE)
