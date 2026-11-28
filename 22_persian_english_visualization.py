
import os
import pandas as pd
import matplotlib.pyplot as plt
import arabic_reshaper
from bidi.algorithm import get_display

# 1. Project paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RESULTS_DIR = os.path.join(BASE_DIR, "results")

INPUT_FILE = os.path.join(
    RESULTS_DIR,
    "persian_english_comparison.csv"
)

OUTPUT_FILE = os.path.join(
    RESULTS_DIR,
    "persian_english_similarity_comparison.png"
)

# 2. Load data
df = pd.read_csv(INPUT_FILE)

# 3. Prepare Persian labels
labels = []

for _, row in df.iterrows():
    persian_word = get_display(
        arabic_reshaper.reshape(str(row["Persian Word"]))
    )
    english_word = str(row["English Word"])

    labels.append(f"{persian_word} / {english_word}")

# 4. Sort by cosine similarity
df["Cosine Similarity"] = pd.to_numeric(
    df["Cosine Similarity"]
)

df["Chart Label"] = labels
df = df.sort_values("Cosine Similarity", ascending=True)

# 5. Create chart
plt.figure(figsize=(12, 9))

bars = plt.barh(
    df["Chart Label"],
    df["Cosine Similarity"]
)

# 6. Add values
for bar in bars:
    width = bar.get_width()

    plt.text(
        width + 0.008,
        bar.get_y() + bar.get_height() / 2,
        f"{width:.4f}",
        va="center",
        fontsize=9
    )

# 7. Chart formatting
plt.title(
    "Cosine Similarity of Persian-English Word Pairs",
    fontsize=13
)

plt.xlabel("Cosine Similarity")
plt.ylabel("Persian / English Word Pairs")

plt.xlim(0, 0.7)
plt.grid(axis="x", linestyle="--", alpha=0.4)

plt.tight_layout()

# 8. Save chart
plt.savefig(
    OUTPUT_FILE,
    dpi=300,
    bbox_inches="tight"
)

plt.show()

print("Chart saved successfully:")
print(OUTPUT_FILE)
