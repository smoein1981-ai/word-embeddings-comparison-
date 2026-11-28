
# 16 - WordSim-353 Error Analysis

import os
import pandas as pd


# --------------------------------------------------
# 1. Project Paths
# --------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

RESULTS_DIR = os.path.join(BASE_DIR, "results")

input_path = os.path.join(
    RESULTS_DIR,
    "wordsim353_pair_results.csv"
)

output_path = os.path.join(
    RESULTS_DIR,
    "wordsim353_error_analysis.csv"
)


# --------------------------------------------------
# 2. Load Evaluation Results
# --------------------------------------------------

data = pd.read_csv(input_path)

print("WordSim-353 results loaded successfully!")
print("Total word pairs:", len(data))


# --------------------------------------------------
# 3. Define Models
# --------------------------------------------------

models = [
    "CBOW",
    "Skip-gram",
    "GloVe",
    "GloVe-Pretrained",
    "FastText"
]

all_results = []


# --------------------------------------------------
# 4. Analyze Ranking Differences
# --------------------------------------------------

for model_name in models:

    valid_data = data[
        data[model_name].notna()
    ].copy()

    if len(valid_data) < 2:
        continue

    # Calculate relative ranks
    valid_data["Human Rank"] = (
        valid_data["Human Score"].rank(pct=True)
    )

    valid_data["Model Rank"] = (
        valid_data[model_name].rank(pct=True)
    )

    # Positive value:
    # Model gives a higher relative similarity ranking
    # than human judgment.

    # Negative value:
    # Model gives a lower relative similarity ranking.

    valid_data["Rank Difference"] = (
        valid_data["Model Rank"]
        - valid_data["Human Rank"]
    )

    valid_data["Model"] = model_name

    all_results.append(valid_data)


# --------------------------------------------------
# 5. Combine Results
# --------------------------------------------------

error_df = pd.concat(
    all_results,
    ignore_index=True
)

error_df["Absolute Difference"] = (
    error_df["Rank Difference"].abs()
)


# --------------------------------------------------
# 6. Select Important Columns
# --------------------------------------------------

columns = [
    "Model",
    "Word 1",
    "Word 2",
    "Human Score",
    "CBOW",
    "Skip-gram",
    "GloVe",
    "GloVe-Pretrained",
    "FastText",
    "Human Rank",
    "Model Rank",
    "Rank Difference",
    "Absolute Difference"
]

error_df = error_df[columns]


# --------------------------------------------------
# 7. Save Results
# --------------------------------------------------

error_df.to_csv(
    output_path,
    index=False,
    encoding="utf-8-sig"
)

print("\nError analysis saved successfully!")
print("Output:", output_path)


# --------------------------------------------------
# 8. Display Largest Differences
# --------------------------------------------------

for model_name in models:

    model_data = error_df[
        error_df["Model"] == model_name
    ]

    if model_data.empty:
        continue

    print("\n======================================")
    print("Model:", model_name)
    print("Evaluated pairs:", len(model_data))
    print("======================================")

    # Model assigns higher relative similarity
    # than human judgment.

    overestimated = model_data.sort_values(
        "Rank Difference",
        ascending=False
    ).head(5)

    print("\nPairs with higher model ranking:")

    print(
        overestimated[
            [
                "Word 1",
                "Word 2",
                "Human Score",
                model_name,
                "Rank Difference"
            ]
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )

    # Model assigns lower relative similarity
    # than human judgment.

    underestimated = model_data.sort_values(
        "Rank Difference",
        ascending=True
    ).head(5)

    print("\nPairs with lower model ranking:")

    print(
        underestimated[
            [
                "Word 1",
                "Word 2",
                "Human Score",
                model_name,
                "Rank Difference"
            ]
        ].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}"
        )
    )


# --------------------------------------------------
# 9. Finish
# --------------------------------------------------

print("\nWordSim-353 error analysis completed!")
