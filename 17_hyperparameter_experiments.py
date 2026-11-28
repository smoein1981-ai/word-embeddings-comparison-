
# 17 - Word2Vec Hyperparameter Experiments

import os
import numpy as np
import pandas as pd

from gensim.models import Word2Vec
from gensim.models.word2vec import LineSentence

from scipy.stats import pearsonr, spearmanr


# --------------------------------------------------
# 1. Project Paths
# --------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_DIR = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

corpus_path = os.path.join(
    DATA_DIR,
    "text8_preprocessed.txt"
)

wordsim_path = os.path.join(
    DATA_DIR,
    "wordsim353",
    "combined.csv"
)

experiment_models_dir = os.path.join(
    MODELS_DIR,
    "hyperparameter_experiments"
)

os.makedirs(experiment_models_dir, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)


# --------------------------------------------------
# 2. Check Input Files
# --------------------------------------------------

if not os.path.exists(corpus_path):
    raise FileNotFoundError(
        f"Preprocessed Text8 file not found: {corpus_path}"
    )

if not os.path.exists(wordsim_path):
    raise FileNotFoundError(
        f"WordSim-353 file not found: {wordsim_path}"
    )

print("Input files found successfully!")


# --------------------------------------------------
# 3. Load Dataset
# --------------------------------------------------

print("\nLoading Text8 corpus...")

sentences = LineSentence(corpus_path)

print("Text8 corpus loaded successfully!")

wordsim_data = pd.read_csv(wordsim_path)

print("WordSim-353 loaded successfully!")
print("Total word pairs:", len(wordsim_data))


# --------------------------------------------------
# 4. Define Experiments
# --------------------------------------------------

experiments = [
    {"name": "Dim_50", "vector_size": 50, "window": 5},
    {"name": "Dim_100", "vector_size": 100, "window": 5},
    {"name": "Dim_200", "vector_size": 200, "window": 5},
    {"name": "Window_2", "vector_size": 100, "window": 2},
    {"name": "Window_10", "vector_size": 100, "window": 10}
]

results = []


# --------------------------------------------------
# 5. Train and Evaluate Models
# --------------------------------------------------

for experiment in experiments:

    name = experiment["name"]
    vector_size = experiment["vector_size"]
    window = experiment["window"]

    print("\n====================================")
    print("Experiment:", name)
    print("Vector size:", vector_size)
    print("Window size:", window)
    print("====================================")

    # Train Skip-gram model
    model = Word2Vec(
        sentences=sentences,
        vector_size=vector_size,
        window=window,
        min_count=5,
        workers=4,
        sg=1,
        seed=42,
        epochs=5
    )

    print("Model trained successfully!")
    print("Vocabulary size:", len(model.wv))
    print("Vector dimensions:", model.wv.vector_size)

    # Save model
    model_path = os.path.join(
        experiment_models_dir,
        f"{name}.model"
    )

    model.save(model_path)

    print("Model saved:", model_path)

    # Evaluate on WordSim-353
    human_scores = []
    predicted_scores = []

    for _, row in wordsim_data.iterrows():

        word1 = str(row["Word 1"]).lower()
        word2 = str(row["Word 2"]).lower()

        if (
            word1 in model.wv.key_to_index
            and word2 in model.wv.key_to_index
        ):

            similarity = model.wv.similarity(
                word1,
                word2
            )

            human_scores.append(
                float(row["Human (mean)"])
            )

            predicted_scores.append(
                float(similarity)
            )

    evaluated_pairs = len(human_scores)

    if evaluated_pairs >= 2:

        pearson_value = pearsonr(
            human_scores,
            predicted_scores
        ).statistic

        spearman_value = spearmanr(
            human_scores,
            predicted_scores
        ).statistic

    else:
        pearson_value = np.nan
        spearman_value = np.nan

    results.append({
        "Experiment": name,
        "Vector Size": vector_size,
        "Window Size": window,
        "Vocabulary Size": len(model.wv),
        "Evaluated Pairs": evaluated_pairs,
        "Pearson": pearson_value,
        "Spearman": spearman_value
    })

    print("Evaluated pairs:", evaluated_pairs)
    print(f"Pearson correlation: {pearson_value:.4f}")
    print(f"Spearman correlation: {spearman_value:.4f}")


# --------------------------------------------------
# 6. Save Experiment Results
# --------------------------------------------------

results_df = pd.DataFrame(results)

output_path = os.path.join(
    RESULTS_DIR,
    "hyperparameter_experiments.csv"
)

results_df.to_csv(
    output_path,
    index=False,
    encoding="utf-8-sig"
)


# --------------------------------------------------
# 7. Display Final Comparison
# --------------------------------------------------

print("\n\nHyperparameter Experiment Results")
print("------------------------------------")

print(
    results_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

print("\nResults saved successfully!")
print("Output:", output_path)

print("\nAll hyperparameter experiments completed!")
