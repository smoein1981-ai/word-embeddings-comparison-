
# 15 - WordSim-353 Evaluation

import os
import numpy as np
import pandas as pd

from scipy.stats import pearsonr, spearmanr
from gensim.models import Word2Vec, FastText, KeyedVectors


# --------------------------------------------------
# 1. Project Paths
# --------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_DIR = os.path.join(BASE_DIR, "data", "wordsim353")
MODELS_DIR = os.path.join(BASE_DIR, "models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

os.makedirs(RESULTS_DIR, exist_ok=True)


# --------------------------------------------------
# 2. Load WordSim-353 Dataset
# --------------------------------------------------

dataset_path = os.path.join(DATA_DIR, "combined.csv")

data = pd.read_csv(dataset_path)

print("WordSim-353 dataset loaded successfully!")
print("Total word pairs:", len(data))


# --------------------------------------------------
# 3. Load Trained Models
# --------------------------------------------------

print("\nLoading models...")

# Word2Vec CBOW
cbow_model = Word2Vec.load(
    os.path.join(MODELS_DIR, "cbow_model.model")
)

# Word2Vec Skip-gram
skipgram_model = Word2Vec.load(
    os.path.join(MODELS_DIR, "skipgram_model.model")
)

# FastText
fasttext_model = FastText.load(
    os.path.join(MODELS_DIR, "fasttext_model.model")
)

# Our NumPy GloVe model
glove_vectors = np.load(
    os.path.join(MODELS_DIR, "glove_model.npy")
)

vocabulary_path = os.path.join(
    RESULTS_DIR,
    "glove_vocabulary.txt"
)

with open(vocabulary_path, "r", encoding="utf-8") as file:
    glove_vocabulary = file.read().splitlines()

glove_word_to_index = {
    word: index
    for index, word in enumerate(glove_vocabulary)
}

# Pretrained GloVe model
pretrained_glove_path = os.path.join(
    BASE_DIR,
    "data",
    "glove_pretrained",
    "glove.6B.100d"
)

pretrained_glove_model = KeyedVectors.load_word2vec_format(
    pretrained_glove_path,
    binary=True
)

print("All models loaded successfully!")


# --------------------------------------------------
# 4. GloVe Cosine Similarity Function
# --------------------------------------------------

def get_glove_similarity(word1, word2):

    if word1 not in glove_word_to_index:
        return None

    if word2 not in glove_word_to_index:
        return None

    vector1 = glove_vectors[
        glove_word_to_index[word1]
    ]

    vector2 = glove_vectors[
        glove_word_to_index[word2]
    ]

    denominator = (
        np.linalg.norm(vector1)
        * np.linalg.norm(vector2)
    )

    if denominator == 0:
        return None

    similarity = np.dot(
        vector1,
        vector2
    ) / denominator

    return float(similarity)


# --------------------------------------------------
# 5. Evaluate One Word Pair
# --------------------------------------------------

def evaluate_word_pair(word1, word2):

    results = {}

    # Word2Vec CBOW
    if (
        word1 in cbow_model.wv.key_to_index
        and word2 in cbow_model.wv.key_to_index
    ):

        results["CBOW"] = float(
            cbow_model.wv.similarity(word1, word2)
        )

    else:
        results["CBOW"] = None

    # Word2Vec Skip-gram
    if (
        word1 in skipgram_model.wv.key_to_index
        and word2 in skipgram_model.wv.key_to_index
    ):

        results["Skip-gram"] = float(
            skipgram_model.wv.similarity(word1, word2)
        )

    else:
        results["Skip-gram"] = None

    # Our trained GloVe
    results["GloVe"] = get_glove_similarity(
        word1,
        word2
    )

    # Pretrained GloVe
    if (
        word1 in pretrained_glove_model.key_to_index
        and word2 in pretrained_glove_model.key_to_index
    ):

        results["GloVe-Pretrained"] = float(
            pretrained_glove_model.similarity(
                word1,
                word2
            )
        )

    else:
        results["GloVe-Pretrained"] = None

    # FastText
    try:

        vector1 = fasttext_model.wv[word1]
        vector2 = fasttext_model.wv[word2]

        denominator = (
            np.linalg.norm(vector1)
            * np.linalg.norm(vector2)
        )

        if denominator == 0:
            results["FastText"] = None

        else:

            similarity = np.dot(
                vector1,
                vector2
            ) / denominator

            results["FastText"] = float(similarity)

    except (KeyError, ValueError):
        results["FastText"] = None

    return results


# --------------------------------------------------
# 6. Evaluate All Word Pairs
# --------------------------------------------------

evaluation_rows = []

for _, row in data.iterrows():

    word1 = str(row["Word 1"]).strip().lower()
    word2 = str(row["Word 2"]).strip().lower()

    human_score = float(row["Human (mean)"])

    model_scores = evaluate_word_pair(
        word1,
        word2
    )

    result_row = {
        "Word 1": word1,
        "Word 2": word2,
        "Human Score": human_score
    }

    result_row.update(model_scores)

    evaluation_rows.append(result_row)


evaluation_df = pd.DataFrame(evaluation_rows)


# --------------------------------------------------
# 7. Calculate Pearson and Spearman Correlations
# --------------------------------------------------

models = [
    "CBOW",
    "Skip-gram",
    "GloVe",
    "GloVe-Pretrained",
    "FastText"
]

correlation_rows = []

for model_name in models:

    valid_data = evaluation_df[
        evaluation_df[model_name].notna()
    ]

    human_scores = valid_data["Human Score"]
    model_scores = valid_data[model_name]

    evaluated_pairs = len(valid_data)

    if evaluated_pairs < 2:
        continue

    pearson_result = pearsonr(
        human_scores,
        model_scores
    )

    spearman_result = spearmanr(
        human_scores,
        model_scores
    )

    correlation_rows.append({

        "Model": model_name,

        "Evaluated Pairs": evaluated_pairs,

        "Pearson": pearson_result.statistic,

        "Spearman": spearman_result.statistic

    })


correlation_df = pd.DataFrame(correlation_rows)


# --------------------------------------------------
# 8. Save Evaluation Results
# --------------------------------------------------

pair_results_path = os.path.join(
    RESULTS_DIR,
    "wordsim353_pair_results.csv"
)

correlation_results_path = os.path.join(
    RESULTS_DIR,
    "wordsim353_correlations.csv"
)

evaluation_df.to_csv(
    pair_results_path,
    index=False,
    encoding="utf-8-sig"
)

correlation_df.to_csv(
    correlation_results_path,
    index=False,
    encoding="utf-8-sig"
)


# --------------------------------------------------
# 9. Display Results
# --------------------------------------------------

print("\nWordSim-353 Evaluation Results")
print("--------------------------------")

print(
    correlation_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.4f}"
    )
)

print("\nEvaluation Summary")
print("-------------------------")

for model_name in models:

    valid_count = evaluation_df[
        model_name
    ].notna().sum()

    print(
        f"{model_name}: "
        f"{valid_count} / {len(data)} word pairs"
    )


print("\nResults saved successfully!")

print("Pair results:", pair_results_path)

print("Correlation results:", correlation_results_path)

print("\nWordSim-353 evaluation completed!")
