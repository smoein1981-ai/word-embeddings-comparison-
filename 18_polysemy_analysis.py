
# 18 - Polysemy Analysis

import os
import pandas as pd

from gensim.models import Word2Vec, FastText


# --------------------------------------------------
# 1. Project Paths
# --------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODELS_DIR = os.path.join(BASE_DIR, "models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

os.makedirs(RESULTS_DIR, exist_ok=True)


# --------------------------------------------------
# 2. Load Models
# --------------------------------------------------

print("Loading models...")

cbow_model = Word2Vec.load(
    os.path.join(MODELS_DIR, "cbow_model.model")
)

skipgram_model = Word2Vec.load(
    os.path.join(MODELS_DIR, "skipgram_model.model")
)

fasttext_model = FastText.load(
    os.path.join(MODELS_DIR, "fasttext_model.model")
)

glove_vectors = pd.read_csv(
    os.path.join(RESULTS_DIR, "glove_vocabulary.txt"),
    header=None,
    names=["word"]
)["word"].tolist()

import numpy as np

glove_matrix = np.load(
    os.path.join(MODELS_DIR, "glove_model.npy")
)

glove_word_to_index = {
    word: index
    for index, word in enumerate(glove_vectors)
}

print("All models loaded successfully!")


# --------------------------------------------------
# 3. Define Polysemous Words
# --------------------------------------------------

target_words = [
    "bank",
    "apple",
    "java",
    "light"
]

top_n = 10

results = []


# --------------------------------------------------
# 4. Word2Vec and FastText Neighbors
# --------------------------------------------------

def get_neighbors(model, word, model_name):

    if word not in model.wv.key_to_index:
        return []

    return model.wv.most_similar(
        word,
        topn=top_n
    )


# --------------------------------------------------
# 5. GloVe Neighbors
# --------------------------------------------------

def get_glove_neighbors(word):

    if word not in glove_word_to_index:
        return []

    word_index = glove_word_to_index[word]

    target_vector = glove_matrix[word_index]

    similarities = []

    for candidate, candidate_index in glove_word_to_index.items():

        if candidate == word:
            continue

        candidate_vector = glove_matrix[candidate_index]

        denominator = (
            np.linalg.norm(target_vector)
            * np.linalg.norm(candidate_vector)
        )

        if denominator == 0:
            continue

        similarity = np.dot(
            target_vector,
            candidate_vector
        ) / denominator

        similarities.append(
            (candidate, float(similarity))
        )

    similarities.sort(
        key=lambda item: item[1],
        reverse=True
    )

    return similarities[:top_n]


# --------------------------------------------------
# 6. Analyze Target Words
# --------------------------------------------------

for word in target_words:

    print("\n====================================")
    print("Target word:", word)
    print("====================================")

    model_outputs = {
        "CBOW": get_neighbors(cbow_model, word, "CBOW"),
        "Skip-gram": get_neighbors(skipgram_model, word, "Skip-gram"),
        "GloVe": get_glove_neighbors(word),
        "FastText": get_neighbors(fasttext_model, word, "FastText")
    }

    for model_name, neighbors in model_outputs.items():

        print("\nModel:", model_name)

        if not neighbors:
            print("Word not found in vocabulary.")
            continue

        for rank, (neighbor, similarity) in enumerate(
            neighbors,
            start=1
        ):

            print(
                f"{rank:2}. {neighbor:20} "
                f"Similarity: {similarity:.4f}"
            )

            results.append({
                "Target Word": word,
                "Model": model_name,
                "Rank": rank,
                "Neighbor": neighbor,
                "Cosine Similarity": similarity
            })


# --------------------------------------------------
# 7. Save Results
# --------------------------------------------------

results_df = pd.DataFrame(results)

output_path = os.path.join(
    RESULTS_DIR,
    "polysemy_analysis.csv"
)

results_df.to_csv(
    output_path,
    index=False,
    encoding="utf-8-sig"
)

print("\n====================================")
print("Polysemy analysis completed!")
print("Results saved to:", output_path)
print("Total neighbor records:", len(results_df))
