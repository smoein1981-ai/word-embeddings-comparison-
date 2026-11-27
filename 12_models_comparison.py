# 12 - Word Embeddings Models Comparison

import os
import numpy as np
from gensim.models import Word2Vec, FastText

# Project paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODELS_DIR = os.path.join(BASE_DIR, "models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

os.makedirs(RESULTS_DIR, exist_ok=True)

# Load Word2Vec CBOW
cbow_model = Word2Vec.load(
    os.path.join(MODELS_DIR, "cbow_model.model")
)

# Load Word2Vec Skip-gram
skipgram_model = Word2Vec.load(
    os.path.join(MODELS_DIR, "skipgram_model.model")
)

# Load FastText
fasttext_model = FastText.load(
    os.path.join(MODELS_DIR, "fasttext_model.model")
)

# Load GloVe
glove_vectors = np.load(
    os.path.join(MODELS_DIR, "glove_model.npy")
)

# Load GloVe vocabulary
with open(
    os.path.join(RESULTS_DIR, "glove_vocabulary.txt"),
    "r",
    encoding="utf-8"
) as file:
    glove_vocabulary = file.read().splitlines()

# Select common vocabulary
common_words = [
    word for word in glove_vocabulary
    if word in cbow_model.wv.key_to_index
    and word in skipgram_model.wv.key_to_index
    and word in fasttext_model.wv.key_to_index
]

print("Common vocabulary size:", len(common_words))

# Similarity calculation
def calculate_similarity(vector1, vector2):

    similarity = np.dot(vector1, vector2) / (
        np.linalg.norm(vector1)
        * np.linalg.norm(vector2)
        + 1e-10
    )

    return float(similarity)


# Find similar words
def find_similar_words(target_word, vectors, words):

    target_index = words.index(target_word)
    target_vector = vectors[target_index]

    similarities = []

    for index, word in enumerate(words):

        if word == target_word:
            continue

        score = calculate_similarity(
            target_vector,
            vectors[index]
        )

        similarities.append((word, score))

    similarities.sort(
        key=lambda item: item[1],
        reverse=True
    )

    return similarities[:10]


# Prepare model vectors
cbow_vectors = np.array([
    cbow_model.wv[word] for word in common_words
])

skipgram_vectors = np.array([
    skipgram_model.wv[word] for word in common_words
])

fasttext_vectors = np.array([
    fasttext_model.wv[word] for word in common_words
])

glove_vectors_common = np.array([
    glove_vectors[glove_vocabulary.index(word)]
    for word in common_words
])

# Compare models
models = {
    "Word2Vec CBOW": cbow_vectors,
    "Word2Vec Skip-gram": skipgram_vectors,
    "GloVe": glove_vectors_common,
    "FastText": fasttext_vectors
}

# Save comparison results
output_path = os.path.join(
    RESULTS_DIR, "models_comparison.txt"
)

with open(output_path, "w", encoding="utf-8") as file:

    file.write("WORD EMBEDDINGS MODELS COMPARISON\n")
    file.write("---------------------------------\n")

    file.write(
        "Common vocabulary size: "
        + str(len(common_words)) + "\n"
    )

    for model_name, vectors in models.items():

        print("\n", model_name)
        file.write("\n" + model_name + "\n")
        file.write("-------------------------\n")

        results = find_similar_words(
            "king",
            vectors,
            common_words
        )

        for word, score in results:

            result = f"{word}: {score:.4f}"

            print(result)
            file.write(result + "\n")

print("\nModel comparison completed!")
print("Results saved at:", output_path)