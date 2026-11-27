
# 14 - Models Comparison Visualization

import os
import numpy as np
import matplotlib.pyplot as plt

from gensim.models import Word2Vec, FastText

# Project paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODELS_DIR = os.path.join(BASE_DIR, "models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

os.makedirs(RESULTS_DIR, exist_ok=True)

# Load models
cbow_model = Word2Vec.load(
    os.path.join(MODELS_DIR, "cbow_model.model")
)

skipgram_model = Word2Vec.load(
    os.path.join(MODELS_DIR, "skipgram_model.model")
)

fasttext_model = FastText.load(
    os.path.join(MODELS_DIR, "fasttext_model.model")
)

# Load GloVe
glove_vectors = np.load(
    os.path.join(MODELS_DIR, "glove_model.npy")
)

with open(
    os.path.join(RESULTS_DIR, "glove_vocabulary.txt"),
    "r",
    encoding="utf-8"
) as file:

    glove_vocabulary = file.read().splitlines()

# Create GloVe index
glove_word_index = {
    word: index
    for index, word in enumerate(glove_vocabulary)
}

# Common vocabulary
common_words = [
    word for word in glove_vocabulary
    if word in cbow_model.wv.key_to_index
    and word in skipgram_model.wv.key_to_index
    and word in fasttext_model.wv.key_to_index
]

# Prepare vectors
models = {
    "CBOW": np.array([
        cbow_model.wv[word] for word in common_words
    ]),

    "Skip-gram": np.array([
        skipgram_model.wv[word] for word in common_words
    ]),

    "GloVe": np.array([
        glove_vectors[glove_word_index[word]]
        for word in common_words
    ]),

    "FastText": np.array([
        fasttext_model.wv[word] for word in common_words
    ])
}

# Target words
target_words = ["king", "computer", "science"]

# Store average similarities
average_scores = {}

for model_name, vectors in models.items():

    scores = []

    # Normalize vectors
    norms = np.linalg.norm(
        vectors,
        axis=1,
        keepdims=True
    )

    normalized_vectors = vectors / (norms + 1e-10)

    for target_word in target_words:

        target_index = common_words.index(target_word)

        target_vector = normalized_vectors[target_index]

        similarities = np.dot(
            normalized_vectors,
            target_vector
        )

        # Remove target word itself
        similarities[target_index] = -1

        # Find top 10 similarities
        top_10 = np.sort(similarities)[-10:]

        average_score = np.mean(top_10)

        scores.append(average_score)

    average_scores[model_name] = scores

# Print results
print("Average Top-10 Similarity Scores")
print("--------------------------------")

for model_name, scores in average_scores.items():

    print("\n", model_name)

    for word, score in zip(target_words, scores):

        print(word, ":", round(score, 4))

# Plot chart
x = np.arange(len(target_words))

width = 0.2

plt.figure(figsize=(10, 6))

for index, (model_name, scores) in enumerate(
    average_scores.items()
):

    plt.bar(
        x + (index - 1.5) * width,
        scores,
        width,
        label=model_name
    )

plt.xlabel("Target Words")
plt.ylabel("Average Cosine Similarity")

plt.title("Word Embeddings Models Comparison")

plt.xticks(x, target_words)

plt.legend()

plt.tight_layout()

# Save chart
chart_path = os.path.join(
    RESULTS_DIR,
    "model_similarity_comparison.png"
)

plt.savefig(chart_path, dpi=300)

plt.show()

print("\nVisualization completed!")
print("Chart saved at:", chart_path)
