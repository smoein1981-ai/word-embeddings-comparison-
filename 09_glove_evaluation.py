# 09 - GloVe Model Evaluation

import os
import numpy as np

# Project paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

RESULTS_DIR = os.path.join(BASE_DIR, "results")
MODELS_DIR = os.path.join(BASE_DIR, "models")

# Load vocabulary
vocabulary_path = os.path.join(
    RESULTS_DIR, "glove_vocabulary.txt"
)

with open(vocabulary_path, "r", encoding="utf-8") as file:
    vocabulary = file.read().splitlines()

# Load GloVe vectors
model_path = os.path.join(
    MODELS_DIR, "glove_model.npy"
)

glove_vectors = np.load(model_path)

# Create word-to-index dictionary
word_to_index = {}

for index, word in enumerate(vocabulary):
    word_to_index[word] = index

# Find similar words
def find_similar_words(target_word, top_n=10):

    if target_word not in word_to_index:
        print("Word not found:", target_word)
        return

    target_index = word_to_index[target_word]

    target_vector = glove_vectors[target_index]

    similarities = []

    for index, word in enumerate(vocabulary):

        if word == target_word:
            continue

        other_vector = glove_vectors[index]

        similarity = np.dot(
            target_vector, other_vector
        ) / (
            np.linalg.norm(target_vector)
            * np.linalg.norm(other_vector)
            + 1e-10
        )

        similarities.append((word, similarity))

    similarities.sort(
        key=lambda x: x[1],
        reverse=True
    )

    print("\nWords similar to:", target_word)

    for word, score in similarities[:top_n]:
        print(word, ":", round(float(score), 4))


# Test words
print("GloVe Model Evaluation")
print("-------------------------")

print("Vocabulary size:", len(vocabulary))
print("Vector dimensions:", glove_vectors.shape[1])

find_similar_words("king")
find_similar_words("computer")
find_similar_words("science")

print("\nGloVe evaluation completed!")