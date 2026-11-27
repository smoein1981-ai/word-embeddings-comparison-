# 07 - GloVe Data Preparation

import os
from collections import Counter
import numpy as np

# Project paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_PATH = os.path.join(
    BASE_DIR, "data", "text8_preprocessed.txt"
)

RESULTS_DIR = os.path.join(BASE_DIR, "results")

# Create results folder
os.makedirs(RESULTS_DIR, exist_ok=True)

# Load dataset
print("Loading dataset...")

with open(DATA_PATH, "r", encoding="utf-8") as file:
    words = file.read().split()

print("Dataset loaded successfully!")

# Count word frequencies
word_counts = Counter(words)

# Select 1000 most frequent words
vocabulary = [
    word for word, count in word_counts.most_common(1000)
]

# Create word-to-index dictionary
word_to_index = {}

for index, word in enumerate(vocabulary):
    word_to_index[word] = index

# Create co-occurrence matrix
vocab_size = len(vocabulary)

co_matrix = np.zeros(
    (vocab_size, vocab_size),
    dtype=np.float32
)

# Set context window
window_size = 5

print("Building co-occurrence matrix...")

# Process words
for i, word in enumerate(words):

    if word not in word_to_index:
        continue

    center_index = word_to_index[word]

    start = max(0, i - window_size)
    end = min(len(words), i + window_size + 1)

    for j in range(start, end):

        if i == j:
            continue

        context_word = words[j]

        if context_word in word_to_index:

            context_index = word_to_index[context_word]

            co_matrix[center_index][context_index] += 1

print("Co-occurrence matrix created!")

# Display information
print("\nGloVe Data Information")
print("-------------------------")

print("Vocabulary size:", vocab_size)
print("Matrix shape:", co_matrix.shape)
print("Window size:", window_size)
print("Total co-occurrences:", int(co_matrix.sum()))

# Save matrix
matrix_path = os.path.join(
    RESULTS_DIR, "glove_cooccurrence_matrix.npy"
)

np.save(matrix_path, co_matrix)

# Save vocabulary
vocabulary_path = os.path.join(
    RESULTS_DIR, "glove_vocabulary.txt"
)

with open(vocabulary_path, "w", encoding="utf-8") as file:
    for word in vocabulary:
        file.write(word + "\n")

print("\nGloVe data saved successfully!")
print("Matrix path:", matrix_path)
print("Vocabulary path:", vocabulary_path)