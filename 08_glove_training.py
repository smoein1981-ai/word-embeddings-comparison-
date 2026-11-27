# 08 - GloVe Model Training

import os
import numpy as np

# Project paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

RESULTS_DIR = os.path.join(BASE_DIR, "results")
MODELS_DIR = os.path.join(BASE_DIR, "models")

os.makedirs(MODELS_DIR, exist_ok=True)

# Load co-occurrence matrix
print("Loading co-occurrence matrix...")

co_matrix = np.load(
    os.path.join(RESULTS_DIR, "glove_cooccurrence_matrix.npy")
)

print("Matrix loaded successfully!")

# Model parameters
vocab_size = co_matrix.shape[0]
embedding_size = 100
learning_rate = 0.05
epochs = 20

# Initialize word vectors
np.random.seed(42)

word_vectors = np.random.uniform(
    -0.5, 0.5,
    (vocab_size, embedding_size)
).astype(np.float32)

context_vectors = np.random.uniform(
    -0.5, 0.5,
    (vocab_size, embedding_size)
).astype(np.float32)

# Initialize bias values
word_bias = np.zeros(vocab_size, dtype=np.float32)
context_bias = np.zeros(vocab_size, dtype=np.float32)

# GloVe weighting parameters
x_max = 100
alpha = 0.75

print("\nStarting GloVe training...")

# Training loop
for epoch in range(epochs):

    total_loss = 0.0

    for i in range(vocab_size):

        for j in range(vocab_size):

            x = co_matrix[i, j]

            if x == 0:
                continue

            # Weighting function
            weight = min((x / x_max) ** alpha, 1.0)

            # Calculate prediction
            prediction = (
                np.dot(word_vectors[i], context_vectors[j])
                + word_bias[i]
                + context_bias[j]
            )

            # Calculate error
            error = prediction - np.log(x)

            # Calculate loss
            total_loss += 0.5 * weight * (error ** 2)

            # Calculate gradients
            gradient = weight * error

            word_gradient = (
                gradient * context_vectors[j]
            )

            context_gradient = (
                gradient * word_vectors[i]
            )

            # Update word vectors
            word_vectors[i] -= (
                learning_rate * word_gradient
            )

            context_vectors[j] -= (
                learning_rate * context_gradient
            )

            # Update bias values
            word_bias[i] -= learning_rate * gradient
            context_bias[j] -= learning_rate * gradient

    print(
        "Epoch:",
        epoch + 1,
        "| Loss:",
        round(float(total_loss), 4)
    )

# Combine word and context vectors
glove_vectors = word_vectors + context_vectors

# Save model
model_path = os.path.join(
    MODELS_DIR, "glove_model.npy"
)

np.save(model_path, glove_vectors)

print("\nGloVe model trained successfully!")
print("Vocabulary size:", vocab_size)
print("Embedding size:", embedding_size)
print("Epochs:", epochs)
print("Model saved at:", model_path)