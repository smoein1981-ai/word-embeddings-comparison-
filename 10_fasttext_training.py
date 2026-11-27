# 10 - FastText Model Training

import os
from gensim.models import FastText
from gensim.models.word2vec import Text8Corpus

# Project paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_PATH = os.path.join(
    BASE_DIR, "data", "text8_preprocessed.txt"
)

MODELS_DIR = os.path.join(BASE_DIR, "models")

# Create models folder
os.makedirs(MODELS_DIR, exist_ok=True)

# Check dataset
if not os.path.exists(DATA_PATH):
    print("Dataset not found!")
    exit()

# Load dataset
print("Loading dataset...")

sentences = Text8Corpus(DATA_PATH)

print("Dataset loaded successfully!")

# Set model parameters
vector_size = 100
window_size = 5
min_count = 5
workers = 4
epochs = 5

# Train FastText model
print("\nTraining FastText model...")

fasttext_model = FastText(
    sentences=Text8Corpus(DATA_PATH),
    vector_size=vector_size,
    window=window_size,
    min_count=min_count,
    workers=workers,
    sg=1,
    epochs=epochs,
    min_n=3,
    max_n=6
)

print("FastText model trained successfully!")

# Save model
model_path = os.path.join(
    MODELS_DIR, "fasttext_model.model"
)

fasttext_model.save(model_path)

# Display model information
print("\nFastText Model Information")
print("-------------------------")

print("Vocabulary size:", len(fasttext_model.wv))
print("Vector size:", vector_size)
print("Window size:", window_size)
print("Minimum word count:", min_count)
print("Minimum character n-gram:", 3)
print("Maximum character n-gram:", 6)
print("Epochs:", epochs)

# Find similar words
print("\nWords similar to 'king'")

similar_words = fasttext_model.wv.most_similar(
    "king", topn=10
)

for word, score in similar_words:
    print(word, ":", round(score, 4))

print("\nFastText model saved successfully!")
print("Model path:", model_path)

print("\nFastText training completed!")