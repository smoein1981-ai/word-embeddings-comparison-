
# 05 - Word2Vec Model Training

import os
from gensim.models import Word2Vec
from gensim.models.word2vec import Text8Corpus

# Set project paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_PATH = os.path.join(BASE_DIR, "data", "text8_preprocessed.txt")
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

# Train CBOW model
print("\nTraining CBOW model...")

cbow_model = Word2Vec(
    sentences=Text8Corpus(DATA_PATH),
    vector_size=vector_size,
    window=window_size,
    min_count=min_count,
    workers=workers,
    sg=0,
    epochs=epochs
)

# Save CBOW model
cbow_path = os.path.join(MODELS_DIR, "cbow_model.model")

cbow_model.save(cbow_path)

print("CBOW model trained successfully!")

# Train Skip-gram model
print("\nTraining Skip-gram model...")

skipgram_model = Word2Vec(
    sentences=Text8Corpus(DATA_PATH),
    vector_size=vector_size,
    window=window_size,
    min_count=min_count,
    workers=workers,
    sg=1,
    epochs=epochs
)

# Save Skip-gram model
skipgram_path = os.path.join(MODELS_DIR, "skipgram_model.model")

skipgram_model.save(skipgram_path)

print("Skip-gram model trained successfully!")

# Display model information
print("\nModel Information")
print("-------------------------")

print("CBOW vocabulary size:", len(cbow_model.wv))
print("Skip-gram vocabulary size:", len(skipgram_model.wv))

print("Vector size:", vector_size)
print("Window size:", window_size)
print("Minimum word count:", min_count)
print("Epochs:", epochs)

# Find similar words
print("\nWords similar to 'king'")

print("\nCBOW Results:")

for word, score in cbow_model.wv.most_similar("king", topn=10):
    print(word, ":", round(score, 4))

print("\nSkip-gram Results:")

for word, score in skipgram_model.wv.most_similar("king", topn=10):
    print(word, ":", round(score, 4))

print("\nBoth Word2Vec models saved successfully!")
print("Word2Vec training completed!")
