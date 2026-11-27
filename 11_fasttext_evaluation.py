# 11 - FastText Model Evaluation

import os
from gensim.models import FastText

# Project paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODELS_DIR = os.path.join(BASE_DIR, "models")

# Load FastText model
print("Loading FastText model...")

model_path = os.path.join(
    MODELS_DIR, "fasttext_model.model"
)

fasttext_model = FastText.load(model_path)

print("Model loaded successfully!")

# Display model information
print("\nFastText Model Information")
print("-------------------------")

print("Vocabulary size:", len(fasttext_model.wv))
print("Vector dimensions:", fasttext_model.wv.vector_size)

# Find similar words
def find_similar_words(word, top_n=10):

    print("\nWords similar to:", word)

    similar_words = fasttext_model.wv.most_similar(
        word, topn=top_n
    )

    for similar_word, score in similar_words:
        print(similar_word, ":", round(score, 4))


# Test known words
find_similar_words("king")
find_similar_words("computer")
find_similar_words("science")

# Test out-of-vocabulary words
print("\nOut-of-Vocabulary Test")
print("-------------------------")

test_words = [
    "kingdom",
    "computerized",
    "neuralnetwork"
]

for word in test_words:

    if word in fasttext_model.wv.key_to_index:
        print(word, ": Available in vocabulary")

    else:
        print(word, ": Not in vocabulary")

        vector = fasttext_model.wv[word]

        print("Vector generated successfully!")
        print("Vector dimensions:", len(vector))

print("\nFastText evaluation completed!")