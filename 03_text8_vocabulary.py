
# 03 - Text8 Vocabulary Analysis

import os
from collections import Counter

# Set project paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_PATH = os.path.join(BASE_DIR, "data", "text8_preprocessed.txt")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

# Create results folder
os.makedirs(RESULTS_DIR, exist_ok=True)

# Check dataset
if not os.path.exists(DATA_PATH):
    print("Preprocessed dataset not found!")
    exit()

# Read dataset
print("Loading preprocessed dataset...")

with open(DATA_PATH, "r", encoding="utf-8") as file:
    text = file.read()

# Split text into words
words = text.split()

print("Dataset loaded successfully!")

# Count word frequencies
word_counts = Counter(words)

# Set minimum word frequency
min_count = 5

# Create vocabulary
vocabulary = []

for word, count in word_counts.items():
    if count >= min_count:
        vocabulary.append((word, count))

# Sort vocabulary by frequency
vocabulary.sort(key=lambda x: x[1], reverse=True)

# Calculate vocabulary information
total_words = len(words)
original_vocabulary_size = len(word_counts)
filtered_vocabulary_size = len(vocabulary)

print("\nVocabulary Information")
print("-------------------------")

print("Total words:", total_words)
print("Original vocabulary size:", original_vocabulary_size)
print("Filtered vocabulary size:", filtered_vocabulary_size)
print("Minimum word frequency:", min_count)

# Show top 20 words
print("\nTop 20 Words")
print("-------------------------")

for word, count in vocabulary[:20]:
    print(word, ":", count)

# Save vocabulary
output_path = os.path.join(RESULTS_DIR, "vocabulary.txt")

with open(output_path, "w", encoding="utf-8") as file:

    for word, count in vocabulary:
        file.write(f"{word} {count}\n")

print("\nVocabulary saved successfully!")
print("Output file:", output_path)

print("\nVocabulary analysis completed!")
