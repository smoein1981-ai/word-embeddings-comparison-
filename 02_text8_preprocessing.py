
# 02 - Text8 Dataset Preprocessing

import os
from collections import Counter

# Set project paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_PATH = os.path.join(BASE_DIR, "data", "text8")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

OUTPUT_PATH = os.path.join(BASE_DIR, "data", "text8_preprocessed.txt")

# Check if dataset exists
if not os.path.exists(DATA_PATH):
    print("Text8 dataset not found!")
    exit()

# Read dataset
print("Loading dataset...")

with open(DATA_PATH, "r", encoding="utf-8") as file:
    text = file.read()

print("Dataset loaded successfully!")

# Split text into words
words = text.split()

print("\nOriginal Dataset")
print("-------------------------")
print("Total words:", len(words))

# Clean the words
cleaned_words = []

for word in words:
    word = word.strip()

    if word != "":
        cleaned_words.append(word)

# Count words
total_words = len(cleaned_words)
unique_words = len(set(cleaned_words))

# Count word frequencies
word_counts = Counter(cleaned_words)

# Display preprocessing results
print("\nPreprocessing Results")
print("-------------------------")

print("Total words after cleaning:", total_words)
print("Unique words:", unique_words)
print("Removed empty words:", len(words) - total_words)

# Show 10 most common words
print("\nTop 10 Most Frequent Words")
print("-------------------------")

top_words = word_counts.most_common(10)

for word, count in top_words:
    print(word, ":", count)

# Save cleaned text
with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
    file.write(" ".join(cleaned_words))

print("\nPreprocessed dataset saved successfully!")
print("Output file:", OUTPUT_PATH)

print("\nPreprocessing completed!")