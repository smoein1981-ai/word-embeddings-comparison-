# 01 - Text8 Dataset Exploration

import os
from collections import Counter

# Set project paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_PATH = os.path.join(BASE_DIR, "data", "text8")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

# Create results folder
os.makedirs(RESULTS_DIR, exist_ok=True)

# Check if dataset exists
if not os.path.exists(DATA_PATH):
    print("Text8 dataset not found!")
    exit()

# Read dataset
print("Loading Text8 dataset...")

with open(DATA_PATH, "r", encoding="utf-8") as file:
    text = file.read()

print("Dataset loaded!")

# Split text into words
words = text.split()

# Calculate basic information
total_words = len(words)
unique_words = len(set(words))
file_size = os.path.getsize(DATA_PATH)

print("\nDataset Information")
print("-------------------------")

print("File size:", file_size, "bytes")
print("Total words:", total_words)
print("Unique words:", unique_words)

# Count word frequencies
word_counts = Counter(words)

# Find 20 most common words
top_words = word_counts.most_common(20)

print("\nTop 20 Most Frequent Words")
print("-------------------------")

for word, count in top_words:
    print(word, ":", count)

# Calculate average frequency
average_frequency = total_words / unique_words

print("\nVocabulary Statistics")
print("-------------------------")
print("Vocabulary size:", unique_words)
print("Average frequency:", round(average_frequency, 2))

# Save results in a text file
output_path = os.path.join(RESULTS_DIR, "text8_exploration.txt")

with open(output_path, "w", encoding="utf-8") as file:

    file.write("TEXT8 DATASET EXPLORATION\n")
    file.write("-------------------------\n")

    file.write(f"File size: {file_size} bytes\n")
    file.write(f"Total words: {total_words}\n")
    file.write(f"Unique words: {unique_words}\n")
    file.write(f"Vocabulary size: {unique_words}\n")
    file.write(f"Average frequency: {average_frequency:.2f}\n")

    file.write("\nTop 20 Most Frequent Words\n")
    file.write("-------------------------\n")

    for word, count in top_words:
        file.write(f"{word}: {count}\n")

print("\nResults saved successfully!")
print("Output file:", output_path)

print("\nTask completed!")
