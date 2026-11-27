
# 04 - Word2Vec Training Data Preparation

import os

# Set project paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

DATA_PATH = os.path.join(BASE_DIR, "data", "text8_preprocessed.txt")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

# Create results folder
os.makedirs(RESULTS_DIR, exist_ok=True)

# Check dataset
if not os.path.exists(DATA_PATH):
    print("Dataset not found!")
    exit()

# Read dataset
print("Loading dataset...")

with open(DATA_PATH, "r", encoding="utf-8") as file:
    text = file.read()

# Split text into words
words = text.split()

print("Dataset loaded successfully!")
print("Total words:", len(words))

# Select a small part of the dataset
sample_words = words[:100]

# Set context window size
window_size = 2

# Create Skip-gram training pairs
training_pairs = []

for i in range(len(sample_words)):

    center_word = sample_words[i]

    start = max(0, i - window_size)
    end = min(len(sample_words), i + window_size + 1)

    for j in range(start, end):

        if i != j:

            context_word = sample_words[j]

            training_pairs.append((center_word, context_word))

# Display results
print("\nSkip-gram Training Pairs")
print("-------------------------")

for center, context in training_pairs[:20]:
    print(center, "->", context)

# Display statistics
print("\nTraining Data Information")
print("-------------------------")

print("Sample words:", len(sample_words))
print("Window size:", window_size)
print("Training pairs:", len(training_pairs))

# Save training pairs
output_path = os.path.join(
    RESULTS_DIR,
    "word2vec_training_pairs.txt"
)

with open(output_path, "w", encoding="utf-8") as file:

    for center, context in training_pairs:
        file.write(f"{center} {context}\n")

print("\nTraining pairs saved successfully!")
print("Output file:", output_path)

print("\nWord2Vec data preparation completed!")
