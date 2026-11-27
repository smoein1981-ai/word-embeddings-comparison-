# 06 - Word2Vec Model Evaluation

import os
from gensim.models import Word2Vec

# Project paths
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models")
RESULTS_DIR = os.path.join(BASE_DIR, "results")

# Create results folder
os.makedirs(RESULTS_DIR, exist_ok=True)

# Load trained models
cbow_model = Word2Vec.load(
    os.path.join(MODELS_DIR, "cbow_model.model")
)

skipgram_model = Word2Vec.load(
    os.path.join(MODELS_DIR, "skipgram_model.model")
)

# Select some word pairs
word_pairs = [
    ("king", "queen"),
    ("man", "woman"),
    ("paris", "france"),
    ("good", "bad")
]

# Open results file
output_path = os.path.join(
    RESULTS_DIR, "word2vec_evaluation.txt"
)

with open(output_path, "w", encoding="utf-8") as file:

    # Evaluate CBOW
    file.write("CBOW MODEL EVALUATION\n")
    file.write("-------------------------\n")

    for word1, word2 in word_pairs:
        score = cbow_model.wv.similarity(word1, word2)

        result = f"{word1} - {word2}: {score:.4f}"

        print(result)
        file.write(result + "\n")

    # Evaluate Skip-gram
    file.write("\nSKIP-GRAM MODEL EVALUATION\n")
    file.write("-------------------------\n")

    for word1, word2 in word_pairs:
        score = skipgram_model.wv.similarity(word1, word2)

        result = f"{word1} - {word2}: {score:.4f}"

        print(result)
        file.write(result + "\n")

    # Word analogy test
    file.write("\nWORD ANALOGY TEST\n")
    file.write("-------------------------\n")

    print("\nCBOW Word Analogy:")
    cbow_result = cbow_model.wv.most_similar(
        positive=["king", "woman"],
        negative=["man"],
        topn=5
    )

    for word, score in cbow_result:
        result = f"{word}: {score:.4f}"
        print(result)
        file.write(result + "\n")

    print("\nSkip-gram Word Analogy:")
    skipgram_result = skipgram_model.wv.most_similar(
        positive=["king", "woman"],
        negative=["man"],
        topn=5
    )

    for word, score in skipgram_result:
        result = f"{word}: {score:.4f}"
        print(result)
        file.write(result + "\n")

print("\nEvaluation completed successfully!")
print("Results saved in:", output_path)