
import os
import csv
import numpy as np


# --------------------------------------------------
# 1. Define file paths
# --------------------------------------------------

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

PERSIAN_FILE = os.path.join(
    BASE_DIR, "data", "fasttext_aligned", "wiki.fa.align.vec"
)

ENGLISH_FILE = os.path.join(
    BASE_DIR, "data", "fasttext_aligned", "wiki.en.align.vec"
)

RESULTS_DIR = os.path.join(BASE_DIR, "results")
OUTPUT_FILE = os.path.join(
    RESULTS_DIR, "persian_english_comparison.csv"
)

VECTOR_SIZE = 300


# --------------------------------------------------
# 2. Define 20 Persian-English word pairs
# --------------------------------------------------

word_pairs = [
    ("کتاب", "book"),
    ("عدالت", "justice"),
    ("آزادی", "freedom"),
    ("عشق", "love"),
    ("صلح", "peace"),
    ("جنگ", "war"),
    ("علم", "science"),
    ("دانش", "knowledge"),
    ("آموزش", "education"),
    ("دانشگاه", "university"),
    ("پزشک", "doctor"),
    ("بیمارستان", "hospital"),
    ("خانواده", "family"),
    ("کودک", "child"),
    ("زن", "woman"),
    ("مرد", "man"),
    ("آب", "water"),
    ("آتش", "fire"),
    ("زمین", "earth"),
    ("خورشید", "sun")
]


# --------------------------------------------------
# 3. Normalize words for matching
# --------------------------------------------------

def normalize_word(word):
    word = word.strip().replace("ي", "ی").replace("ك", "ک")
    return word.casefold()


# --------------------------------------------------
# 4. Extract only required word vectors
# --------------------------------------------------

def extract_vectors(file_path, target_words, language):

    vectors = {}
    total_lines = 0

    print(f"\nReading {language} vectors...")
    print("Please wait. This may take several minutes.")

    with open(
        file_path,
        "r",
        encoding="utf-8",
        errors="replace"
    ) as file:

        # Skip the header line
        next(file)

        for line in file:

            total_lines += 1

            parts = line.rstrip().split()

            if len(parts) != VECTOR_SIZE + 1:
                continue

            word = parts[0]
            normalized = normalize_word(word)

            if normalized in target_words and normalized not in vectors:

                try:
                    vector = np.asarray(
                        parts[1:],
                        dtype=np.float32
                    )

                    vectors[normalized] = vector

                except ValueError:
                    continue

            if total_lines % 500000 == 0:
                print(
                    f"{language}: "
                    f"{total_lines:,} lines scanned"
                )

            if len(vectors) == len(target_words):
                break

    print(f"{language} extraction completed.")
    print(f"Found words: {len(vectors)}")

    return vectors


# --------------------------------------------------
# 5. Prepare target word lists
# --------------------------------------------------

persian_targets = {
    normalize_word(persian): persian
    for persian, english in word_pairs
}

english_targets = {
    normalize_word(english): english
    for persian, english in word_pairs
}


# --------------------------------------------------
# 6. Load selected vectors
# --------------------------------------------------

persian_vectors = extract_vectors(
    PERSIAN_FILE,
    persian_targets,
    "Persian"
)

english_vectors = extract_vectors(
    ENGLISH_FILE,
    english_targets,
    "English"
)


# --------------------------------------------------
# 7. Calculate cosine similarity and distance
# --------------------------------------------------

def cosine_similarity(vector1, vector2):

    norm1 = np.linalg.norm(vector1)
    norm2 = np.linalg.norm(vector2)

    if norm1 == 0 or norm2 == 0:
        return None

    return float(
        np.dot(vector1, vector2) / (norm1 * norm2)
    )


results = []

for persian_word, english_word in word_pairs:

    persian_key = normalize_word(persian_word)
    english_key = normalize_word(english_word)

    if (
        persian_key not in persian_vectors
        or english_key not in english_vectors
    ):
        print(
            f"Missing vector: {persian_word} / {english_word}"
        )
        continue

    similarity = cosine_similarity(
        persian_vectors[persian_key],
        english_vectors[english_key]
    )

    if similarity is None:
        continue

    distance = 1 - similarity

    results.append({
        "Persian Word": persian_word,
        "English Word": english_word,
        "Cosine Similarity": round(similarity, 4),
        "Cosine Distance": round(distance, 4)
    })


# --------------------------------------------------
# 8. Save results to CSV
# --------------------------------------------------

os.makedirs(RESULTS_DIR, exist_ok=True)

with open(
    OUTPUT_FILE,
    "w",
    newline="",
    encoding="utf-8-sig"
) as file:

    fieldnames = [
        "Persian Word",
        "English Word",
        "Cosine Similarity",
        "Cosine Distance"
    ]

    writer = csv.DictWriter(
        file,
        fieldnames=fieldnames
    )

    writer.writeheader()
    writer.writerows(results)


# --------------------------------------------------
# 9. Display results
# --------------------------------------------------

print("\nPersian-English Word Comparison")
print("--------------------------------")

for item in results:
    print(
        f"{item['Persian Word']:10} | "
        f"{item['English Word']:12} | "
        f"Similarity: {item['Cosine Similarity']:.4f} | "
        f"Distance: {item['Cosine Distance']:.4f}"
    )

print("\nSummary")
print("--------------------------------")
print(f"Requested pairs: {len(word_pairs)}")
print(f"Successfully evaluated: {len(results)}")
print(f"Missing pairs: {len(word_pairs) - len(results)}")

print(f"\nResults saved to:\n{OUTPUT_FILE}")
