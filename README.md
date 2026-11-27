# Word Embeddings: Word2Vec, GloVe & FastText

### Training, Evaluation and Comparison of Word Embedding Models

## Project Overview

This project focuses on exploring, training, evaluating, and comparing three popular word embedding approaches: Word2Vec, GloVe, and FastText.

The project uses the Text8 Wikipedia corpus to investigate how different embedding algorithms represent words in a vector space and capture semantic and syntactic relationships.

## Models

- **Word2Vec (CBOW):** Predicts a target word from its surrounding context.
- **Word2Vec (Skip-gram):** Predicts surrounding context words from a target word.
- **GloVe:** Learns word representations using global word co-occurrence statistics. This project includes an educational NumPy implementation.
- **FastText:** Extends Word2Vec by using character n-grams to represent words and handle out-of-vocabulary words.

## Dataset

- **Text8:** A Wikipedia-derived text corpus used for preprocessing and model training.

## Project Workflow

1. Text8 dataset exploration
2. Text preprocessing and vocabulary construction
3. Word2Vec training (CBOW and Skip-gram)
4. Word2Vec evaluation
5. GloVe co-occurrence matrix construction
6. GloVe training and evaluation
7. FastText training and evaluation
8. Out-of-vocabulary (OOV) experiments
9. Model comparison
10. Similarity visualization

## Technologies

- Python
- Gensim
- NumPy
- Pandas
- Scikit-learn
- Matplotlib

## Project Structure

```text
WordEmbedding_Project/
│
├── data/
├── models/
├── results/
├── 01_text8_exploration.py
├── 02_text8_preprocessing.py
├── 03_text8_vocabulary.py
├── 04_word2vec_data.py
├── 05_word2vec_training.py
├── 06_word2vec_evaluation.py
├── 07_glove_data.py
├── 08_glove_training.py
├── 09_glove_evaluation.py
├── 10_fasttext_training.py
├── 11_fasttext_evaluation.py
├── 12_models_comparison.py
├── 13_multiword_comparison.py
├── 14_comparison_visualization.py
├── requirements.txt
└── README.md
```

## Results

The project includes:

- Word similarity experiments
- Word analogy experiments
- Nearest-neighbor comparisons
- FastText OOV word vector generation
- Multi-model comparisons
- Similarity visualization

Generated results and visualizations are available in the `results/` directory.

## Important Notes

- The GloVe implementation is
- S D:\WordEmbedding_Project> Get-Content README.md -TotalCount 30
# Word Embeddings: Word2Vec, GloVe & FastText

### Training, Evaluation and Comparison of Word Embedding Models

## Project Overview

This project focuses on exploring, training, evaluating, and comparing three popular word embedding approaches: Word2Vec, GloVe, and FastText.

The project uses the Text8 Wikipedia corpus to investigate how different embedding algorithms represent words in a vector space and capture semantic and syntactic relationships.

## Models

- **Word2Vec (CBOW):** Predicts a target word from its surrounding context.
- **Word2Vec (Skip-gram):** Predicts surrounding context words from a target word.
- **GloVe:** Learns word representations using global word co-occurrence statistics. This project includes an educational NumPy implementation.
- **FastText:** Extends Word2Vec by using character n-grams to represent words and handle out-of-vocabulary words.

## Dataset

- **Text8:** A Wikipedia-derived text corpus used for preprocessing and model training.

## Project Workflow

1. Text8 dataset exploration
2. Text preprocessing and vocabulary construction
3. Word2Vec training (CBOW and Skip-gram)
4. Word2Vec evaluation
5. GloVe co-occurrence matrix construction
6. GloVe training and evaluation
7. FastText training and evaluation
PS D:\WordEmbedding_Project>