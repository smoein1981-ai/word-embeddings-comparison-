# Word Embeddings: Word2Vec, GloVe & FastText

### Training, Evaluation and Comparison of Word Embedding Models

## Project Overview

This project explores, trains, evaluates, and compares different word embedding approaches: Word2Vec, GloVe, and FastText.

The experiments use the Text8 Wikipedia corpus to investigate how embedding algorithms represent words in vector spaces and capture semantic and syntactic relationships.

In addition to model training and comparison, the project includes benchmark evaluation, hyperparameter experiments, polysemy analysis, and Persian-English word similarity comparison using aligned FastText vectors.

## Models

- **Word2Vec (CBOW):** Predicts a target word from its surrounding context.
- **Word2Vec (Skip-gram):** Predicts surrounding context words from a target word.
- **GloVe:** Learns word representations using global word co-occurrence statistics. This project includes an educational NumPy implementation.
- **FastText:** Extends Word2Vec by using character n-grams to represent words and generate vectors for out-of-vocabulary words.

A pretrained GloVe model is also used for the WordSim-353 evaluation.

## Datasets and Resources

- **Text8:** A Wikipedia-derived corpus used for preprocessing and model training.
- **WordSim-353:** A benchmark dataset containing 353 word pairs with human similarity ratings.
- **Aligned FastText vectors:** Pretrained Persian and English Wikipedia word vectors used for cross-lingual similarity experiments.

Large datasets and pretrained embedding files are not included in this repository because of their size.

## Project Workflow

1. Text8 dataset exploration
2. Text preprocessing and vocabulary construction
3. Word2Vec training (CBOW and Skip-gram)
4. Word2Vec evaluation
5. GloVe co-occurrence matrix construction
6. GloVe training and evaluation
7. FastText training and evaluation
8. Out-of-vocabulary (OOV) experiments
9. Model and nearest-neighbor comparisons
10. WordSim-353 evaluation
11. WordSim-353 error analysis
12. Hyperparameter experiments
13. Polysemy analysis
14. Persian-English word similarity comparison
15. Experimental result visualization

## Technologies

- Python
- Gensim
- NumPy
- SciPy
- Pandas
- Matplotlib
- Arabic Reshaper
- Python Bidi

## Installation Guide

### 1. Clone the Repository

```bash
git clone https://github.com/smoein1981-ai/word-embeddings-comparison-.git
cd word-embeddings-comparison-
```

### 2. Create a Virtual Environment

```bash
python -m venv .venv
```

### 3. Activate the Virtual Environment

**Windows (PowerShell):**

```powershell
.\.venv\Scripts\Activate.ps1
```

### 4. Install Dependencies

```bash
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 5. Dataset Setup

Download the Text8 corpus and place the extracted `text8` file in the `data/` directory.

Expected path:

```text
data/text8
```

The WordSim-353 dataset and pretrained embedding files must also be placed in the paths expected by the corresponding scripts.

Large datasets, pretrained vectors, and trained model files are excluded from this repository.

## How to Run

Run the Python scripts in the following order from the project root directory:

```bash
python 01_text8_exploration.py
python 02_text8_preprocessing.py
python 03_text8_vocabulary.py
python 04_word2vec_data.py
python 05_word2vec_training.py
python 06_word2vec_evaluation.py
python 07_glove_data.py
python 08_glove_training.py
python 09_glove_evaluation.py
python 10_fasttext_training.py
python 11_fasttext_evaluation.py
python 12_models_comparison.py
python 13_multiword_comparison.py
python 14_comparison_visualization.py
python 15_wordsim353_evaluation.py
python 16_wordsim353_error_analysis.py
python 17_hyperparameter_experiments.py
python 18_polysemy_analysis.py
python 19_persian_english_comparison.py
python 20_wordsim353_visualization.py
python 21_hyperparameter_visualization.py
python 22_persian_english_visualization.py
```

Some scripts require pretrained vectors or datasets that are not included in the repository. These resources must be downloaded and placed in their expected directories before running the corresponding experiments.

Generated results are saved in the `results/` directory, while trained models are saved in the `models/` directory.

## Project Structure

```text
WordEmbedding_Project/
│
├── data/                  # Datasets and pretrained vectors (not included)
├── docs/
│   └── images/            # Project visualization gallery
├── models/                # Trained models (not included)
├── results/               # Experimental results and charts
│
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
├── 15_wordsim353_evaluation.py
├── 16_wordsim353_error_analysis.py
├── 17_hyperparameter_experiments.py
├── 18_polysemy_analysis.py
├── 19_persian_english_comparison.py
├── 20_wordsim353_visualization.py
├── 21_hyperparameter_visualization.py
├── 22_persian_english_visualization.py
│
├── requirements.txt
├── .gitignore
└── README.md
```

## Results and Visualizations

### 1. Model Similarity Comparison

This chart compares the average cosine similarity of the top 10 nearest neighbors for selected words across the four embedding models.

![Model Similarity Comparison](docs/images/model_similarity_comparison.png)

### 2. WordSim-353 Evaluation

The following chart compares the Pearson and Spearman correlations between model similarity scores and human ratings in the WordSim-353 benchmark.

![WordSim-353 Correlation Comparison](docs/images/wordsim353_correlation_comparison.png)

### 3. Hyperparameter Experiments

This chart illustrates the effect of vector dimensionality and context window size on Skip-gram evaluation results.

![Hyperparameter Experiments](docs/images/hyperparameter_experiments_comparison.png)

### 4. Persian-English Word Similarity

This chart compares cosine similarity scores for 20 Persian-English word pairs using aligned FastText vectors.

![Persian-English Similarity Comparison](docs/images/persian_english_similarity_comparison.png)

## WordSim-353 Evaluation

Five embedding models were evaluated using the WordSim-353 benchmark.

| Model | Evaluated Pairs | Pearson | Spearman |
|---|---:|---:|---:|
| CBOW | 351 | 0.6145 | 0.6271 |
| Skip-gram | 351 | 0.6671 | 0.6821 |
| GloVe (Custom) | 34 | 0.6681 | 0.6888 |
| GloVe (Pretrained) | 353 | 0.5484 | 0.5327 |
| FastText | 353 | 0.6183 | 0.6223 |

Skip-gram achieved the highest correlation among the models evaluated on a broad set of word pairs. The custom GloVe implementation produced higher correlation values but covered only 34 pairs, so its results should be interpreted cautiously.

## Hyperparameter Experiments

The Skip-gram model was evaluated using different vector dimensions and context window sizes.

The experiments showed that the window size of 10 achieved the highest Pearson and Spearman correlations among the tested configurations. Increasing vector dimensionality did not consistently improve both evaluation metrics.

These findings apply to the tested configurations and the Text8 corpus; they should not be considered universal conclusions.

## Important Notes and Limitations

- The GloVe implementation is an educational NumPy-based implementation, not an optimized reference implementation.
- The custom GloVe model uses only the 1,000 most frequent words because of computational limitations.
- Word2Vec and FastText use a larger vocabulary.
- The average cosine similarity of nearest neighbors measures neighborhood cohesion, not overall model quality.
- Independently trained embedding spaces should not be compared directly using their raw cosine similarity values.
- The custom GloVe WordSim-353 evaluation covers only 34 word pairs, whereas the other models cover substantially more pairs.
- The Persian-English experiment uses aligned pretrained FastText vectors and evaluates 20 selected word pairs.
- The experiments are limited to the selected datasets, model configurations, and evaluation methods.

## Project Status

The main implementation and experiments have been completed.

The project includes:

- Text8 exploration and preprocessing
- Word2Vec training using CBOW and Skip-gram
- Educational NumPy-based GloVe implementation
- FastText training and OOV experiments
- Nearest-neighbor and multi-model comparisons
- WordSim-353 evaluation and error analysis
- Hyperparameter experiments
- Polysemy analysis
- Persian-English word similarity comparison
- Visualization of experimental results

## Author

Machine Learning and Artificial Intelligence Student Project