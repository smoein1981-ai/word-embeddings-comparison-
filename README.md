# Word Embeddings: Word2Vec, GloVe & FastText

### Training, Evaluation and Comparison of Word Embedding Models

## Project Overview

This project focuses on exploring, training, evaluating, and comparing three popular word embedding approaches: Word2Vec, GloVe, and FastText.

The project uses the Text8 Wikipedia corpus to investigate how different embedding algorithms represent words in a vector space and capture semantic and syntactic relationships.

## Models

- **Word2Vec (CBOW):** Predicts a target word from its surrounding context.
- **Word2Vec (Skip-gram):** Predicts surrounding context words from a target word.
- **GloVe:** Learns word representations using global word co-occurrence statistics. This project includes an educational NumPy implementation.
- **FastText:** Extends Word2Vec by using character n-grams to represent words and generate vectors for out-of-vocabulary words.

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

Download the Text8 dataset and place the extracted `text8` file in the `data/` directory.

Expected path:

```text
data/text8
```

The dataset and trained model files are excluded from this repository because of their size.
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
```

The generated results are saved in the `results/` directory, while trained models are saved in the `models/` directory.
## Project Structure

```text
WordEmbedding_Project/
│
├── results/
│   ├── glove_cooccurrence_matrix.npy
│   ├── glove_vocabulary.txt
│   ├── model_similarity_comparison.png
│   ├── models_comparison.txt
│   ├── multiword_comparison.txt
│   ├── text8_exploration.txt
│   ├── vocabulary.txt
│   ├── word2vec_evaluation.txt
│   └── word2vec_training_pairs.txt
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
├── requirements.txt
├── .gitignore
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

## Model Comparison Visualization

The following chart compares the average cosine similarity of the top 10 nearest neighbors for each model.

![Model Similarity Comparison](results/model_similarity_comparison.png)
## Experimental Results

The three embedding approaches were trained and evaluated using the Text8 dataset. The experiments helped us compare how each model represents words and captures relationships between them.

The results showed some interesting differences:

- **Word2Vec (CBOW):** Produced meaningful word relationships and performed well in finding words related to the query.
- **Word2Vec (Skip-gram):** Captured useful semantic relationships and showed strong results in several similarity experiments.
- **GloVe:** Learned word representations from global co-occurrence statistics. Its results were useful, although the implementation was limited to the 1,000 most frequent words.
- **FastText:** Used character-level information, which allowed it to generate vectors for some words that were not included in its vocabulary.

Overall, no single model was best in every experiment. The results depended on the input word and the type of relationship being examined.
### Similarity Results

The following table shows the average cosine similarity of the 10 nearest neighbors for three selected words. These values were obtained from the model comparison experiment.

| Model | King | Computer | Science |
|---|---:|---:|---:|
| Word2Vec CBOW | 0.5707 | 0.5603 | 0.5003 |
| Word2Vec Skip-gram | 0.5872 | 0.6377 | 0.6395 |
| GloVe | 0.6392 | 0.6012 | 0.5300 |
| FastText | 0.5661 | 0.6431 | 0.6583 |

These results describe the similarity of each word to its nearest neighbors within the corresponding model. A higher value does not necessarily mean that a model is better. The scores should be interpreted alongside other evaluation results.
## Important Notes

- The GloVe implementation is an educational NumPy-based implementation, not an optimized reference implementation.
- GloVe uses a vocabulary of the 1,000 most frequent words, while Word2Vec and FastText use a larger vocabulary.
- Similarity scores from independently trained embedding spaces should not be interpreted as a direct ranking of model quality.
- The average cosine similarity of nearest neighbors measures neighborhood cohesion, not overall model quality.
- Text8 and trained model files are excluded from the Git repository because of their size.
- The GloVe model in this project is a simplified educational implementation developed with NumPy. It is intended to demonstrate the main idea behind GloVe rather than reproduce the full optimized implementation.
## Limitations and Possible Improvements

There are a few limitations in the current experiments that should be considered when interpreting the results.

- The experiments were conducted using the Text8 dataset only. Testing the models on other text datasets could provide a broader comparison.
- The GloVe implementation uses only the 1,000 most frequent words because of the computational cost of building and training the co-occurrence matrix.
- The GloVe model is a simplified implementation, so its results should not be treated as directly equivalent to those of a fully optimized GloVe implementation.
- The experiments use a limited set of training parameters. Testing different vector sizes, window sizes, and training epochs could provide additional insights.
- Standard evaluation benchmarks, such as WordSim-353, have not yet been included.

These improvements could make the comparison more comprehensive and help us better understand the strengths and weaknesses of each embedding method.

## Project Status

The main implementation and comparison experiments have been completed.

The project currently includes:
- Text8 dataset exploration and preprocessing
- Word2Vec training with CBOW and Skip-gram
- A simplified NumPy-based GloVe implementation
- FastText training and out-of-vocabulary experiments
- Word similarity and analogy evaluations
- Comparisons across all four models
- Visualization of experimental results

Further improvements could include testing the models on standard evaluation benchmarks such as WordSim-353 and exploring different training parameters.
## Author

Machine Learning and Artificial Intelligence Student Project
