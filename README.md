# DemenTech Enterprise Search Engine & Word Vectors

A small semantic search project built for **DemenTech Enterprise** (Ajah, Lagos) using `gensim` Word2Vec and a cosine-distance `chromadb` collection, plus a standalone script for training and inspecting word vectors.

## Repository Structure

```text
core-gen-ai-task/
├── README.md
├── notebook.ipynb
├── search-engine/
│   ├── search_engine.py
│   └── tasks (1).md
└── wordvector/
    └── wordvector.py
```

## Setup

Install the required Python packages:

```bash
pip install gensim chromadb numpy
```

## How to Run

### 1. Semantic vs. Keyword Search (`search-engine/search_engine.py`)

Trains a 12-dimensional skip-gram Word2Vec model on 10 lowercase FAQs and 8 everyday background sentences, averages word vectors into sentence vectors, stores only the FAQs in ChromaDB using cosine distance, and compares semantic search against keyword overlap.

```bash
python search-engine/search_engine.py
```

Queries whose cosine distance exceeds `MAX_DISTANCE = 0.60` (or that contain no known words) return:

```text
I'm not sure, please contact support
```

### 2. Standalone Word Vectors (`wordvector/wordvector.py`)

Trains a 5-dimensional Word2Vec model on 6 short sentences and prints the vector for `web`, its top 3 nearest words, and the cosine similarity between `software` and `apps`.

```bash
python wordvector/wordvector.py
```

## Summary of Search Results

| Question | Expected FAQ | Semantic top result | Keyword top result | Which did better? |
| --- | --- | --- | --- | --- |
| `smart virtual agents automate replies` | `faq3` | `faq3` (distance `0.051`) | `none` (`0` hits) | Semantic search |
| `unified inbox browser messages` | `faq4` | `faq9` (distance `0.012`) | `none` (`0` hits) | Neither (semantic returned wrong FAQ) |
| `ajah lagos nigeria office` | `faq5` | `faq5` (distance `0.002`) | `faq5` (`4` hits) | Tie (both matched) |
| `ceo demen discovery sprint` | `faq7` | `faq9` (distance `0.004`) | `faq9` (`2` hits) | Tie (both missed) |

Full written reflections and the distance-cutoff explanation are in `search-engine/tasks (1).md`.
