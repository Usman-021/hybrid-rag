# Hybrid RAG (BM25 + Vector Search + Reciprocal Rank Fusion)

A Retrieval-Augmented Generation system that answers questions from a folder of text documents.
This is **Approach 2: hybrid retrieval**. It runs two different searches and merges them.

- **Dense search** (embeddings) finds chunks with similar *meaning*.
- **Sparse search** (BM25) finds chunks that contain the exact *words*.
- **Reciprocal Rank Fusion (RRF)** merges the two ranked lists: each chunk scores `1 / (60 + rank)` in each list, and the scores are added.

```
data/*.txt -> chunk -> embeddings + BM25 index                      (python rag.py ingest)
question -> dense top-10 + BM25 top-10 -> RRF merge -> top-3 -> prompt -> LLM -> answer   (python rag.py ask "...")
```

For every retrieved chunk the program prints its rank in each retriever, so you can see which search found it.

## Why hybrid?

Embeddings understand synonyms but can miss rare technical terms. BM25 matches exact terms but cannot match different words with the same meaning. Together they are more reliable. In the included test (`evaluate.py`, 10 questions) the query "What does HNSW do?" is missed by dense search but found by BM25 and by the hybrid search.

## Document collection

`data/` contains 10 short notes on machine learning topics. Put your own `.txt` files there to use another collection.

## Get the code

```bash
git clone https://github.com/Usman-021/hybrid-rag.git
cd hybrid-rag
```

## Setup

Requires Python 3.9+.

```bash
python -m venv .venv
# Windows:  .venv\Scripts\activate        Mac/Linux:  source .venv/bin/activate
pip install -r requirements.txt
```

Optional, for real LLM answers:

```bash
# Windows PowerShell
$env:ANTHROPIC_API_KEY = "your-key"
# Mac/Linux
export ANTHROPIC_API_KEY="your-key"
```

Without a key the program still runs and prints the retrieved chunks. `LLM_MODEL` can change the model (default `claude-haiku-5-5`).

## Run

```bash
python rag.py ingest                       # chunk + embed (first run downloads the embedding model)
python rag.py ask "What does HNSW do?"
python rag.py chat                         # interactive mode
python evaluate.py                         # compare dense-only vs BM25-only vs hybrid
```

### Example evaluation output

```
Hit rate @3  dense=9/10  bm25=10/10  hybrid=10/10
```

This is a small, simple test on a small collection, so it shows the idea but does not prove one method is always better.

## Files

| File | Purpose |
|---|---|
| `rag.py` | ingestion, the `Retriever` (dense, sparse, hybrid), prompt building, generation |
| `evaluate.py` | 10-question retrieval test |
| `data/` | the document collection |
| `index/` | created by `ingest` (embeddings and chunks) |

## Dependencies

`fastembed`, `rank-bm25`, `numpy`, `anthropic` (optional, for generation).

