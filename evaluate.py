"""Small retrieval test: does the right source document appear in the top-3 chunks?
Compares dense-only, BM25-only and hybrid retrieval."""
from rag import Retriever

# (question, source file that contains the answer)
TESTS = [
    ("What does HNSW do?", "06_vector_databases.txt"),
    ("Explain inverse document frequency", "07_keyword_search_bm25.txt"),
    ("Which tool is used for experiment tracking?", "10_mlops.txt"),
    ("How do I stop a model from memorising the training data?", "09_overfitting_and_regularization.txt"),
    ("What is the harmonic mean of precision and recall?", "08_model_evaluation.txt"),
    ("Why do language models make things up?", "04_transformers_and_llms.txt"),
    ("Which algorithm groups points around K centres?", "02_unsupervised_learning.txt"),
    ("What does self-attention let each word do?", "04_transformers_and_llms.txt"),
    ("How does lasso differ from ridge?", "09_overfitting_and_regularization.txt"),
    ("How can a model use private documents without retraining?", "05_retrieval_augmented_generation.txt"),
]


def sources(items, r):
    return [r.chunks[i]["source"] for i, _ in items]


if __name__ == "__main__":
    r = Retriever()
    hits = {"dense": 0, "bm25": 0, "hybrid": 0}
    print(f"{'question':62} dense bm25 hybrid")
    for q, want in TESTS:
        d = want in sources(r.dense(q, 3), r)
        b = want in sources(r.sparse(q, 3), r)
        h = want in [x["source"] for x in r.hybrid(q, 3)]
        hits["dense"] += d; hits["bm25"] += b; hits["hybrid"] += h
        print(f"{q[:60]:62} {'yes' if d else 'NO':5} {'yes' if b else 'NO':4} {'yes' if h else 'NO'}")
    n = len(TESTS)
    print(f"\nHit rate @3  dense={hits['dense']}/{n}  bm25={hits['bm25']}/{n}  hybrid={hits['hybrid']}/{n}")
