"""
Approach 2: Hybrid RAG  =  BM25 keyword search + dense vector search, merged with
Reciprocal Rank Fusion (RRF).

Pipeline:  load -> chunk -> (BM25 index) + (embedding index)          (ingest)
           query -> BM25 top-N + vector top-N -> RRF merge -> top-k
                 -> prompt -> LLM answer                              (ask)

Usage:
    python rag.py ingest
    python rag.py ask "What does HNSW do?"
    python rag.py chat
    python evaluate.py          # compares dense-only vs BM25-only vs hybrid
"""
import argparse, glob, json, os, re, sys
import numpy as np
from fastembed import TextEmbedding
from rank_bm25 import BM25Okapi

DATA_DIR = "data"
INDEX_DIR = "index"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
CHUNK_SIZE = 500
CHUNK_OVERLAP = 100
TOP_K = 3          # chunks sent to the LLM
CANDIDATES = 10    # candidates taken from each retriever before fusion
RRF_K = 60         # standard RRF constant


# ---------- 1. load + chunk ----------
def load_documents(folder=DATA_DIR):
    docs = []
    for path in sorted(glob.glob(os.path.join(folder, "*.txt"))):
        with open(path, encoding="utf-8") as f:
            docs.append({"source": os.path.basename(path), "text": f.read().strip()})
    return docs


def chunk_text(text, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    chunks, start = [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            cut = text.rfind(". ", start, end)
            if cut > start + size // 2:
                end = cut + 1
        chunks.append(text[start:end].strip())
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
    return [c for c in chunks if c]


def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


# ---------- 2. indexes ----------
_embedder = None
def embed(texts):
    global _embedder
    if _embedder is None:
        _embedder = TextEmbedding(model_name=EMBED_MODEL)
    v = np.array(list(_embedder.embed(texts)), dtype="float32")
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def ingest():
    chunks = []
    for doc in load_documents():
        for i, c in enumerate(chunk_text(doc["text"])):
            chunks.append({"source": doc["source"], "chunk_id": i, "text": c})
    print(f"Loaded documents -> {len(chunks)} chunks")
    vecs = embed([c["text"] for c in chunks])
    os.makedirs(INDEX_DIR, exist_ok=True)
    np.save(os.path.join(INDEX_DIR, "vectors.npy"), vecs)
    with open(os.path.join(INDEX_DIR, "chunks.json"), "w", encoding="utf-8") as f:
        json.dump(chunks, f, indent=2)
    print(f"Saved {len(chunks)} embeddings. BM25 index is rebuilt in memory at query time.")


class Retriever:
    def __init__(self):
        with open(os.path.join(INDEX_DIR, "chunks.json"), encoding="utf-8") as f:
            self.chunks = json.load(f)
        self.vecs = np.load(os.path.join(INDEX_DIR, "vectors.npy"))
        self.bm25 = BM25Okapi([tokenize(c["text"]) for c in self.chunks])

    def dense(self, query, n=CANDIDATES):
        scores = self.vecs @ embed([query])[0]
        order = np.argsort(-scores)[:n]
        return [(int(i), float(scores[i])) for i in order]

    def sparse(self, query, n=CANDIDATES):
        scores = self.bm25.get_scores(tokenize(query))
        order = np.argsort(-scores)[:n]
        return [(int(i), float(scores[i])) for i in order if scores[i] > 0]

    def hybrid(self, query, k=TOP_K):
        dense, sparse = self.dense(query), self.sparse(query)
        fused = {}
        for ranking in (dense, sparse):
            for rank, (i, _) in enumerate(ranking, 1):
                fused[i] = fused.get(i, 0.0) + 1.0 / (RRF_K + rank)
        d_rank = {i: r for r, (i, _) in enumerate(dense, 1)}
        s_rank = {i: r for r, (i, _) in enumerate(sparse, 1)}
        top = sorted(fused, key=fused.get, reverse=True)[:k]
        return [{**self.chunks[i], "rrf": fused[i],
                 "dense_rank": d_rank.get(i), "bm25_rank": s_rank.get(i)} for i in top]


# ---------- 3. generate ----------
def build_prompt(query, hits):
    context = "\n\n".join(f"[{n}] (source: {h['source']})\n{h['text']}" for n, h in enumerate(hits, 1))
    return ("Answer the question using ONLY the context below. "
            "If the context does not contain the answer, say you don't know. "
            "Cite the passages you used like [1], [2].\n\n"
            f"Context:\n{context}\n\nQuestion: {query}\nAnswer:")


def generate(prompt, hits):
    if os.environ.get("ANTHROPIC_API_KEY"):
        import anthropic
        msg = anthropic.Anthropic().messages.create(
            model=os.environ.get("LLM_MODEL", "claude-haiku-5-5"), max_tokens=500,
            messages=[{"role": "user", "content": prompt}])
        return msg.content[0].text
    return ("(No ANTHROPIC_API_KEY set, so no LLM was called. Best retrieved passage shown instead.)\n"
            + hits[0]["text"])


def ask(query, retriever=None):
    retriever = retriever or Retriever()
    hits = retriever.hybrid(query)
    print("\n--- Retrieved chunks (hybrid) ---")
    for n, h in enumerate(hits, 1):
        print(f"[{n}] rrf={h['rrf']:.4f}  dense_rank={h['dense_rank']}  bm25_rank={h['bm25_rank']}  "
              f"{h['source']} (chunk {h['chunk_id']})")
        print("    " + h["text"][:160].replace("\n", " ") + "...")
    print("\n--- Answer ---")
    print(generate(build_prompt(query, hits), hits))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Hybrid RAG (BM25 + vectors + RRF)")
    p.add_argument("command", choices=["ingest", "ask", "chat"])
    p.add_argument("question", nargs="?")
    a = p.parse_args()
    if a.command == "ingest":
        ingest()
    elif a.command == "ask":
        if not a.question:
            sys.exit('Give a question: python rag.py ask "your question"')
        ask(a.question)
    else:
        r = Retriever()
        print("Type a question (empty line to quit).")
        while True:
            q = input("\n> ").strip()
            if not q:
                break
            ask(q, r)
