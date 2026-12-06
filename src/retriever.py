import json
import numpy as np
from src.embedder import Embedder


class Retriever:
    def __init__(self, index_dir="index"):
        self.vectors = np.load(f"{index_dir}/vectors.npy")
        with open(f"{index_dir}/chunks.json", encoding="utf-8") as f:
            self.chunks = json.load(f)
        self.embedder = Embedder()

    def search(self, query, k=5):
        q = self.embedder.embed([query])[0]
        scores = self.vectors @ q
        k = min(k, len(scores))
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        return [{"score": float(scores[i]), **self.chunks[i]} for i in top]