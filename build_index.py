import json
from pathlib import Path

import numpy as np

from src.ingest import load_documents
from src.chunker import chunk_text
from src.embedder import Embedder


def main():
    docs = load_documents("data")
    if not docs:
        raise SystemExit("No documents found in data/")

    chunks = []
    for doc in docs:
        for i, piece in enumerate(chunk_text(doc["text"])):
            chunks.append({
                "id": len(chunks),
                "source": doc["source"],
                "chunk_index": i,
                "text": piece,
            })
    print(f"{len(docs)} documents -> {len(chunks)} chunks")

    vectors = Embedder().embed([c["text"] for c in chunks])

    Path("index").mkdir(exist_ok=True)
    np.save("index/vectors.npy", vectors)
    with open("index/chunks.json", "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)
    print("vectors shape:", vectors.shape)


if __name__ == "__main__":
    main()