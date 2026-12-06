import csv
import json
from pathlib import Path

from src.retriever import Retriever

KS = (1, 3, 5, 10)


def norm(s):
    return " ".join(s.lower().split())


def first_hit_rank(results, source, evidence):
    for rank, r in enumerate(results, start=1):
        if r["source"] == source and evidence in norm(r["text"]):
            return rank
    return None


def main():
    with open("eval/questions.json", encoding="utf-8") as f:
        questions = json.load(f)

    retriever = Retriever()
    max_k = max(KS)
    ranks = []
    misses = []

    for q in questions:
        results = retriever.search(q["question"], k=max_k)
        rank = first_hit_rank(results, q["source"], norm(q["evidence"]))
        ranks.append(rank)
        if rank is None:
            misses.append((q, results[0]))

    n = len(ranks)
    recall = {k: sum(1 for r in ranks if r is not None and r <= k) / n for k in KS}
    mrr = sum(1 / r for r in ranks if r is not None) / n

    print(f"Questions: {n}   Chunks in index: {len(retriever.chunks)}\n")
    for k in KS:
        print(f"Recall@{k:<2}: {recall[k]:.3f}")
    print(f"MRR      : {mrr:.3f}")

    if misses:
        print(f"\nMissed ({len(misses)}) - correct chunk not in top {max_k}:")
        for q, top in misses:
            print(f"\n  Q: {q['question']}")
            print(f"  Expected: '{q['evidence']}' in {q['source']}")
            print(f"  Top result [{top['score']:.3f}]: {top['text'][:150]}...")

    log = Path("eval/results.csv")
    new_file = not log.exists()
    with open(log, "a", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        if new_file:
            w.writerow(["chunks", "recall@1", "recall@3", "recall@5", "recall@10", "mrr"])
        w.writerow([len(retriever.chunks)] + [f"{recall[k]:.3f}" for k in KS] + [f"{mrr:.3f}"])


if __name__ == "__main__":
    main()