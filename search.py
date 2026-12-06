from src.retriever import Retriever


def main():
    retriever = Retriever()
    while True:
        query = input("\nQuestion (empty to quit): ").strip()
        if not query:
            break
        for r in retriever.search(query, k=5):
            print(f"\n[{r['score']:.3f}] {r['source']} (chunk {r['chunk_index']})")
            print(r["text"][:300] + "...")


if __name__ == "__main__":
    main()