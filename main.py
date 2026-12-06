from src.retriever import Retriever
from src.generator import Generator

TOP_K = 5


def main():
    retriever = Retriever()
    generator = Generator()
    print("RAG ready. Ask a question (empty line to quit).")

    while True:
        question = input("\nQuestion: ").strip()
        if not question:
            break

        chunks = retriever.search(question, k=TOP_K)

        try:
            answer = generator.answer(question, chunks)
        except Exception as e:
            print(f"\nLLM call failed: {e}")
            continue

        print(f"\nAnswer:\n{answer}")
        print("\nSources:")
        for i, c in enumerate(chunks, start=1):
            print(f"  [{i}] {c['source']} (chunk {c['chunk_index']}, score {c['score']:.3f})")


if __name__ == "__main__":
    main()