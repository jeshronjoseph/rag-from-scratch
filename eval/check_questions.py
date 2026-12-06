import json

from src.ingest import load_documents


def norm(s):
    return " ".join(s.lower().split())


def main():
    with open("eval/questions.json", encoding="utf-8") as f:
        questions = json.load(f)

    docs = {d["source"]: norm(d["text"]) for d in load_documents("data")}
    bad = 0

    for i, q in enumerate(questions, start=1):
        src = q["source"]
        evidence = norm(q["evidence"])
        if src not in docs:
            print(f"Q{i}: source '{src}' not found in data/")
            bad += 1
        elif evidence not in docs[src]:
            print(f"Q{i}: evidence not found in {src}: '{q['evidence']}'")
            bad += 1
        elif len(evidence.split()) > 12:
            print(f"Q{i}: evidence too long ({len(evidence.split())} words), shorten it")
            bad += 1

    print(f"\n{len(questions)} questions checked, {bad} problems")


if __name__ == "__main__":
    main()