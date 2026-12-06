from pathlib import Path
from pypdf import PdfReader


def load_pdf(path):
    reader = PdfReader(str(path))
    pages = [page.extract_text() or "" for page in reader.pages]
    return "\n".join(pages)


def load_txt(path):
    return path.read_text(encoding="utf-8", errors="ignore")


def load_documents(data_dir="data"):
    docs = []
    for path in sorted(Path(data_dir).iterdir()):
        suffix = path.suffix.lower()
        if suffix == ".pdf":
            text = load_pdf(path)
        elif suffix in (".txt", ".md"):
            text = load_txt(path)
        else:
            continue
        text = " ".join(text.split())
        if text:
            docs.append({"source": path.name, "text": text})
    return docs