# rag-from-scratch

A Retrieval-Augmented Generation (RAG) pipeline built from scratch in Python. The core components (chunker, similarity search, evaluation metrics) are written by hand; libraries are used only for PDF parsing, the embedding model, and the LLM API.

The project includes a measured evaluation harness (Recall@k and MRR) so that every change to the pipeline can be compared against a baseline.

## How it works

1. **Ingest:** load `.pdf`, `.txt`, `.md` files from `data/`
2. **Chunk:** split text into overlapping word windows (`src/chunker.py`)
3. **Embed:** encode chunks with `all-MiniLM-L6-v2` (normalized 384-d vectors)
4. **Retrieve:** brute-force cosine similarity with top-k selection (`src/retriever.py`)
5. **Generate:** send the top-k chunks and the question to Gemini with a strict "answer only from context, cite sources" prompt (`src/generator.py`)

Because the vectors are normalized, cosine similarity reduces to a dot product, so scoring all chunks is one matrix-vector product:

$$\mathbf{s} = V\mathbf{q}, \qquad s_i = \frac{\mathbf{v}_i \cdot \mathbf{q}}{\lVert \mathbf{v}_i \rVert \, \lVert \mathbf{q} \rVert} = \mathbf{v}_i \cdot \mathbf{q}$$

Where:
- $V$ is the matrix of normalized document embedding vectors (one row per chunk).
- $\mathbf{q}$ is the normalized embedding vector of the user's query.
- $\mathbf{s}$ is the vector of similarity scores; $s_i$ is the cosine similarity between the query and the $i$-th chunk.
- $\mathbf{v}_i$ is the embedding vector of the $i$-th chunk (the $i$-th row of $V$).

Since all vectors are normalized to unit length, cosine similarity reduces to the dot product.

## Project structure

```
data/                 source documents (sample: fictional Northstar University policies)
src/
  ingest.py           document loading
  chunker.py          overlapping word-window chunking
  embedder.py         sentence-transformers wrapper
  retriever.py        brute-force cosine search (top-k via argpartition)
  generator.py        prompt builder + Gemini call
eval/
  questions.json      labelled questions (source file + evidence phrase)
  check_questions.py  validates that every evidence phrase exists in the data
  run_eval.py         computes Recall@k and MRR, logs to results.csv
build_index.py        builds index/vectors.npy and index/chunks.json
search.py             interactive retrieval-only test
main.py               end-to-end question answering CLI
```

## Setup

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Create a `.env` file (see `.env.example`) with a free Gemini API key from [Google AI Studio](https://aistudio.google.com):

```
GEMINI_API_KEY=your_key_here
```

## Usage

```powershell
python build_index.py        # ingest, chunk, embed, save index
python search.py             # retrieval only
python main.py               # full RAG question answering
python -m eval.check_questions
python -m eval.run_eval      # Recall@k and MRR
```

## Evaluation

Each question in `eval/questions.json` has a source file and a short evidence phrase. A retrieved chunk counts as correct if it comes from that file and contains the phrase, so labels stay valid when chunk size changes.

For $N$ questions, where $\text{rank}_i$ is the position of the first correct chunk:

$$\text{Recall@}k = \frac{1}{N} \sum_{i=1}^{N} \mathbb{1}\left[\text{rank}_i \le k\right] \qquad \text{MRR} = \frac{1}{N} \sum_{i=1}^{N} \frac{1}{\text{rank}_i}$$

Unanswerable questions (information not in the documents) are tested manually: the system must reply that it could not find the answer rather than invent one.

## Baseline results

Chunk size: 150 words, overlap: 30 words, top-k retrieval.

Questions evaluated: 48

Chunks in index: 20

| Metric | Score |
|--------|-------|
| Recall@1 | 0.958 |
| Recall@3 | 1.000 |
| Recall@5 | 1.000 |
| Recall@10 | 1.000 |
| MRR | 0.976 |

