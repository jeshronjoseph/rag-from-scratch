from sentence_transformers import SentenceTransformer
import numpy as np

model = SentenceTransformer("all-MiniLM-L6-v2")

sentences = [
    "A cat sits on the mat.",
    "A kitten is resting on a rug.",
    "The stock market crashed today.",
]
vecs = model.encode(sentences, normalize_embeddings=True)
print("shape:", vecs.shape)

print("cat vs kitten:", float(vecs[0] @ vecs[1]))
print("cat vs stocks:", float(vecs[0] @ vecs[2]))