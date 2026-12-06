import os

from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()

MODEL = "gemini-3.5-flash-lite"

SYSTEM_PROMPT = (
    "You answer questions using ONLY the numbered context passages provided. "
    "If the passages do not contain the answer, reply exactly: "
    "\"I couldn't find that in the documents.\" "
    "Cite the passages you used with their numbers in square brackets, like [1] or [2][3]. "
    "Be concise and do not use outside knowledge."
)


def build_prompt(question, chunks):
    context = "\n\n".join(
        f"[{i}] (source: {c['source']})\n{c['text']}"
        for i, c in enumerate(chunks, start=1)
    )
    return f"Context:\n{context}\n\nQuestion: {question}"


class Generator:
    def __init__(self, model=MODEL):
        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise RuntimeError("GEMINI_API_KEY not found. Check your .env file.")
        self.client = genai.Client(api_key=api_key)
        self.model = model

    def answer(self, question, chunks):
        response = self.client.models.generate_content(
            model=self.model,
            contents=build_prompt(question, chunks),
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_PROMPT,
                temperature=0.2,
            ),
        )
        return response.text or "(The model returned an empty response.)"