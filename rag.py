"""Chunk embeddings, retrieval, grounded prompt construction, and extractive answers."""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from dataclasses import dataclass

import numpy as np

from corpus import Chunk
from search import HNSWIndex, exact_search

STOPWORDS = set("""a an and are as at be by can do does for from has have how if in into is it its
of on or so than that the their then there these this to was what when where which who why will
with would you your not no only also each one two more most may must should could those
""".split())
INSUFFICIENT = "The course notes do not contain enough evidence to answer this question."


def tokenize(text: str) -> list[str]:
    words = [word for word in re.findall(r"[a-z0-9]+", text.lower())
             if word not in STOPWORDS and len(word) > 1]
    return words + [f"{a}_{b}" for a, b in zip(words, words[1:])]


def content_terms(text: str) -> list[str]:
    return [word for word in re.findall(r"[a-z0-9]+", text.lower())
            if word not in STOPWORDS and len(word) > 1]


class HashingEmbedder:
    """Deterministic hashed TF-IDF over words and word pairs."""

    def __init__(self, dim: int = 1024) -> None:
        self.dim = dim
        self.idf = np.ones(dim, dtype=np.float32)
        self.vocabulary: set[str] = set()

    def _slots(self, text: str) -> Counter:
        tokens = [token for token in tokenize(text) if token in self.vocabulary]
        return Counter(int.from_bytes(hashlib.blake2b(token.encode(), digest_size=4).digest(), "big")
                       % self.dim for token in tokens)

    def fit(self, texts: list[str]) -> "HashingEmbedder":
        self.vocabulary = {token for text in texts for token in tokenize(text)}
        document_frequency = np.zeros(self.dim)
        for text in texts:
            for slot in self._slots(text):
                document_frequency[slot] += 1
        self.idf = np.log((1 + len(texts)) / (1 + document_frequency)).astype(np.float32) + 1.0
        return self

    def embed(self, text: str) -> np.ndarray:
        vector = np.zeros(self.dim, dtype=np.float32)
        for slot, count in self._slots(text).items():
            vector[slot] += (1 + math.log(count)) * self.idf[slot]
        norm = np.linalg.norm(vector)
        return vector / norm if norm else vector

    def premise_supported(self, question: str) -> bool:
        """Evidence rule: every content term in the question must occur in the corpus."""
        terms = content_terms(question)
        return bool(terms) and all(term in self.vocabulary for term in terms)


@dataclass
class Answer:
    question: str
    text: str
    citations: list[str]
    used: list[Chunk]
    retrieved: list[tuple[Chunk, float]]
    grounded: bool


class RAG:
    def __init__(self, chunks: list[Chunk], *, method: str = "exact", dim: int = 1024,
                 min_score: float = 0.12, min_sentence_score: float = 0.04,
                 M: int = 16, seed: int = 0, ef: int = 50) -> None:
        if not chunks:
            raise ValueError("the corpus is empty")
        if method not in {"exact", "hnsw"}:
            raise ValueError("method must be 'exact' or 'hnsw'")
        self.chunks = chunks
        self.method = method
        self.min_score = min_score
        self.min_sentence_score = min_sentence_score
        self.ef = ef
        self.embedder = HashingEmbedder(dim).fit([chunk.heading + " " + chunk.text for chunk in chunks])
        self.vectors = np.stack([self.embedder.embed(chunk.heading + " " + chunk.text)
                                 for chunk in chunks])
        self.index = HNSWIndex(dim, M=M, seed=seed).build(self.vectors) if method == "hnsw" else None

    def retrieve(self, question: str, k: int = 5, method: str | None = None,
                 ef: int | None = None) -> list[tuple[Chunk, float]]:
        if not isinstance(k, int) or isinstance(k, bool) or k <= 0:
            raise ValueError("k must be a positive integer")
        query = self.embedder.embed(question)
        if not np.any(query):
            return []
        method = method or self.method
        if method == "exact":
            hits = exact_search(self.vectors, query, k)
        elif method == "hnsw":
            if self.index is None:
                raise ValueError("this RAG instance was built without HNSW")
            rows = self.index.search(query, k, ef or self.ef)
            hits = sorted(((row, float(self.vectors[row] @ query)) for row in rows),
                          key=lambda item: (-item[1], self.chunks[item[0]].id))
        else:
            raise ValueError("method must be 'exact' or 'hnsw'")
        return [(self.chunks[row], score) for row, score in hits]

    @staticmethod
    def build_prompt(question: str, retrieved: list[tuple[Chunk, float]]) -> str:
        context = "\n\n".join(
            f"[{i + 1}] {chunk.id} | {chunk.source} | {chunk.heading}\n{chunk.text}"
            for i, (chunk, _) in enumerate(retrieved))
        return (
            "You are a teaching assistant for CSAI 302. Answer using ONLY the numbered context\n"
            "passages. Cite passages like [1]. If the context does not contain the answer, say\n"
            "that the course notes do not contain enough evidence.\n\n"
            f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"
        )

    def _insufficient(self, question: str, retrieved: list[tuple[Chunk, float]]) -> Answer:
        return Answer(question, INSUFFICIENT, [], [], retrieved, False)

    def answer(self, question: str, k: int = 5, method: str | None = None,
               ef: int | None = None, sentences: int = 3) -> Answer:
        retrieved = self.retrieve(question, k, method, ef)
        premise_ok = self.embedder.premise_supported(question)
        if not retrieved or not premise_ok or retrieved[0][1] < self.min_score:
            return self._insufficient(question, retrieved)

        query = self.embedder.embed(question)
        candidates = []
        for rank, (chunk, _) in enumerate(retrieved):
            for sentence in re.split(r"(?<=[.!?])\s+", chunk.text):
                sentence = sentence.strip()
                if sentence.endswith("?") or len(sentence.split()) < 6:
                    continue
                score = float(self.embedder.embed(sentence) @ query) - 0.02 * rank
                if score >= self.min_sentence_score:
                    candidates.append((score, rank, sentence))
        if not candidates:
            return self._insufficient(question, retrieved)

        chosen = sorted(candidates, key=lambda item: (-item[0], item[1]))[:sentences]
        chosen.sort(key=lambda item: item[1])
        used_ranks = sorted({rank for _, rank, _ in chosen})
        used = [retrieved[rank][0] for rank in used_ranks]
        citations = [f"[{rank + 1}] {retrieved[rank][0].id} "
                     f"({retrieved[rank][0].source} / {retrieved[rank][0].heading})"
                     for rank in used_ranks]
        text = " ".join(f"{sentence} [{rank + 1}]" for _, rank, sentence in chosen)
        return Answer(question, text, citations, used, retrieved, True)

    def diagnose(self, question: str, k: int = 5, method: str | None = None,
                 ef: int | None = None) -> dict:
        method = method or self.method
        answer = self.answer(question, k, method, ef)
        return {
            "method": method,
            "k": k,
            "ef": ef or self.ef,
            "premise_supported": self.embedder.premise_supported(question),
            "evidence_rule": (f"all question terms in corpus; top score >= {self.min_score}; "
                              f"sentence score >= {self.min_sentence_score}"),
            "retrieved": answer.retrieved,
            "prompt": self.build_prompt(question, answer.retrieved),
            "answer": answer,
        }
