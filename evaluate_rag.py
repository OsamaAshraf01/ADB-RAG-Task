"""Run the five-question RAG evaluation plus k and chunking comparisons."""

from __future__ import annotations

import json
from pathlib import Path

from corpus import load_corpus
from rag import RAG

HERE = Path(__file__).resolve().parent
QUESTIONS = HERE / "rag_questions.json"


def support_status(answer, expected: list[str], answerable: bool) -> str:
    cited = {chunk.source for chunk in answer.used}
    if answer.grounded:
        return "yes" if set(expected) <= cited else "no"
    return "correct abstention" if not answerable else "no (abstained)"


def show(label: str, answer) -> None:
    print(f"  {label}:")
    print(f"    retrieved: {[(chunk.source, round(score, 3)) for chunk, score in answer.retrieved[:5]]}")
    print(f"    answer: {answer.text}")
    print(f"    citations: {answer.citations}")


def main() -> None:
    questions = json.loads(QUESTIONS.read_text(encoding="utf-8"))
    chunks = load_corpus(chunk_size=120, overlap=30)
    rag = RAG(chunks, method="exact", min_score=0.12, min_sentence_score=0.04)

    print(f"Corpus: {len(chunks)} chunks from {len({c.source for c in chunks})} guides")
    print(f"Search: exact; chunk_size=120, overlap=30\n")
    for item in questions:
        answer = rag.answer(item["question"], k=5)
        status = support_status(answer, item["expected_sources"], item["answerable"])
        print(f"[{item['id']}] {item['category']}")
        print(f"  question: {item['question']}")
        print(f"  expected: {item['expected_sources'] or 'unsupported'}")
        show("result", answer)
        print(f"  supported: {status}\n")

    compare = next(item for item in questions if item["id"] == "q3")
    print("k comparison for q3 (same exact search and 120/30 chunking)")
    for k in (2, 5):
        answer = rag.answer(compare["question"], k=k)
        print(f"  k={k}:")
        show("result", answer)
        print(f"    supported: {support_status(answer, compare['expected_sources'], True)}\n")

    print("Chunking comparison for q1 (same exact search and k=5)")
    direct = next(item for item in questions if item["id"] == "q1")
    for chunk_size, overlap in ((100, 20), (200, 40)):
        config_chunks = load_corpus(chunk_size=chunk_size, overlap=overlap)
        config_rag = RAG(config_chunks, method="exact", min_score=0.12,
                         min_sentence_score=0.04)
        answer = config_rag.answer(direct["question"], k=5)
        print(f"  chunk_size={chunk_size}, overlap={overlap}, chunks={len(config_chunks)}:")
        show("result", answer)
        print(f"    supported: {support_status(answer, direct['expected_sources'], True)}\n")


if __name__ == "__main__":
    main()
