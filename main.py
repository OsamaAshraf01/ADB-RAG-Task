"""Command-line interface for the KnowledgeLens RAG pipeline."""

from __future__ import annotations

import argparse

from corpus import load_corpus
from rag import RAG


def main() -> None:
    parser = argparse.ArgumentParser(description="KnowledgeLens semantic document search")
    parser.add_argument("question", nargs="?", default="Why must the log be flushed before a dirty page is written?")
    parser.add_argument("--method", choices=["exact", "hnsw"], default="hnsw")
    parser.add_argument("-k", "--k", type=int, default=5)
    parser.add_argument("--chunk-size", type=int, default=120)
    parser.add_argument("--overlap", type=int, default=30)
    parser.add_argument("--min-score", type=float, default=0.12)
    parser.add_argument("--min-sentence-score", type=float, default=0.04)
    parser.add_argument("--sentences", type=int, default=3)
    parser.add_argument("--M", type=int, default=16)
    parser.add_argument("--ef", type=int, default=50)
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--debug", action="store_true", help="show prompt, scores, and diagnostics")
    args = parser.parse_args()

    chunks = load_corpus(args.data_dir, args.chunk_size, args.overlap)
    rag = RAG(chunks, method=args.method, min_score=args.min_score,
              min_sentence_score=args.min_sentence_score, M=args.M, ef=args.ef)
    result = rag.diagnose(args.question, args.k, args.method, args.ef)

    print(f"Corpus: {len(chunks)} chunks from {len({c.source for c in chunks})} guides")
    print(f"Question: {args.question}")
    print(f"Search: {result['method']}, k={args.k}, ef={args.ef}, "
          f"chunk_size={args.chunk_size}, overlap={args.overlap}")
    print("\nRetrieved:")
    for i, (chunk, score) in enumerate(result["retrieved"], start=1):
        print(f"  [{i}] {score:.3f}  {chunk.id}  {chunk.source} / {chunk.heading}")
        print(f"      {chunk.text[:180]}{'...' if len(chunk.text) > 180 else ''}")

    answer = result["answer"]
    print(f"\nAnswer: {answer.text}")
    if answer.citations:
        print("Citations:")
        for citation in answer.citations:
            print(f"  {citation}")
    if args.debug:
        print(f"\nEvidence rule: {result['evidence_rule']}")
        print(f"Premise supported: {result['premise_supported']}")
        print("\n----- constructed prompt -----")
        print(result["prompt"])


if __name__ == "__main__":
    main()
