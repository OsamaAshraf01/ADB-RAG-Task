"""Executable checks for exact search, HNSW, chunking, citations, and abstention."""

from __future__ import annotations

import unittest

import numpy as np

from corpus import Chunk, chunk_markdown
from rag import INSUFFICIENT, RAG
from search import HNSWIndex, exact_search, normalize


class SearchTests(unittest.TestCase):
    def test_exact_ranking(self):
        vectors = np.stack([normalize(v) for v in ([1, 0], [0.9, 0.1], [0, 1])])
        hits = exact_search(vectors, [1, 0], 2)
        self.assertEqual([row for row, _ in hits], [0, 1])
        self.assertGreater(hits[0][1], hits[1][1])

    def test_hnsw_returns_distinct_results_and_trace(self):
        vectors = np.stack([normalize(v) for v in np.eye(20)])
        index = HNSWIndex(20, M=6, seed=3).build(vectors)
        ids, trace = index.search(vectors[0], 5, ef=20, trace=True)
        self.assertEqual(len(ids), 5)
        self.assertEqual(len(set(ids)), 5)
        self.assertIn(0, ids)
        self.assertIsNotNone(trace["entry_point"])
        self.assertTrue(trace["final_candidates"])

    def test_chunking_is_configurable_and_nonempty(self):
        text = "# Alpha\n" + " ".join(f"alpha{i}" for i in range(40)) + \
               "\n## Beta\n" + " ".join(f"beta{i}" for i in range(30))
        chunks = chunk_markdown(text, "data/test.md", chunk_size=15, overlap=5)
        self.assertGreater(len(chunks), 2)
        self.assertEqual(len({chunk.id for chunk in chunks}), len(chunks))
        self.assertEqual({chunk.heading for chunk in chunks}, {"Alpha", "Beta"})
        self.assertTrue(all(0 < len(chunk.text.split()) <= 15 for chunk in chunks))
        self.assertEqual(chunk_markdown("", "data/empty.md"), [])


class RagTests(unittest.TestCase):
    def setUp(self):
        self.chunks = [
            Chunk("c1", "data/a.md", "WAL",
                  "The log must be flushed before a dirty page is written to disk."),
            Chunk("c2", "data/b.md", "Buffer pool",
                  "A buffer pool caches pages in memory and tracks dirty pages."),
        ]
        self.rag = RAG(self.chunks, method="exact", min_score=0.0, min_sentence_score=0.0)

    def test_citations_resolve_to_retrieved_chunks(self):
        answer = self.rag.answer("Why must the log be flushed before a dirty page is written?", k=2)
        self.assertTrue(answer.grounded)
        self.assertTrue(answer.citations)
        self.assertTrue(answer.used)
        retrieved = {chunk.id for chunk, _ in answer.retrieved}
        for chunk in answer.used:
            self.assertIn(chunk.id, retrieved)
        for citation in answer.citations:
            self.assertTrue(any(chunk.id in citation for chunk in answer.used))

    def test_abstains_on_unrelated_question(self):
        answer = self.rag.answer("How do I bake sourdough bread at home?", k=2)
        self.assertFalse(answer.grounded)
        self.assertEqual(answer.text, INSUFFICIENT)
        self.assertEqual(answer.citations, [])

    def test_abstains_on_unsupported_premise(self):
        answer = self.rag.answer("Why does the buffer pool use FAISS to find pages?", k=2)
        self.assertFalse(answer.grounded)
        self.assertEqual(answer.text, INSUFFICIENT)
        self.assertEqual(answer.citations, [])


if __name__ == "__main__":
    unittest.main(verbosity=2)
