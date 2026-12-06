"""Exact cosine search and a small HNSW index with a query trace."""

from __future__ import annotations

import heapq
import math
import random

import numpy as np


def normalize(vector) -> np.ndarray:
    value = np.asarray(vector, dtype=np.float32)
    norm = np.linalg.norm(value)
    return value / norm if norm else value


def exact_search(vectors: np.ndarray, query, k: int) -> list[tuple[int, float]]:
    """Return (row, cosine score) for the best k rows, best first; ties by row id."""
    if k <= 0 or len(vectors) == 0:
        return []
    q = normalize(query)
    scores = np.asarray(vectors, dtype=np.float32) @ q
    order = np.argsort(-scores, kind="stable")[:min(k, len(vectors))]
    return [(int(row), float(scores[row])) for row in order]


class HNSWIndex:
    """A compact HNSW: random levels, exhaustive neighbour selection, greedy/ef search."""

    def __init__(self, dim: int, M: int = 16, seed: int = 0) -> None:
        if M < 2:
            raise ValueError("M must be at least 2")
        self.dim = dim
        self.M = M
        self.rng = random.Random(seed)
        self.level_mult = 1.0 / math.log(M)
        self.vectors = np.empty((0, dim), dtype=np.float32)
        self.levels: list[int] = []
        self.graph: list[dict[int, list[int]]] = []
        self.entry: int | None = None

    def __len__(self) -> int:
        return len(self.levels)

    def _distances(self, query: np.ndarray, ids: list[int]) -> np.ndarray:
        return 1.0 - self.vectors[ids] @ query

    def add(self, vector) -> int:
        node = len(self.levels)
        if node == len(self.vectors):
            grown = np.empty((max(16, 2 * len(self.vectors)), self.dim), dtype=np.float32)
            grown[:node] = self.vectors[:node]
            self.vectors = grown
        self.vectors[node] = normalize(vector)
        level = int(-math.log(1.0 - self.rng.random()) * self.level_mult)
        self.levels.append(level)
        while len(self.graph) <= level:
            self.graph.append({})
        for layer in range(level + 1):
            self.graph[layer][node] = []

        if self.entry is None:
            self.entry = node
            return node

        top = self.levels[self.entry]
        for layer in range(min(level, top) + 1):
            existing = list(self.graph[layer])
            existing.remove(node)
            if not existing:
                continue
            order = np.argsort(self._distances(self.vectors[node], existing))[:self.M]
            neighbours = [existing[i] for i in order]
            self.graph[layer][node] = neighbours
            for neighbour in neighbours:
                links = self.graph[layer][neighbour]
                links.append(node)
                if len(links) > self.M:
                    keep = np.argsort(self._distances(self.vectors[neighbour], links))[:self.M]
                    self.graph[layer][neighbour] = [links[i] for i in keep]
        if level > top:
            self.entry = node
        return node

    def build(self, vectors: np.ndarray) -> "HNSWIndex":
        for vector in vectors:
            self.add(vector)
        return self

    def _search_layer(self, query: np.ndarray, entry_points: list[int], ef: int,
                      layer: int) -> list[tuple[float, int]]:
        visited = set(entry_points)
        distances = self._distances(query, entry_points)
        candidates = list(zip(distances.tolist(), entry_points))
        heapq.heapify(candidates)
        results = [(-distance, node) for distance, node in candidates]
        heapq.heapify(results)
        while len(results) > ef:
            heapq.heappop(results)

        while candidates:
            distance, node = heapq.heappop(candidates)
            if distance > -results[0][0]:
                break
            fresh = [n for n in self.graph[layer].get(node, ()) if n not in visited]
            if not fresh:
                continue
            visited.update(fresh)
            for d, n in zip(self._distances(query, fresh).tolist(), fresh):
                if len(results) < ef or d < -results[0][0]:
                    heapq.heappush(candidates, (d, n))
                    heapq.heappush(results, (-d, n))
                    if len(results) > ef:
                        heapq.heappop(results)
        return sorted((-distance, node) for distance, node in results)

    def search(self, query, k: int, ef: int = 50, trace: bool = False):
        if self.entry is None or k <= 0:
            return ([], {"entry_point": None, "layer_transitions": [],
                         "final_candidates": []}) if trace else []
        q = normalize(query)
        entry = self.entry
        transitions = []
        for layer in range(self.levels[entry], 0, -1):
            found = self._search_layer(q, [entry], 1, layer)
            next_entry = found[0][1]
            transitions.append({"layer": layer, "from": entry, "to": next_entry,
                                "distance": round(float(found[0][0]), 6)})
            entry = next_entry
        found = self._search_layer(q, [entry], max(ef, k), 0)
        ids = [node for _, node in found[:k]]
        if not trace:
            return ids
        return ids, {
            "entry_point": self.entry,
            "max_layer": self.levels[self.entry],
            "layer_transitions": transitions,
            "final_candidates": [node for _, node in found],
        }
