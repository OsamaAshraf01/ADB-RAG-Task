"""Reproducible exact-vs-HNSW vector search benchmark and query trace."""

from __future__ import annotations

import time

import numpy as np

from search import HNSWIndex, exact_search, normalize

N_VECTORS = 1200
DIM = 32
N_QUERIES = 10
K = 10
M = 16
SEED = 42


def timed_search(search, vectors, queries) -> float:
    search(vectors, queries[0], K)  # warm-up
    start = time.perf_counter()
    for query in queries:
        search(vectors, query, K)
    return (time.perf_counter() - start) * 1000 / len(queries)


def main() -> None:
    rng = np.random.default_rng(SEED)
    vectors = np.stack([normalize(row) for row in rng.normal(size=(N_VECTORS, DIM))])
    queries = np.stack([normalize(row) for row in rng.normal(size=(N_QUERIES, DIM))])
    truth = [[row for row, _ in exact_search(vectors, query, K)] for query in queries]

    index = HNSWIndex(DIM, M=M, seed=SEED).build(vectors)
    print(f"{N_VECTORS} normalized vectors, dim={DIM}, {N_QUERIES} queries, k={K}, M={M}")
    print(f"{'method':<10}{'ef':>4}{'mean recall@10':>18}{'mean ms/query':>18}")

    exact_ms = timed_search(lambda data, q, k: exact_search(data, q, k), vectors, queries)
    print(f"{'exact':<10}{'-':>4}{1.0:>18.3f}{exact_ms:>18.3f}")

    for ef in (10, 50):
        found = [index.search(query, K, ef) for query in queries]
        recall = np.mean([len(set(result) & set(expected)) / K
                          for result, expected in zip(found, truth)])

        start = time.perf_counter()
        for _ in range(5):
            for query in queries:
                index.search(query, K, ef)
        elapsed = (time.perf_counter() - start) * 1000 / (5 * len(queries))
        print(f"{'hnsw':<10}{ef:>4}{recall:>18.3f}{elapsed:>18.3f}")

    _, trace = index.search(queries[0], K, 50, trace=True)
    print("\nHNSW trace for query 0 (ef=50):")
    print(f"  entry point: {trace['entry_point']} (max layer {trace['max_layer']})")
    print("  layer transitions:")
    for step in trace["layer_transitions"] or [{"layer": 0, "from": trace["entry_point"],
                                                "to": trace["entry_point"], "distance": 0.0}]:
        print(f"    layer {step['layer']}: {step['from']} -> {step['to']} "
              f"(distance {step['distance']:.6f})")
    print(f"  final candidates (top {K} of {len(trace['final_candidates'])}): "
          f"{trace['final_candidates'][:K]}")


if __name__ == "__main__":
    main()
