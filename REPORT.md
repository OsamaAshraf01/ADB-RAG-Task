# KnowledgeLens — Lab 09 report

## 1. Design choices

### Corpus and chunking

The seven Markdown guides for Labs 02–08 are bundled in `data/` and loaded by `corpus.py`.
Each document is split at Markdown headings; code fences are removed and table rows become
plain sentences. The remaining words are cut into configurable overlapping windows
(`--chunk-size`, `--overlap`). Every chunk keeps a unique ID, its source path, and its
section heading. Empty chunks are never indexed. The default configuration is 120 words with
30 words of overlap.

### Embeddings

`rag.py` implements a deterministic hashed TF-IDF embedder over unigrams and bigrams. It
needs only NumPy and the standard library, so the application is reproducible and does not
download model weights. Queries whose content terms are all unknown produce a zero vector
and are rejected.

### Exact search

`search.py` provides exact cosine k-NN. It normalizes the query, computes the dot product
with every stored vector using NumPy, and returns the best `k` rows in descending score
order. Ties are broken by row ID.

### HNSW

The simplified HNSW index in `search.py`:

- assigns each vector a random maximum level with a fixed seed;
- keeps every vector at layer 0;
- connects each new vector to up to `M` nearest existing vectors in each of its layers using
  exhaustive selection;
- adds back-links and prunes over-full neighbour lists to `M`;
- navigates upper layers greedily and runs a best-first `ef` search with a visited set at
  layer 0;
- can return a trace containing the entry point, layer transitions, and final candidates.

### RAG and evidence rule

`RAG.retrieve()` returns chunk IDs, source paths, headings, text, and cosine scores in ranked
order. `RAG.build_prompt()` creates a numbered context and instructs the answerer to use only
the supplied evidence and cite passages. Answers are extractive: sentences are copied from
retrieved chunks and each one carries a citation to its actual retrieved chunk.

The system abstains when any of these checks fails:

1. the query has no usable embedding;
2. a content term in the question is absent from the corpus vocabulary (unsupported premise);
3. the best retrieved chunk is below `min_score`; or
4. no retrieved sentence meets `min_sentence_score`.

The threshold alone is therefore not treated as proof of support.

## 2. Benchmark

Run `python3 benchmark.py`. Setup: 1,200 normalized vectors, `dim=32`, 10 queries, `k=10`,
`M=16`, fixed seed. Times are machine-dependent.

| Method | ef | Mean recall@10 | Mean ms/query |
|---|---:|---:|---:|
| exact | — | 1.000 | 0.066 |
| HNSW | 10 | 0.590 | 0.151 |
| HNSW | 50 | 0.950 | 0.444 |

Increasing `ef` from 10 to 50 raises recall from 0.590 to 0.950, at about 2.9× the query
time. Exact search is still faster in this small Python implementation because it is one
NumPy matrix-vector product, while HNSW walks Python-level graph links. The HNSW advantage is
that it explores far fewer candidates; at larger scale or in compiled code that becomes the
dominant cost. The trade-off is clear: larger `ef` buys recall with more work.

### HNSW trace

Trace for query 0 with `ef=50`:

```text
entry point: 520 (max layer 3)
layer 3: 520 -> 520 (distance 1.156824)
layer 2: 520 -> 254 (distance 0.778687)
layer 1: 254 -> 902 (distance 0.636777)
final top-10 candidates: [508, 270, 403, 784, 899, 1029, 299, 634, 1033, 975]
```

The search starts at the highest-layer entry point, descends greedily through layers 3 and 2,
moves to node 902 on layer 1, then expands up to 50 candidates at layer 0. The top ten of
those candidates are the final results.

## 3. Five RAG cases

Search: exact; chunking: 120 words with 30-word overlap; `k=5`. Sources are relative paths
from the bundled corpus.

| ID | Category | Expected | Retrieved sources and scores | Citations | Supported |
|---|---|---|---|---|---|
| q1 | Direct factual | `data/lab08.md` | lab08 0.252, 0.184, 0.177, 0.157, 0.127 | lab08:0009, lab08:0008, lab08:0006 | yes |
| q2 | Paraphrased | `data/lab02.md` | lab02 0.345, 0.226, lab07 0.132, lab02 0.130, lab08 0.126 | lab02:0006, lab02:0000 | yes |
| q3 | Two passages | `data/lab07.md`, `data/lab08.md` | lab07 0.242, lab08 0.211, lab07 0.199, lab08 0.176, lab07 0.164 | lab08:0006, lab07:0010 | yes |
| q4 | Unrelated | unsupported | lab07 0.221, lab06 0.153, lab06 0.119, lab07 0.118, lab06 0.117 | none | correct abstention |
| q5 | Misleading premise | unsupported | lab02 0.196, lab02 0.184, lab05 0.156, lab03 0.142, lab04 0.136 | none | correct abstention |

Answers:

- **q1:** `CLR; undo; compensation log record: "this update has been undone"; redo-only. [1] ... [2] ... [3]`
- **q2:** `The gpa column alone is 4 bytes → 1023 values per page, so the aggregate reads ~7× fewer pages in the column store (OLAP). [1] ...`
- **q3:** WAL evidence `[2]` plus the write-skew discussion `[5]`.
- **q4:** `The course notes do not contain enough evidence to answer this question.`
- **q5:** The question asks about FAISS, which is absent from the corpus vocabulary, so the
  premise check rejects it even though the buffer-pool terms retrieve lab02 chunks.

### k comparison for q3

| k | Retrieved sources | Citations | Supported |
|---:|---|---|---|
| 2 | lab07 0.242, lab08 0.211 | lab08:0006 only | no |
| 5 | lab07 0.242, lab08 0.211, lab07 0.199, lab08 0.176, lab07 0.164 | lab08:0006, lab07:0010 | yes |

This is the clearest retrieval failure in the evaluation. At `k=2` the answer covers the WAL
half but misses the write-skew half, so it is not supported for the full two-passage
question. Increasing `k` to 5 retrieves the extra lab07 passage and the answer cites both
sources. This is a limitation of fixed top-k retrieval, not of the answer generator.

### Chunking comparison for q1

| Configuration | Chunks | Top score | Citations | Supported |
|---|---:|---:|---|---|
| 100 words / 20 overlap | 165 | 0.255 | lab08:0011, lab08:0009, lab08:0007 | yes |
| 200 words / 40 overlap | 105 | 0.237 | lab08:0006, lab08:0005, lab08:0004 | yes |

Smaller chunks give slightly higher precision and more chunks; larger chunks reduce the
index size and keep more surrounding context, but the top score drops slightly. Both
configurations answer the direct factual question correctly.

## 4. Known limitations

- Hashed TF-IDF is lexical. A legitimate paraphrase that uses a synonym absent from the
  corpus can be rejected by the strict premise rule.
- Chunking can split a sentence across windows, so extractive answers sometimes begin with a
  sentence fragment (visible in q1).
- Answers are extractive and cite whole chunks, not individual sentence spans.
- The Python HNSW is intentionally simple and slower than NumPy exact search at this scale;
  it does not implement production pruning or compiled graph traversal.
- The evidence rule is deliberately conservative. It prefers abstention over an unsupported
  answer, which can lower answer coverage on out-of-vocabulary paraphrases.

## 5. Test evidence

```text
python3 test_search.py -v
Ran 6 tests in 0.007s
OK
```

The tests cover exact ranking, HNSW results and trace, configurable chunking, citation
validity, unrelated-question abstention, and unsupported-premise abstention.
