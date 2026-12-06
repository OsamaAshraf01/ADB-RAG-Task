# KnowledgeLens — semantic search and RAG over CSAI302 guides

This is a self-contained implementation of the Lab 09 practice case study. It indexes the
Markdown guides for Labs 02–08, supports exact cosine search and a simplified HNSW index,
builds a grounded RAG prompt, and produces extractive answers with citations.

## Setup

```sh
python3 -m pip install -r requirements.txt
```

Only NumPy is required. The embedding model is a deterministic hashed TF-IDF embedder, so
there are no model downloads and no paid API calls.

## Document collection

The guides are already bundled in `data/` as `lab02.md` … `lab08.md`. To refresh them from
the course repository:

```sh
cp ../../lab02/README.md data/lab02.md
cp ../../lab03/README.md data/lab03.md
cp ../../lab04/README.md data/lab04.md
cp ../../lab05/README.md data/lab05.md
cp ../../lab06/README.md data/lab06.md
cp ../../lab07/README.md data/lab07.md
cp ../../lab08/README.md data/lab08.md
```

Run the commands below from this folder.

## Ask a question

```sh
python3 main.py "Why must the log be flushed before a dirty page is written?"
python3 main.py "Why does a column store read fewer pages than a row store?" --method exact --k 3
python3 main.py "What does a compensation log record do during undo?" --debug
```

Options:

- `--method exact|hnsw` — retrieval method.
- `-k/--k` — number of retrieved chunks.
- `--chunk-size`, `--overlap` — word-based chunking configuration.
- `--min-score`, `--min-sentence-score` — evidence thresholds.
- `--M`, `--ef` — HNSW construction and search parameters.
- `--debug` — show the evidence rule, premise check, prompt, scores, answer, and citations.

## Benchmark

```sh
python3 benchmark.py
```

This generates 1,200 normalized 32-dimensional vectors and 10 queries with a fixed seed,
then compares exact search with HNSW at `ef=10` and `ef=50`, including mean recall@10, mean
query time, and a trace of one HNSW query. The captured output is in `benchmark_output.txt`.

## RAG evaluation

```sh
python3 evaluate_rag.py
```

This runs the five questions in `rag_questions.json`, then compares `k=2` vs `k=5` and
chunking `100/20` vs `200/40`. The captured output is in `evaluation_output.txt`.

## Tests

```sh
python3 test_search.py -v
```

The tests cover exact ranking, HNSW results and trace, chunking, citation validity, and
abstention for unrelated and unsupported-premise questions.

## Evidence rule

The system abstains when:

1. the query has no usable embedding,
2. any content term in the question is absent from the corpus vocabulary (an unsupported
   premise),
3. the best retrieved chunk is below `--min-score`, or
4. no sentence in the retrieved chunks meets `--min-sentence-score`.

The similarity threshold alone is not treated as proof of support; the premise/vocabulary
check and the sentence-level check are also required. Answers are extractive and every
citation resolves to a retrieved chunk.

## Files

| File | Purpose |
|---|---|
| `main.py` | CLI for question answering and diagnostics |
| `corpus.py` | Markdown loading and configurable word chunking |
| `search.py` | Exact cosine search and simplified HNSW |
| `rag.py` | Hashed TF-IDF embeddings, retrieval, prompt, extractive answer |
| `benchmark.py` | Reproducible exact-vs-HNSW benchmark and trace |
| `evaluate_rag.py` | Five-question RAG evaluation and comparisons |
| `rag_questions.json` | Evaluation questions and expected sources |
| `test_search.py` | Executable tests |
| `data/` | Bundled lab guides |
| `REPORT.md` | Design, results, trace, evaluation, and limitations |
