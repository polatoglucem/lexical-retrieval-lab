# lexical retrieval lab

BM25 from scratch, using only the Python standard library. A small inverted index for inspecting the retrieval step before an LLM sees a document.

- Unicode normalization, document replacement and removal
- exact per-term BM25 score breakdown
- deterministic ranking and JSON persistence
- a simple command line and no model/API dependencies

```sh
python search.py build demo.jsonl index.json
python search.py search index.json "attention cache"
python -m unittest -v
python bench.py
```

The tests include 250 seeded index mutations checked against a direct scoring implementation. The benchmark compares ranking to that reference on 5,000 generated documents; the timing is machine-dependent and the reference deliberately prioritizes clarity over speed. See `results.txt`.

The input is JSON Lines with string fields `id`, `title`, and `text`. Titles and bodies are indexed together. Repeated query terms count once. BM25 uses positive log IDF, term-frequency saturation and document-length normalization.

This is an exact-token lexical search engine, not semantic search: synonyms, misspellings and cross-language matching are not inferred. The saved index rebuilds on load; it is not a production storage engine. No external services or personal data.

Built with AI assistance; review and reproduce locally.
