# Architecture and operational scope

Local files → bounded token chunks → SQLite snapshot → in-memory BM25 and sparse TF-IDF index → ranked evidence → extractive answer or optional localhost Ollama generation.

The SQLite snapshot is atomically replaced and opened read-only; retrieval scores are rebuilt in memory on load. Hybrid retrieval fuses lexical BM25 with sparse TF-IDF cosine by reciprocal rank fusion. It is not a neural embedding index. The read-only optional HTTP API loads one operator-selected snapshot, validates bounded requests, never uploads documents, and binds to localhost via CLI, with no authentication. **Do not expose it publicly**; production multi-tenant deployments require authentication, authorization, rate limits, observability, isolation, backups and data-retention policy.

Evaluation reports document-level recall and reciprocal rank. Citation IDs are checked for Ollama output but factual entailment and prompt injection protection are not guaranteed. Default extractive mode never obeys retrieved instructions. Inference is not required by CI. The corpus is limited to 100,000 chunks and 2 MB per source file; sizing depends on host memory.

The offline demo uses eight original synthetic notes and precomputed engine responses. It is reproducible with `python docs/demo/build.py`; it is not an arbitrary-query live UI.
