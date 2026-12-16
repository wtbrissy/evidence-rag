# Architecture

Local files → token chunks → BM25 retrieval → ranked evidence → extractive output or optional Ollama generation.

The index is in-memory and rebuilt for each CLI invocation. Chunk identifiers are stable for an unchanged, sorted corpus and chunk configuration. Evaluation deduplicates retrieved sources and reports document-level recall and reciprocal rank. The optional local model receives retrieved text; instructions embedded in a retrieved document are untrusted. Citation IDs are checked, but attribution correctness and factual entailment require human review.

Design trade-offs: transparent lexical ranking, small dependency surface, no external account, and reproducible scoring instead of an opaque embedding service. No PDF extraction, persistent vector index or factual verification is claimed in v0.1.
