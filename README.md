# EvidenceRAG

**Retrieval you can inspect. Answers you can trace.**

A minimal, local-first toolkit for source-grounded document retrieval and retrieval evaluation. It starts with transparent BM25 rather than hiding the retrieval step behind a model.

[![CI](https://github.com/wtbrissy/evidence-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/wtbrissy/evidence-rag/actions/workflows/ci.yml)

![Actual generated dashboard](docs/demo/screenshot.png)

**[Download the interactive or standalone demo and packages from Releases](https://github.com/wtbrissy/evidence-rag/releases/latest).**



## Quick start

Requires Python 3.10+. No API key and no runtime dependencies.

```bash
pip install .
evidence-rag --corpus examples/corpus ask "How does a battery store electricity?"
evidence-rag --corpus examples/corpus -k 2 evaluate examples/queries.json
```

The answer includes ranked text chunks, relative source paths, stable evidence IDs and scores. If no matching terms exist, it abstains.

## How it works

```mermaid
flowchart LR
  A[Local Markdown and text] --> B[Overlapping chunks]
  B --> C[BM25 index]
  C --> D[Ranked evidence]
  D --> E[Extractive answer]
  D --> F[Optional local LLM]
```

Optional: after starting Ollama on localhost and installing an appropriate model:

```bash
evidence-rag --corpus examples/corpus ask "What is an error budget?" --ollama qwen2.5:3b
```

Generation requires a local Ollama server. Citation IDs are checked; they do not establish factual accuracy. Never put confidential material in a shared corpus. Retrieved data may contain prompt injection; use the default extractive mode for untrusted documents.

## Evaluation and development

```bash
python -m unittest discover -s tests -v
```

Evaluation reports document-level recall@k and MRR@k. The sample corpus is deliberately synthetic; results are smoke-test evidence, not a general benchmark. See [architecture](docs/ARCHITECTURE.md).

## Roadmap

Persistent indexing, hybrid lexical/embedding retrieval, relevance labelling and entailment evaluation. Open to small, reproducible contributions.

MIT licensed. v0.2; production-oriented local toolkit, not a multi-tenant production service.
