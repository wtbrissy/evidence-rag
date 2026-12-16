# evidence-rag 0.2.0

## v0.2: Persistent, inspectable retrieval

- Atomic read-only SQLite snapshots; BM25 and sparse TF-IDF rank fusion.
- Optional **localhost-only** FastAPI service with bounded queries and read-only endpoints.
- Offline interactive evidence explorer generated from eight original synthetic notes.
- Evaluation for both retrieval methods; reference traceability is not fact verification.

```bash
pip install '.[api]'
evidence-rag --corpus demo_corpus build-index corpus.sqlite
evidence-rag --index corpus.sqlite --method hybrid ask "What is an error budget?"
evidence-rag --index corpus.sqlite serve --port 8765
```

The API binds to 127.0.0.1. Do not expose it as a multi-tenant or publicly accessible service. The index is local and may contain sensitive source text.

[Rebuild the offline demo](docs/demo/build.py) with `python docs/demo/build.py` after installation.


Release scope: local, single-operator workflows. Browser demo checks, package builds and cross-version unit tests run in CI. Not a certification of enterprise deployments, security or production performance. See README and architecture documentation for limitations.
