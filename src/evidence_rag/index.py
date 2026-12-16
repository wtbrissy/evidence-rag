"""Portable SQLite index snapshots, written atomically and opened read-only."""
from __future__ import annotations

import os
import sqlite3
import tempfile
from contextlib import closing
from pathlib import Path
from .core import Corpus, Evidence

SCHEMA_VERSION = 1
MAX_CHUNKS = 100_000


def write_index(corpus: Corpus, destination: str | Path) -> None:
    path = Path(destination).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    if len(corpus.chunks) > MAX_CHUNKS:
        raise ValueError(f"Index is limited to {MAX_CHUNKS} chunks")
    fd, tmp = tempfile.mkstemp(prefix=".evidence-", suffix=".sqlite", dir=path.parent)
    os.close(fd)
    try:
        with closing(sqlite3.connect(tmp)) as conn:
            conn.execute("PRAGMA user_version=1")
            conn.execute("CREATE TABLE chunks (id TEXT PRIMARY KEY, source TEXT NOT NULL, chunk INTEGER NOT NULL, text TEXT NOT NULL)")
            conn.executemany("INSERT INTO chunks VALUES (?,?,?,?)",
                             [(c.id, c.source, c.chunk, c.text) for c in corpus.chunks])
            conn.commit()
        os.replace(tmp, path)
    finally:
        Path(tmp).unlink(missing_ok=True)


def read_index(path: str | Path) -> Corpus:
    source = Path(path).resolve()
    if not source.is_file():
        raise ValueError(f"Index does not exist: {source}")
    try:
        with closing(sqlite3.connect(source.as_uri() + "?mode=ro", uri=True)) as conn:
            if conn.execute("PRAGMA user_version").fetchone()[0] != SCHEMA_VERSION:
                raise ValueError("Unsupported index schema version")
            records = conn.execute("SELECT id, source, chunk, text FROM chunks ORDER BY rowid LIMIT ?", (MAX_CHUNKS+1,)).fetchall()
    except sqlite3.Error as exc:
        raise ValueError(f"Invalid index: {exc}") from exc
    if len(records) > MAX_CHUNKS:
        raise ValueError(f"Index exceeds {MAX_CHUNKS} chunks")
    if any(not isinstance(i, str) or not isinstance(s, str) or not isinstance(t, str) or
           not isinstance(n, int) or n < 1 or len(t) > 100_000 for i,s,n,t in records):
        raise ValueError("Index contains invalid chunk records")
    return Corpus([Evidence(i, s, n, t, 0.0) for i,s,n,t in records])
