"""Read-only, optional localhost API. No document upload or arbitrary paths."""
from .index import read_index


def create_app(index_path):
    from fastapi import FastAPI, HTTPException
    from pydantic import BaseModel, Field
    from typing import Literal
    corpus = read_index(index_path)
    app = FastAPI(title="EvidenceRAG", version="0.2.0")

    class Query(BaseModel):
        question: str = Field(min_length=1, max_length=10000)
        k: int = Field(default=5, ge=1, le=100)
        method: Literal["bm25", "hybrid"] = "hybrid"

    @app.get("/health")
    def health():
        return {"status": "ok", "chunks": len(corpus.chunks)}

    @app.post("/search")
    def search(query: Query):
        return {"retrieval": query.method,
                "evidence": [e.to_dict() for e in corpus.search(query.question, query.k, query.method)]}

    @app.post("/ask")
    def ask(query: Query):
        try:
            return corpus.answer(query.question, query.k, query.method)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
    return app
