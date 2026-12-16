import argparse
import json
import sys
from pathlib import Path

from .core import Corpus, evaluate
from .index import read_index, write_index
from .ollama import generate


def main(argv=None):
    parser = argparse.ArgumentParser(prog="evidence-rag")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--corpus", help="Directory of UTF-8 .md and .txt files")
    source.add_argument("--index", type=Path, help="Portable SQLite index")
    parser.add_argument("--chunk-words", type=int, default=150)
    parser.add_argument("--overlap", type=int, default=30)
    parser.add_argument("-k", type=int, default=5)
    parser.add_argument("--method", choices=["bm25", "hybrid"], default="hybrid")
    sub = parser.add_subparsers(dest="command", required=True)
    ask = sub.add_parser("ask")
    ask.add_argument("question")
    ask.add_argument("--ollama", metavar="MODEL")
    evaluation = sub.add_parser("evaluate")
    evaluation.add_argument("queries", type=Path)
    indexing = sub.add_parser("build-index")
    indexing.add_argument("destination", type=Path)
    server = sub.add_parser("serve")
    server.add_argument("--port", type=int, default=8765)
    args = parser.parse_args(argv)
    try:
        if args.command == "serve":
            if not args.index:
                raise ValueError("serve requires --index; run build-index first")
            import uvicorn
            from .api import create_app
            uvicorn.run(create_app(args.index), host="127.0.0.1", port=args.port)
            return 0
        corpus = (read_index(args.index) if args.index else
                  Corpus.from_directory(args.corpus, args.chunk_words, args.overlap))
        if args.command == "ask":
            result = corpus.answer(args.question, args.k, args.method)
            if args.ollama:
                result = generate(result, args.ollama)
        elif args.command == "build-index":
            if not args.corpus:
                raise ValueError("build-index requires --corpus")
            write_index(corpus, args.destination)
            result = {"index": str(args.destination), "chunks": len(corpus.chunks)}
        else:
            result = evaluate(corpus, json.loads(args.queries.read_text(encoding="utf-8")),
                              args.k, args.method)
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0
    except (OSError, ValueError, KeyError, TypeError, ImportError) as exc:
        print(f"evidence-rag: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
