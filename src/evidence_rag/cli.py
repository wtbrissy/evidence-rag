import argparse
import json
import sys
from pathlib import Path

from .core import Corpus, evaluate
from .ollama import generate


def main(argv=None):
    parser = argparse.ArgumentParser(prog="evidence-rag")
    parser.add_argument("--corpus", required=True, help="Directory of UTF-8 .md and .txt files")
    parser.add_argument("--chunk-words", type=int, default=150)
    parser.add_argument("--overlap", type=int, default=30)
    parser.add_argument("-k", type=int, default=5)
    sub = parser.add_subparsers(dest="command", required=True)
    ask = sub.add_parser("ask")
    ask.add_argument("question")
    ask.add_argument("--ollama", metavar="MODEL")
    evaluation = sub.add_parser("evaluate")
    evaluation.add_argument("queries", type=Path)
    args = parser.parse_args(argv)
    try:
        corpus = Corpus.from_directory(args.corpus, args.chunk_words, args.overlap)
        if args.command == "ask":
            result = corpus.answer(args.question, args.k)
            if args.ollama:
                result = generate(result, args.ollama)
        else:
            result = evaluate(corpus, json.loads(args.queries.read_text(encoding="utf-8")), args.k)
        print(json.dumps(result, indent=2, ensure_ascii=False))
        return 0
    except (OSError, ValueError, KeyError, TypeError) as exc:
        print(f"evidence-rag: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
