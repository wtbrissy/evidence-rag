import tempfile
import unittest
from pathlib import Path

from evidence_rag import Corpus, evaluate


class TestRetrieval(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        root = Path(self.temp.name)
        (root / "alpha.md").write_text("Solar battery energy energy storage", encoding="utf-8")
        (root / "beta.txt").write_text("database index query reliability", encoding="utf-8")
        self.corpus = Corpus.from_directory(root)

    def tearDown(self):
        self.temp.cleanup()

    def test_rank_and_score(self):
        self.assertEqual(self.corpus.search("battery energy")[0].source, "alpha.md")
        self.assertGreater(self.corpus.search("battery")[0].score, 0)

    def test_no_evidence(self):
        self.assertEqual(self.corpus.answer("unmatchedzz")["citation_status"], "no_evidence")

    def test_citations(self):
        result = self.corpus.answer("database")
        self.assertIn("[" + result["evidence"][0]["id"] + "]", result["answer"])

    def test_eval(self):
        result = evaluate(self.corpus, [{"query": "database", "relevant_sources": ["beta.txt"]}], 1)
        self.assertEqual(result["recall_at_k"], 1.0)
        self.assertEqual(result["mrr_at_k"], 1.0)

    def test_validation(self):
        with self.assertRaises(ValueError):
            self.corpus.search("battery", 0)
        with self.assertRaises(ValueError):
            Corpus.from_directory(self.temp.name, 4, 4)

    def test_common_query_words_dont_create_hits(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "battery.md").write_text("The battery stores energy.", encoding="utf-8")
            (root / "unrelated.md").write_text("The service is reliable.", encoding="utf-8")
            corpus = Corpus.from_directory(root)
            for method in ("bm25", "hybrid"):
                self.assertEqual([hit.source for hit in corpus.search("What is the battery?", method=method)], ["battery.md"])
                self.assertFalse(corpus.search("what is the", method=method))
