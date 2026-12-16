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
