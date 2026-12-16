import tempfile
import unittest
from pathlib import Path
from evidence_rag import Corpus
from evidence_rag.index import read_index, write_index

class PersistenceTest(unittest.TestCase):
    def test_roundtrip_and_hybrid(self):
        corpus = Corpus.from_directory("examples/corpus")
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "index.sqlite"
            write_index(corpus, path)
            loaded = read_index(path)
            for method in ["bm25", "hybrid"]:
                self.assertEqual(corpus.search("battery energy", method=method),
                                 loaded.search("battery energy", method=method))
            self.assertEqual(loaded.answer("unmatchedzz", method="hybrid")["citation_status"], "no_evidence")

    def test_invalid_index(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "invalid.sqlite"
            path.write_text("not an index")
            with self.assertRaises(ValueError):
                read_index(path)

    def test_read_only_api(self):
        from fastapi.testclient import TestClient
        from evidence_rag.api import create_app
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "index.sqlite"
            write_index(Corpus.from_directory("examples/corpus"), path)
            with TestClient(create_app(path)) as client:
                self.assertEqual(client.get("/health").status_code, 200)
                r = client.post("/ask", json={"question": "battery", "method": "hybrid"})
                self.assertEqual(r.status_code, 200)
                self.assertTrue(r.json()["evidence"])
                self.assertEqual(client.post("/ask", json={"question":"x","k":101}).status_code, 422)
