"""Real Qdrant engine (in-memory) and real OpenAI SDK with a simulated HTTP boundary."""
import json
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch
import warnings

try:
    import httpx
    import openai  # noqa: F401
    from qdrant_client import QdrantClient
except ImportError as exc:
    raise unittest.SkipTest("Install requirements-qdrant.txt for Qdrant tests") from exc

from rag.config import Config
from rag.pipeline import Pipeline
from rag.qdrant_search import QdrantStore, split_bytes
from rag.schema import Evidence

WORDS = ("timeout", "price", "factory", "fan", "235", "999")


def fake_vector(text):
    return [float(text.lower().count(word)) for word in WORDS] + [0.1]


class QdrantCase(unittest.TestCase):
    """Shared environment: no network, one in-memory Qdrant per test."""
    extra_env = {}

    def setUp(self):
        warnings.filterwarnings("ignore", message="Payload indexes have no effect")
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.env = patch.dict(os.environ, {
            "RAG_ENV_FILE": str(self.root / "none.env"), "RAG_BACKEND": "openai",
            "RAG_SEARCH_BACKEND": "qdrant", "RAG_CONFIG": "configs/cloud.json",
            "QDRANT_URL": "https://example.invalid:6333", "QDRANT_API_KEY": "qdrant-test-only",
            "OPENROUTER_API_KEY": "openrouter-test-only", "OPENAI_API_KEY": "openai-test-only", "RAG_STATE_DIR": str(self.root / "state"),
            "RAG_OUTPUT_DIR": str(self.root / "output"), "RAG_MODEL_DIR": str(self.root / "models"),
            "RAG_DEVICE": "cpu", "RAG_REQUIRE_ROCM": "false", **self.extra_env})
        self.env.start()
        self.config = Config.read()
        self.requests, self.embedding_requests, self.keys = [], [], []
        self.status, self.finish, self.false_quote = 200, "stop", False
        self.http = patch("httpx.Client.send", autospec=True, side_effect=self.send)
        self.http.start()
        self.qdrant = QdrantClient(":memory:")
        self.connection = patch("rag.qdrant_search.connect", return_value=self.qdrant)
        self.connection.start()

    def tearDown(self):
        self.connection.stop()
        self.http.stop()
        self.env.stop()
        self.temp.cleanup()

    def send(self, client, request, **kwargs):
        payload = json.loads(request.content)
        self.keys.append((request.url.host, request.headers["authorization"]))
        if request.url.path.endswith("/embeddings"):
            self.embedding_requests.append(payload)
            return httpx.Response(200, request=request, json={
                "object": "list", "model": payload["model"], "usage": {"prompt_tokens": 1, "total_tokens": 1},
                "data": [{"object": "embedding", "index": i, "embedding": fake_vector(t)}
                         for i, t in enumerate(payload["input"])]})
        self.requests.append(payload)
        if self.status != 200:
            return httpx.Response(self.status, request=request,
                                  json={"error": {"message": "unavailable", "type": "server_error"}})
        content = payload["messages"][-1]["content"]
        if isinstance(content, list):
            text = "batch timeout: 235"
        else:
            item = json.loads(content)["evidence"][0]
            text = json.dumps({"answer": "235", "evidence_ids": [item["chunk_id"]],
                "proofs": [{"evidence_id": item["chunk_id"], "quote": "invented quote" if self.false_quote else item["content"],
                            "role": "anchor"}], "links": []})
        return httpx.Response(200, request=request, json={"id": "test", "object": "chat.completion",
            "created": 1, "model": payload["model"], "choices": [{"index": 0, "finish_reason": self.finish,
            "message": {"role": "assistant", "content": text}}]})

    def corpus(self, files=None):
        root = self.root / "corpus"
        root.mkdir(exist_ok=True)
        for name, text in (files or {"record.txt": "batch timeout: 235"}).items():
            (root / name).write_text(text)
        return root


DATA = [Evidence("price", "price.txt", "The unit price is USD 12. Code PX-100.", ".txt"),
        Evidence("factory", "factory.txt", "The factory is closed on Sundays.", ".txt"),
        Evidence("fan", "fan.txt", "Replacement fan part FAN-5000-R.", ".txt")]


class QdrantStoreTests(QdrantCase):
    def store(self, revision="r1", data=DATA):
        store = QdrantStore(self.config, self.root / "corpus", revision, data)
        store.upload(time.monotonic() + 10)
        return store

    def test_every_method_ranks_the_matching_chunk_first(self):
        store = self.store()
        for method in ("hybrid", "dense", "bm25"):
            self.config.method = method
            self.assertEqual(store.search("replacement fan FAN-5000-R", time.monotonic() + 10)[0], 2, method)

    def test_upload_is_idempotent_and_complete(self):
        store = self.store()
        self.assertEqual(store.upload(time.monotonic() + 10), 0)
        self.assertTrue(store.complete(time.monotonic() + 10))

    def test_new_revision_never_returns_old_evidence(self):
        self.store()
        new = self.store("r2", [Evidence("new", "new.txt", "The factory is open daily.", ".txt")])
        self.assertEqual(new.search("fan price factory", time.monotonic() + 10), [0])

    def test_one_document_cannot_crowd_out_the_others(self):
        data = [Evidence(f"c{i}", "one.txt", f"fan fan note {i}", ".txt") for i in range(6)]
        data.append(Evidence("x", "two.txt", "A fan is listed here among many other unrelated words.", ".txt"))
        self.assertIn(6, self.store(data=data).search("fan", time.monotonic() + 10)[:4])

    def test_single_document_still_fills_the_context(self):
        data = [Evidence(f"c{i}", "one.txt", f"fan note {i}", ".txt") for i in range(8)]
        self.assertEqual(len(self.store(data=data).search("fan", time.monotonic() + 10)), 8)

    def test_split_bytes_keeps_text_and_limit(self):
        parts = list(split_bytes("é" * 700 + "\nshort\n", 512))
        self.assertEqual("".join(parts), "é" * 700 + "\nshort\n")
        self.assertTrue(all(len(p.encode()) <= 512 for p in parts))


class QdrantConfigTests(QdrantCase):
    def test_missing_or_insecure_settings_are_rejected(self):
        for name, value, message in (("QDRANT_URL", "", "QDRANT_URL"), ("QDRANT_URL", "http://x.example", "HTTPS"),
                                     ("RAG_SEARCH_BACKEND", "chroma", "qdrant")):
            with patch.dict(os.environ, {name: value}), self.assertRaisesRegex(ValueError, message):
                Config.read()
        with patch.dict(os.environ, {"QDRANT_API_KEY": ""}), self.assertRaisesRegex(ValueError, "QDRANT_API_KEY"):
            Pipeline(self.config)


if __name__ == "__main__":
    unittest.main()
