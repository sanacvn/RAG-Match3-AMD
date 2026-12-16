"""Real OpenAI SDK through a local HTTP boundary, with the in-memory Qdrant engine."""
import json
import os
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import patch

try:
    import openai
    from test_qdrant import QdrantCase
except ImportError as exc:
    raise unittest.SkipTest("Install requirements-cloud.txt for OpenAI tests") from exc

from rag.config import Config, load_env
from rag.openai_models import OpenAIModels
from rag.pipeline import Pipeline
from rag.schema import Evidence


class OpenAITests(QdrantCase):
    def test_config_file_exists_and_openai_is_supported(self):
        self.assertEqual((self.config.backend, self.config.search_backend, self.config.method), ("openai", "qdrant", "hybrid"))
        self.assertEqual((self.config.openai_model, self.config.openai_vision_model, self.config.openai_embedding_model),
                         ("anthropic/claude-haiku-5.5", "anthropic/claude-haiku-5.5", "baai/bge-m3"))
        os.environ["OPENAI_MODEL"] = "another-model"
        self.assertNotEqual(Config.read().signature(), self.config.signature())
        self.assertNotIn("openrouter-test-only", repr(self.config))

    def test_pipeline_uses_openai_with_qdrant_and_restores_without_local_models(self):
        corpus = self.corpus()
        with patch("rag.pipeline.LocalModels", side_effect=AssertionError("No local weights should load")):
            pipeline = Pipeline(self.config)
            pipeline.index(corpus, time.monotonic() + 10)
            result, _ = pipeline.query(corpus, "What is the batch timeout?", time.monotonic() + 10)
            self.assertEqual(result, {"answer": "235", "citations": ["record.txt"]})
            self.assertTrue(Pipeline(self.config).restore())
        self.assertTrue(self.embedding_requests)
        self.assertEqual(self.requests[-1]["response_format"], {"type": "json_object"})

    def test_each_provider_only_receives_its_own_key(self):
        corpus = self.corpus()
        pipeline = Pipeline(self.config)
        pipeline.index(corpus, time.monotonic() + 10)
        pipeline.query(corpus, "What is the batch timeout?", time.monotonic() + 10)
        self.assertEqual(set(self.keys), {("openrouter.ai", "Bearer openrouter-test-only")})
        self.keys.clear()
        os.environ["OPENAI_BASE_URL"] = "https://api.openai.com/v1"
        OpenAIModels(Config.read()).answer("timeout?", [Evidence("a", "record.txt", "batch timeout: 235", ".txt")],
                                           time.monotonic() + 5)
        self.assertEqual(self.keys, [("api.openai.com", "Bearer openai-test-only")])

    def test_openrouter_requests_disable_reasoning_tokens(self):
        evidence = [Evidence("a", "record.txt", "batch timeout: 235", ".txt")]
        OpenAIModels(self.config).answer("timeout?", evidence, time.monotonic() + 5)
        self.assertEqual(self.requests[-1]["reasoning"], {"enabled": False})
        os.environ["OPENAI_BASE_URL"] = "https://api.openai.com/v1"
        OpenAIModels(Config.read()).answer("timeout?", evidence, time.monotonic() + 5)
        self.assertNotIn("reasoning", self.requests[-1])

    def test_chat_returns_free_text_with_read_locations(self):
        corpus = self.corpus()
        pipeline = Pipeline(self.config)
        pipeline.index(corpus, time.monotonic() + 10)
        with patch.object(pipeline.models, "_complete", return_value=" Timeout-nya 235. ") as complete:
            result, trace = pipeline.chat(corpus, "What is the batch timeout?", time.monotonic() + 10)
        self.assertEqual(result["answer"], "Timeout-nya 235.")
        self.assertIn("record.txt", " ".join(result["sources"]))
        self.assertIn("235", complete.call_args.args[1][1]["content"])
        self.assertEqual(trace["reason"], "chat")

    def test_reindex_ignores_stale_points_from_a_different_transcription(self):
        from PIL import Image
        corpus = self.corpus()
        Image.new("RGB", (20, 20)).save(corpus / "shot.png")
        pipeline = Pipeline(self.config)
        for text in ("label: first reading", "label: second reading"):
            with patch.object(pipeline.models, "vision", return_value=text):
                pipeline.index(corpus, time.monotonic() + 10)
        found, _ = pipeline.retriever.search("label reading", time.monotonic() + 10)
        self.assertNotIn("first reading", " ".join(e.content for e in found))

    def test_false_llm_quote_is_rejected(self):
        corpus = self.corpus()
        pipeline = Pipeline(self.config)
        pipeline.index(corpus, time.monotonic() + 10)
        self.false_quote = True
        self.assertEqual(pipeline.query(corpus, "What is the batch timeout?", time.monotonic() + 10)[0],
                         {"answer": "", "citations": []})

    def test_http_failure_has_no_retry_and_incomplete_answers_are_errors(self):
        model = OpenAIModels(self.config)
        evidence = [Evidence("a", "record.txt", "batch timeout: 235", ".txt")]
        self.status = 503
        with self.assertRaises(openai.InternalServerError): model.answer("timeout?", evidence, time.monotonic() + 5)
        self.assertEqual(len(self.requests), 1)
        self.status, self.finish = 200, "length"
        with self.assertRaisesRegex(ValueError, "incomplete"): model.answer("timeout?", evidence, time.monotonic() + 5)

    def test_vision_uses_image_input_and_configured_model(self):
        from PIL import Image
        self.config.openai_vision_model = "vision-model"
        image = self.root / "test.png"
        Image.new("RGB", (20, 20)).save(image)
        self.assertEqual(OpenAIModels(self.config).vision(image, time.monotonic() + 5), "batch timeout: 235")
        self.assertEqual(self.requests[-1]["model"], "vision-model")
        self.assertTrue(self.requests[-1]["messages"][0]["content"][1]["image_url"]["url"].startswith("data:image/png;base64,"))

    def test_missing_key_and_invalid_config_errors(self):
        os.environ["OPENROUTER_API_KEY"] = ""
        with self.assertRaisesRegex(ValueError, "OPENROUTER_API_KEY"): OpenAIModels(self.config)
        os.environ["OPENAI_BASE_URL"] = "http://unsafe.example/v1"
        with self.assertRaisesRegex(ValueError, "HTTPS"): Config.read()
        os.environ["OPENAI_BASE_URL"] = self.config.openai_base_url
        os.environ["RAG_SEARCH_BACKEND"] = "local"
        with self.assertRaisesRegex(ValueError, "requires"): Config.read()

    def test_dotenv_export_and_invalid_line_number_do_not_execute_values(self):
        path = self.root / "test.env"
        path.write_text('export RAG_TEST_CLOUD_VALUE="$(touch /never)"\n')
        load_env(path)
        self.assertEqual(os.environ["RAG_TEST_CLOUD_VALUE"], "$(touch /never)")
        path.write_text('# comment\nOPENAI_API_KEY: secret-not-to-print\n')
        with self.assertRaisesRegex(ValueError, "line 2") as caught: load_env(path)
        self.assertNotIn("secret-not-to-print", str(caught.exception))


if __name__ == "__main__":
    unittest.main()
