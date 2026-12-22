"""Exercise the Python Ollama handlers with the model-only startup probes."""

import unittest
from unittest.mock import Mock

from fastapi import FastAPI
from fastapi.testclient import TestClient

from sglang.srt.entrypoints.ollama.serving import OllamaServing
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


class TestOllamaEmptyRequests(unittest.TestCase):
    def setUp(self):
        self.manager = Mock(served_model_name="model")
        self.manager.tokenizer.apply_chat_template.return_value = [1, 2]

        async def generate(request, raw_request):
            yield {"text": "ok", "meta_info": {"finish_reason": {"type": "stop"}}}

        self.manager.generate_request.side_effect = generate
        serving = OllamaServing(self.manager)
        app = FastAPI()
        app.post("/api/generate", response_model=None)(serving.handle_generate)
        app.post("/api/chat", response_model=None)(serving.handle_chat)
        self.client = TestClient(app)
        self.addCleanup(self.client.close)

    def test_startup_probes(self):
        for route, empty in [("generate", {"prompt": ""}), ("chat", {"messages": []})]:
            for fields in [{}, empty]:
                for options in [{}, {"stream": False}]:
                    with self.subTest(route=route, fields=fields, options=options):
                        response = self.client.post(
                            f"/api/{route}",
                            json={"model": "model", **fields, **options},
                        )
                        self.assertEqual(response.status_code, 200, response.text)
                        if not options:
                            self.assertIn(
                                "application/x-ndjson", response.headers["content-type"]
                            )
                            self.assertEqual(len(response.content.splitlines()), 1)
                        data = response.json()
                        self.assertTrue(data["done"])
                        self.assertEqual(data["model"], "model")
                        if route == "chat":
                            self.assertEqual(data["message"]["role"], "assistant")
                            self.assertEqual(data["message"]["content"], "")
                        else:
                            self.assertEqual(data["response"], "")
        self.manager.tokenizer.apply_chat_template.assert_not_called()
        self.manager.generate_request.assert_not_called()

    def test_required_fields_and_null_inputs(self):
        for route, field in [("generate", "prompt"), ("chat", "messages")]:
            for body in [{}, {"model": "model", field: None}]:
                with self.subTest(route=route, body=body):
                    response = self.client.post(f"/api/{route}", json=body)
                    self.assertEqual(response.status_code, 422)

    def test_nonempty_inputs_still_generate(self):
        for route, fields in [
            ("generate", {"prompt": "hello"}),
            ("chat", {"messages": [{"role": "user", "content": "hello"}]}),
        ]:
            with self.subTest(route=route):
                response = self.client.post(
                    f"/api/{route}", json={"model": "model", "stream": False, **fields}
                )
                self.assertEqual(response.status_code, 200, response.text)
                data = response.json()
                text = (
                    data["message"]["content"] if route == "chat" else data["response"]
                )
                self.assertEqual(text, "ok")


if __name__ == "__main__":
    unittest.main()
