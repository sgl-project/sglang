import json
import unittest
from unittest.mock import Mock

from sglang.srt.entrypoints.ollama.protocol import (
    OllamaChatRequest,
    OllamaGenerateRequest,
)
from sglang.srt.entrypoints.ollama.serving import OllamaServing
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestOllamaStreamUsage(unittest.IsolatedAsyncioTestCase):
    async def _check_stream(self, endpoint, counts):
        async def generate_request(request, raw_request):
            if request.stream:
                yield {
                    "text": "ok",
                    "meta_info": {"prompt_tokens": 2, "completion_tokens": 1},
                }
            yield {
                "text": "ok",
                "meta_info": {"finish_reason": {"type": "stop"}, **counts},
            }

        manager = Mock(served_model_name="model", generate_request=generate_request)
        manager.tokenizer.apply_chat_template.return_value = [1, 2]
        serving = OllamaServing(manager)
        if endpoint == "chat":
            handle = serving.handle_chat
            request = OllamaChatRequest(
                model="model", messages=[{"role": "user", "content": "hi"}]
            )
        else:
            handle = serving.handle_generate
            request = OllamaGenerateRequest(model="model", prompt="hi")

        stream = await handle(request, None)
        first, final = [json.loads(line) async for line in stream.body_iterator]
        self.assertFalse(first["done"])
        self.assertEqual(
            first["message"]["content"] if endpoint == "chat" else first["response"],
            "ok",
        )
        self.assertTrue(final["done"])
        request.stream = False
        full = await handle(request, None)
        for key in ("prompt_eval_count", "eval_count"):
            self.assertNotIn(key, first)
            self.assertEqual(final.get(key), getattr(full, key))

    async def test_chat_counts(self):
        await self._check_stream("chat", {"prompt_tokens": 7, "completion_tokens": 3})

    async def test_generate_counts(self):
        await self._check_stream(
            "generate", {"prompt_tokens": 7, "completion_tokens": 3}
        )

    async def test_zero_and_missing_counts(self):
        for endpoint in ("chat", "generate"):
            with self.subTest(endpoint=endpoint):
                await self._check_stream(endpoint, {"completion_tokens": 0})

    async def test_missing_counts(self):
        for endpoint in ("chat", "generate"):
            await self._check_stream(endpoint, {})


if __name__ == "__main__":
    unittest.main()
