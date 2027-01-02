import asyncio
import json
import unittest
from types import SimpleNamespace

from sglang.srt.entrypoints.ollama.protocol import (
    OllamaChatRequest,
    OllamaGenerateRequest,
)
from sglang.srt.entrypoints.ollama.serving import OllamaServing
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class _FakeTokenizerManager:
    served_model_name = "m"
    tokenizer = SimpleNamespace(apply_chat_template=lambda *args, **kwargs: [1])

    def __init__(self, finish_reason: dict):
        self.finish_reason = finish_reason

    async def generate_request(self, obj, request=None):
        if obj.stream:
            yield {"text": "a", "meta_info": {"finish_reason": None}}
        yield {"text": "ab", "meta_info": {"finish_reason": self.finish_reason}}


async def _done_reason(finish_reason: dict, route: str, stream: bool) -> str:
    serving = OllamaServing(_FakeTokenizerManager(finish_reason))
    if route == "chat":
        messages = [{"role": "user", "content": "hi"}]
        request = OllamaChatRequest(model="m", messages=messages, stream=stream)
        response = await serving.handle_chat(request, None)
    else:
        request = OllamaGenerateRequest(model="m", prompt="hi", stream=stream)
        response = await serving.handle_generate(request, None)
    if not stream:
        return response.done_reason
    lines = [json.loads(line) async for line in response.body_iterator]
    return lines[-1]["done_reason"]


class TestOllamaDoneReason(CustomTestCase):
    def test_done_reason_tells_a_cut_off_reply_from_a_finished_one(self):
        """Ollama clients read done_reason "length" as "the token limit cut this
        reply off", so it must not be reported as "stop"."""
        finish_reasons = {
            "length": {"type": "length", "length": 2},
            "stop": {"type": "stop", "matched": 0},
        }
        for expected, finish_reason in finish_reasons.items():
            for route in ("chat", "generate"):
                for stream in (False, True):
                    with self.subTest(expected=expected, route=route, stream=stream):
                        actual = asyncio.run(_done_reason(finish_reason, route, stream))
                        self.assertEqual(actual, expected)


if __name__ == "__main__":
    unittest.main()
