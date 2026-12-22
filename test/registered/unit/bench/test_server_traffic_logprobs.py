"""Check the logprob options sent by server_traffic to OpenAI endpoints."""

import asyncio
import unittest

from aiohttp import web
from aiohttp.test_utils import TestServer

from sglang.benchmark.traffic_args import TrafficArgs
from sglang.benchmark.traffic_requests import (
    RequestFuncInput,
    async_request_openai_chat_completions,
    async_request_openai_completions,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestServerTrafficLogprobs(CustomTestCase):
    async def _send(self, chat, enabled, k, extra):
        body = {}

        async def handle(request):
            body.update(await request.json())
            choice = (
                {"message": {"role": "assistant", "content": "ok"}}
                if chat
                else {"text": "ok"}
            )
            return web.json_response({"choices": [choice]})

        app = web.Application()
        path = "/v1/chat/completions" if chat else "/v1/completions"
        app.router.add_post(path, handle)
        send = (
            async_request_openai_chat_completions
            if chat
            else async_request_openai_completions
        )
        async with TestServer(app) as server:
            result = await send(
                RequestFuncInput(
                    prompt="hello",
                    api_url=str(server.make_url(path)),
                    prompt_len=1,
                    output_len=1,
                    model="dummy",
                    lora_name="",
                    image_data=None,
                    extra_request_body=extra,
                    args=TrafficArgs(
                        disable_stream=True, return_logprob=enabled, top_logprobs_num=k
                    ),
                )
            )
            self.assertTrue(result.success, result.error)
        return {key: body[key] for key in ("logprobs", "top_logprobs") if key in body}

    def test_chat_logprobs(self):
        for enabled, k, extra, expected in [
            (False, 3, {}, {}),
            (True, 0, {}, {"logprobs": True}),
            (True, 3, {}, {"logprobs": True, "top_logprobs": 3}),
            (True, 3, {"logprobs": False}, {"logprobs": False}),
            (True, 3, {"top_logprobs": 1}, {"logprobs": True, "top_logprobs": 1}),
        ]:
            with self.subTest(enabled=enabled, k=k, extra=extra):
                actual = asyncio.run(self._send(True, enabled, k, extra))
                self.assertEqual(actual, expected)
                self.assertIs(actual.get("logprobs"), expected.get("logprobs"))

    def test_completion_logprobs(self):
        # Zero still requests the sampled token's log probability.
        for enabled, k, extra, expected in [
            (False, 3, {}, {}),
            (True, 0, {}, {"logprobs": 0}),
            (True, 3, {}, {"logprobs": 3}),
            (True, 3, {"logprobs": 1}, {"logprobs": 1}),
        ]:
            with self.subTest(enabled=enabled, k=k, extra=extra):
                actual = asyncio.run(self._send(False, enabled, k, extra))
                self.assertEqual(actual, expected)


if __name__ == "__main__":
    unittest.main()
