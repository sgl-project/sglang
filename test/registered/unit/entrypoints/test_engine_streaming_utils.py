import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.utils import async_stream_and_merge, stream_and_merge

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class TestEngineStreamingUtils(unittest.IsolatedAsyncioTestCase):
    async def test_repeated_text_in_both_streaming_modes(self):
        for incremental, chunks in ((True, ("ha", "ha")), (False, ("ha", "haha"))):
            with self.subTest(incremental=incremental):
                engine = SimpleNamespace(
                    server_args=SimpleNamespace(
                        incremental_streaming_output=incremental
                    ),
                    generate=Mock(return_value=iter({"text": text} for text in chunks)),
                    async_generate=AsyncMock(return_value=self.stream(chunks)),
                )
                self.assertEqual(stream_and_merge(engine, "prompt", {}), "haha")
                deltas = [
                    text async for text in async_stream_and_merge(engine, "prompt", {})
                ]
                self.assertEqual(deltas, ["ha", "ha"])

    @staticmethod
    async def stream(chunks):
        for text in chunks:
            yield {"text": text}


if __name__ == "__main__":
    unittest.main()
