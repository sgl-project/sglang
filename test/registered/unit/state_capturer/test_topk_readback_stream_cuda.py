"""BaseTopkCapturer.get_topk on a CUDA req_to_token table: the readback issued
on its own stream returns the rows a read on the current stream returns, with
work in flight on the current stream."""

import unittest
import unittest.mock
from types import SimpleNamespace

import torch

from sglang.srt.managers.utils import allocate_distinct_stream
from sglang.srt.state_capturer.base import BaseTopkCapturer
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=10, stage="base-b", runner_config="1-gpu-small")

NUM_TOKENS, NUM_LAYERS, TOPK = 1 << 16, 4, 8
ROW_WIDTH = 4096


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class TestGetTopkReadbackStreamCuda(CustomTestCase):
    def setUp(self):
        generator = torch.Generator().manual_seed(0)
        self.table = torch.randint(
            0, NUM_TOKENS, (64, ROW_WIDTH), dtype=torch.int32, generator=generator
        )
        self.pool = SimpleNamespace(req_to_token=self.table.cuda())
        self.cap = object.__new__(BaseTopkCapturer)
        self.cap.host_cache = SimpleNamespace(
            buffer=torch.randint(
                0,
                256,
                (NUM_TOKENS, NUM_LAYERS, TOPK),
                dtype=torch.int32,
                generator=generator,
            )
        )
        torch.cuda.synchronize()

    def _queue_work(self):
        busy = torch.randn(4096, 4096, device="cuda")
        for _ in range(4):
            busy = busy @ busy
        return busy

    def test_rows_equal_the_current_stream_read(self):
        current = torch.cuda.current_stream()
        stream = allocate_distinct_stream(torch.cuda, (current,))
        for row, start_len, seqlen in (
            (0, 0, ROW_WIDTH),
            (17, 100, 102),
            (63, 4000, ROW_WIDTH),
            (5, 9, 9),
        ):
            with self.subTest(row=row, start_len=start_len, seqlen=seqlen):
                kwargs = dict(
                    req_pool_idx=row,
                    seqlen=seqlen,
                    req_to_token_pool=self.pool,
                    start_len=start_len,
                )
                self.cap.readback_stream = None
                expected = self.cap.get_topk(**kwargs)
                start = min(start_len, seqlen - 1)
                host_rows = self.table[row, start : seqlen - 1].long()
                self.assertTrue(
                    torch.equal(expected, self.cap.host_cache.buffer[host_rows])
                )

                self.cap.readback_stream = stream
                busy = self._queue_work()
                got = self.cap.get_topk(**kwargs)
                self.assertFalse(got.is_cuda)
                self.assertTrue(torch.equal(got, expected))
                del busy

    def test_indices_are_copied_under_the_readback_stream(self):
        stream = allocate_distinct_stream(torch.cuda, (torch.cuda.current_stream(),))
        self.cap.readback_stream = stream
        seen = []
        original_cpu = torch.Tensor.cpu

        def recording_cpu(tensor, *args, **kwargs):
            seen.append(torch.cuda.current_stream().cuda_stream)
            return original_cpu(tensor, *args, **kwargs)

        with unittest.mock.patch.object(torch.Tensor, "cpu", recording_cpu):
            self.cap._read_indices_to_host(self.pool.req_to_token[3][10:20])
        self.assertEqual(seen, [stream.cuda_stream])
        self.assertNotEqual(torch.cuda.current_stream().cuda_stream, stream.cuda_stream)


if __name__ == "__main__":
    unittest.main()
