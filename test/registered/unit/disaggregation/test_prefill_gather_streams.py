"""KV packing must upload metadata on the worker stream and reuse static tables."""

import unittest
from contextlib import contextmanager
from unittest.mock import patch

import numpy as np
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from sglang.srt.disaggregation.common import staging_buffer as staging
from sglang.srt.disaggregation.mooncake import tp_up_gather
from sglang.srt.disaggregation.mooncake.draft_head_packer import (
    DraftEntryJob,
    DraftHeadPacker,
)
from sglang.srt.disaggregation.nixl.packed import PackedKVSender
from sglang.srt.runtime_context import get_context
from sglang.srt.utils.device import is_pin_memory_available
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=12, stage="base-b", runner_config="1-gpu-small")

PAGE_SIZE = 4
HEAD_BYTES = 16


class _Uploads(TorchDispatchMode):
    """Observe real H2D copies, including nonblocking copies invisible to sync debug."""

    def __init__(self):
        super().__init__()
        self.copies = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func == torch.ops.aten._to_copy.default:
            src = args[0]
            dst = kwargs.get("device")
            if src.is_cpu and dst and dst.type == "cuda":
                self.copies.append(
                    (
                        tuple(src.tolist()),
                        torch.cuda.current_stream(dst),
                        src.is_pinned(),
                        kwargs.get("non_blocking", False),
                    )
                )
        return func(*args, **kwargs)


@contextmanager
def _check_sync(stream):
    # The transport must see completed bytes. Allow the worker's explicit
    # handoff wait, keeping sync debug active for all the work leading to it.
    wait = stream.synchronize
    previous = torch.cuda.get_sync_debug_mode()

    def handoff():
        torch.cuda.set_sync_debug_mode("default")
        try:
            wait()
        finally:
            torch.cuda.set_sync_debug_mode("error")

    with patch.object(stream, "synchronize", handoff):
        torch.cuda.set_sync_debug_mode("error")
        try:
            yield
        finally:
            torch.cuda.set_sync_debug_mode(previous)


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA streams")
class TestPrefillGatherStreams(CustomTestCase):
    def setUp(self):
        super().setUp()
        # K and V pools, each with two heads. Send only the second head.
        self.host = np.random.default_rng(0).integers(
            256, size=(2, 8, PAGE_SIZE, 2, HEAD_BYTES), dtype=np.uint8
        )
        self.pools = [
            torch.from_numpy(pool).cuda().view(-1, 2, HEAD_BYTES) for pool in self.host
        ]
        self.gpu = torch.cuda.current_device()
        torch.cuda.synchronize()

    def _check(self, stream, output, gather, *, uses_table):
        self.assertNotEqual(stream, torch.cuda.default_stream())
        # Warm up JIT and the allocator with a different pointer key. The
        # measured pair must upload a new table once, then only new pages.
        gather(self.pools[::-1], np.array([0, 1, 2], dtype=np.int32))
        pinned = is_pin_memory_available(output.device)
        for cold, pages in ((True, [5, 1, 6]), (False, [3, 7, 0])):
            with self.subTest(cold=cold):
                indices = np.array(pages, dtype=np.int32)
                with _check_sync(stream), _Uploads() as trace:
                    gather(self.pools, indices)

                expected = self.host[:, indices, :, 1:, :].reshape(-1)
                np.testing.assert_array_equal(output[: expected.size].cpu(), expected)
                uploads = [tuple(pages)]
                if cold and uses_table:
                    uploads.append(tuple(pool.data_ptr() for pool in self.pools))
                self.assertCountEqual(
                    trace.copies, [(data, stream, pinned, True) for data in uploads]
                )

    def test_staging(self):
        for fn in (staging._gather_all_layers_torch, staging._gather_all_layers_triton):
            with self.subTest(fn=fn.__name__):
                buf = staging.StagingBuffer(self.host.nbytes, "cuda", self.gpu)
                self._check(
                    buf.get_gather_stream(),
                    buf.buffer,
                    lambda pools, pages: fn(
                        pools[:1], pools[1:], pages, buf, 1, 1, PAGE_SIZE
                    ),
                    uses_table=fn is staging._gather_all_layers_triton,
                )

    def test_nixl_packed(self):
        with get_context().override_server_args(device="cuda"):
            sender = PackedKVSender(
                transport=None,
                layout="gather",
                gpu_id=self.gpu,
                size_bytes=self.host.nbytes,
                register_memory=lambda ptr, size: ptr,
            )

        def gather(pools, pages):
            sender._gather(
                src_ptrs=[t.data_ptr() for t in pools],
                pages=pages,
                page_size=PAGE_SIZE,
                src_token_bytes=2 * HEAD_BYTES,
                dst_token_bytes=HEAD_BYTES,
                head_offset_bytes=HEAD_BYTES,
            )

        buf = sender.buffer
        self._check(buf.get_gather_stream(), buf.buffer, gather, uses_table=True)

    def test_tp_up_gather(self):
        buf = staging.StagingBuffer(self.host.nbytes, "cuda", self.gpu)

        def gather(pools, pages):
            tp_up_gather._gather(
                buf,
                src_ptrs=[t.data_ptr() for t in pools],
                src_items=pages,
                tokens_per_item=PAGE_SIZE,
                src_token_bytes=2 * HEAD_BYTES,
                head_offset_bytes=HEAD_BYTES,
                token_bytes=HEAD_BYTES,
            )

        self._check(buf.get_gather_stream(), buf.buffer, gather, uses_table=True)

    def test_draft_head_packer(self):
        packer = DraftHeadPacker(
            tensors=self.pools,
            page_size=PAGE_SIZE,
            window_pages=3,
            register=lambda regions: [ptr for ptr, size in regions],
        )
        buf = packer._free.get_nowait()
        jobs = [DraftEntryJob(i, i, 1, 1) for i in range(2)]

        def gather(_, pages):
            packer._pack(buffer=buf, src_pages=pages, dst_pages=pages, jobs=jobs)

        self._check(buf.stream, buf.data, gather, uses_table=False)


if __name__ == "__main__":
    unittest.main()
