"""Regression tests for DSV4 prefill plan pinned-buffer lifetime.

The CPU-input prefill planners (`CompressorPrefillPlan.generate`,
`generate_online`) write plans into a PyTorch pinned host
tensor and launch a raw ``cudaMemcpyAsync(H2D)`` inside TVM-FFI C++ without
registering a caching-host-allocator event. Dropping the returned plan while
the CUDA stream is still busy must NOT allow PyTorch's caching host allocator
to recycle and overwrite that pinned block before the H2D copy completes.
"""

from __future__ import annotations

import unittest

import torch

from sglang.kernels.ops.attention.dsv4 import CompressorPrefillPlan
from sglang.kernels.ops.attention.dsv4.compress import _PIN_PENDING, _retain_pin_buffer
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.kernels.deepseek_v4.common import (
    make_legacy_context,
    make_paged_context,
    to_seq_extend,
)
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=20, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=20, stage="base-a-jit-kernel-unit", runner_config="amd")

# Four calls with identical num_q_tokens (= 8192) hit the same caching host
# allocator size class (256 KiB for 8192 * 24 B) while carrying distinct plans.
_PREFILL_CALLS = [
    [(8192, 8192)],
    [(12288, 4096), (12288, 4096)],
    [(16384, 8192)],
    [(24576, 8192)],
]


def _stall_stream() -> None:
    """Keep the current CUDA stream busy long enough for host calls to queue."""
    if hasattr(torch.cuda, "_sleep"):
        torch.cuda._sleep(300_000_000)
    else:
        a = torch.empty((2048, 2048), dtype=torch.float16, device="cuda")
        for _ in range(16):
            a = a @ a


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class TestCompressPrefillPlanPinLifetime(CustomTestCase):
    def _assert_plan1_intact(
        self,
        make_plan,
        *,
        compress_ratio: int,
        pin_bytes: int,
    ) -> None:
        # Warm up JIT compilation before holding the stream.
        warm_seq, warm_ext, warm_q = to_seq_extend(_PREFILL_CALLS[0])
        warm = make_plan(warm_seq, warm_ext, warm_q)
        del warm
        torch.cuda.synchronize()

        _stall_stream()
        ptrs: list[int] = []

        seq1, ext1, num_q1 = to_seq_extend(_PREFILL_CALLS[0])
        plan1 = make_plan(seq1, ext1, num_q1)
        plan1_c = plan1.plan_c
        ptrs.append(plan1.pin_buffer.data_ptr())
        # Simulate attn_backend.forward_metadata being overwritten by the next
        # microbatch while the stream has not executed plan1's H2D copy yet.
        del plan1

        # Simulate a concurrent same-size pinned allocation (e.g. HiCache
        # prefetch I/O allocating a zeroed pinned page in the same 256 KiB
        # size class) trying to overwrite the freed block.
        competing = torch.zeros(pin_bytes, dtype=torch.uint8, pin_memory=True)
        self.assertNotEqual(
            competing.data_ptr(),
            ptrs[0],
            "Competing pinned allocation reused an in-flight plan pin_buffer",
        )
        del competing

        for pairs in _PREFILL_CALLS[1:]:
            seq_lens, extend_lens, num_q = to_seq_extend(pairs)
            plan = make_plan(seq_lens, extend_lens, num_q)
            ptrs.append(plan.pin_buffer.data_ptr())
            del plan

        self.assertEqual(
            len(set(ptrs)),
            len(_PREFILL_CALLS),
            f"pin_buffer addresses reused while H2D copies were still queued: {ptrs}",
        )

        torch.cuda.synchronize()
        seq = plan1_c[:, :4].reshape(-1).view(torch.int32)
        expected = torch.arange(
            compress_ratio,
            8192 + 1,
            compress_ratio,
            dtype=torch.int32,
            device="cuda",
        )
        torch.testing.assert_close(seq, expected)

    def test_paged_and_req_ring_pin_buffer_not_reused_in_flight(self):
        dev = torch.device("cuda")
        dummy_r2t = torch.zeros((1, 1), dtype=torch.int32, device=dev)
        dummy_f2s = torch.zeros((1,), dtype=torch.int64, device=dev)
        for cr in (4, 128):
            paged = make_paged_context(
                bs=2,
                compress_ratio=cr,
                num_swa_pages_per_req=96,
                max_tokens_per_req=24576,
            )
            legacy = make_legacy_context(bs=2, compress_ratio=cr)

            def _make_paged(s, e, nq, _ctx=paged):
                return CompressorPrefillPlan.generate(
                    compress_ratio=_ctx.compress_ratio,
                    req_pool_indices=_ctx.req_pool_indices[: len(s)],
                    seq_lens=s,
                    extend_lens=e,
                    req_to_token=_ctx.req_to_token,
                    full_to_state=_ctx.full_to_swa,
                    swa_page_size=_ctx.swa_page_size,
                    ring_size=_ctx.ring_size,
                    num_q_tokens=nq,
                )

            def _make_req_ring(s, e, nq, _ctx=legacy, _r2t=dummy_r2t, _f2s=dummy_f2s):
                return CompressorPrefillPlan.generate(
                    compress_ratio=_ctx.compress_ratio,
                    req_pool_indices=_ctx.req_pool_indices[: len(s)],
                    seq_lens=s,
                    extend_lens=e,
                    req_to_token=_r2t,
                    full_to_state=_f2s,
                    swa_page_size=_ctx.ring_size,
                    ring_size=_ctx.ring_size,
                    num_q_tokens=nq,
                    use_req_ring=_ctx.compress_ratio == 4,
                )

            for name, make_plan in (
                ("paged", _make_paged),
                ("req_ring", _make_req_ring),
            ):
                with self.subTest(planner=name, compress_ratio=cr):
                    self._assert_plan1_intact(
                        make_plan,
                        compress_ratio=cr,
                        pin_bytes=8192 * 24,
                    )

    def test_online_c128_pin_buffer_not_reused_in_flight(self):
        paged = make_paged_context(
            bs=2,
            compress_ratio=128,
            num_swa_pages_per_req=96,
            max_tokens_per_req=24576,
        )

        def _make_online(s, e, nq):
            return CompressorPrefillPlan.generate_online(
                seq_lens=s,
                extend_lens=e,
                req_pool_indices=paged.req_pool_indices[: len(s)],
                req_to_token=paged.req_to_token,
                num_q_tokens=nq,
            )

        self._assert_plan1_intact(
            _make_online,
            compress_ratio=128,
            pin_bytes=2 * 8192 * 16,
        )

    def test_retain_pin_buffer_drains_temporary_stream_after_completion(self):
        dev = torch.device("cuda", torch.cuda.current_device())
        tmp_stream = torch.cuda.Stream(device=dev)
        tmp_key = (dev.index, int(tmp_stream.cuda_stream))

        buf_tmp = torch.empty(1024, dtype=torch.uint8, pin_memory=True)
        with torch.cuda.stream(tmp_stream):
            _retain_pin_buffer(buf_tmp, dev)
        self.assertIn(tmp_key, _PIN_PENDING)

        tmp_stream.synchronize()

        # A subsequent call on the default stream should drain and remove the
        # completed temporary stream entry.
        buf_default = torch.empty(1024, dtype=torch.uint8, pin_memory=True)
        _retain_pin_buffer(buf_default, dev)
        self.assertNotIn(tmp_key, _PIN_PENDING)

        # Empty or CPU tensors are no-ops.
        before = sum(len(q) for q in _PIN_PENDING.values())
        _retain_pin_buffer(torch.empty(0, dtype=torch.uint8), dev)
        _retain_pin_buffer(torch.empty(64, dtype=torch.uint8), torch.device("cpu"))
        after = sum(len(q) for q in _PIN_PENDING.values())
        self.assertEqual(before, after)


if __name__ == "__main__":
    unittest.main()
