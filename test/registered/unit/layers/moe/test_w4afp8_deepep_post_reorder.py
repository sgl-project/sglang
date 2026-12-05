"""Regression test for W4AFP8 DeepEP-normal post-reorder scaling."""

import gc
import sys
import unittest
import weakref
from contextlib import ExitStack
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

# The function under test is a GPU implementation, but this test replaces every
# launched kernel and only verifies the host-side call contract.  Stub the
# extension symbols so importing the module remains valid on CPU CI runners.
_sgl_kernel_stub = ModuleType("sgl_kernel")
for _sym in (
    "cutlass_w4a8_moe_mm",
    "get_cutlass_w4a8_moe_mm_data",
    "silu_and_mul",
    "es_fp8_blockwise_scaled_grouped_mm",
    "es_sm100_mxfp8_blockscaled_grouped_mm",
    "es_sm100_mxfp8_blockscaled_grouped_quant",
    "fp8_blockwise_scaled_grouped_mm",
    "shuffle_rows",
):
    setattr(_sgl_kernel_stub, _sym, Mock())
# Loaded before the patch.dict stub below, which unloads every module first
# imported inside it while their torch inductor registrations stay.
import sglang.srt.layers.moe  # noqa: E402, F401

with patch.dict(sys.modules, {"sgl_kernel": _sgl_kernel_stub}):
    from sglang.srt.layers.moe import cutlass_moe
    from sglang.srt.layers.moe import cutlass_w4a8_moe as w4a8_moe


class _KernelLauncher:
    def __init__(self, fn):
        self.fn = fn

    def __getitem__(self, _grid):
        return self.fn


class TestW4AFP8DeepEPNormalPostReorder(CustomTestCase):
    def test_post_reorder_receives_neutral_routed_scale(self):
        """The local reduction is unscaled; DeepEP scales after rank combine."""

        num_tokens, hidden_size, intermediate_size = 2, 8, 4
        num_experts, topk = 2, 2
        topk_ids = torch.tensor([[0, 1], [1, 0]], dtype=torch.int64)
        topk_weights = torch.full((num_tokens, topk), 0.5, dtype=torch.float32)
        src2dst = torch.arange(num_tokens * topk, dtype=torch.int64)

        def fake_post_reorder(
            _down_output,
            output,
            _src2dst,
            _topk_ids,
            _topk_weights,
            _topk,
            _hidden_size,
            routed_scaling_factor,
            *,
            BLOCK_SIZE,
        ):
            self.assertEqual(routed_scaling_factor, 1.0)
            self.assertEqual(BLOCK_SIZE, 512)
            output.zero_()

        noop_launcher = _KernelLauncher(lambda *args, **kwargs: None)
        post_reorder_launcher = _KernelLauncher(fake_post_reorder)
        preprocess_result = (
            torch.arange(num_tokens * topk),
            src2dst,
            torch.empty(0),
        )

        strides = torch.zeros((num_experts, 3), dtype=torch.int64)
        expert_offsets = torch.zeros(num_experts + 1, dtype=torch.int32)
        problem_sizes = torch.zeros((num_experts, 3), dtype=torch.int32)
        layer = SimpleNamespace(
            w13_weight=torch.zeros(
                (num_experts, intermediate_size * 2, hidden_size // 2),
                dtype=torch.int8,
            ),
            w2_weight=torch.zeros(
                (num_experts, hidden_size, intermediate_size // 2),
                dtype=torch.int8,
            ),
            w13_weight_scale_inv=torch.ones((num_experts, 1, 1)),
            w2_weight_scale_inv=torch.ones((num_experts, 1, 1)),
            w13_input_scale=torch.ones(1),
            w2_input_scale=torch.ones(1),
        )

        with (
            patch.object(
                w4a8_moe,
                "deepep_run_moe_deep_preprocess",
                return_value=preprocess_result,
            ),
            patch.object(w4a8_moe, "deepep_permute_triton_kernel", noop_launcher),
            patch.object(
                w4a8_moe,
                "deepep_post_reorder_triton_kernel",
                post_reorder_launcher,
            ),
            patch.object(
                w4a8_moe,
                "get_cutlass_w4a8_moe_mm_data",
                new=lambda *args, **kwargs: None,
                create=True,
            ),
            patch.object(
                w4a8_moe,
                "cutlass_w4a8_moe_mm",
                new=lambda *args, **kwargs: None,
                create=True,
            ),
            patch.object(
                w4a8_moe,
                "per_tensor_quant_fp8",
                new=lambda *args, **kwargs: None,
            ),
            patch.object(w4a8_moe, "silu_and_mul", new=lambda *args, **kwargs: None),
        ):
            output = w4a8_moe.cutlass_w4a8_moe_deepep_normal(
                torch.ones((num_tokens, hidden_size), dtype=torch.bfloat16),
                layer.w13_weight,
                layer.w2_weight,
                layer.w13_weight_scale_inv,
                layer.w2_weight_scale_inv,
                topk_weights,
                topk_ids,
                strides,
                strides,
                strides,
                strides,
                strides,
                strides,
                strides,
                strides,
                expert_offsets,
                problem_sizes,
                problem_sizes,
                layer.w13_input_scale,
                layer.w2_input_scale,
            )

        self.assertEqual(output.shape, (num_tokens, hidden_size))
        self.assertEqual(output.dtype, torch.bfloat16)


class _MetaAllocTracker:
    """Tracks live and peak bytes of meta tensors allocated inside a call."""

    def __init__(self):
        self.live = 0
        self.peak = 0
        self._saved = {}
        self._depth = 0

    def _release(self, nbytes: int) -> None:
        self.live -= nbytes

    def _wrap(self, original):
        def wrapped(*args, **kwargs):
            outer = self._depth == 0
            self._depth += 1
            try:
                out = original(*args, **kwargs)
            finally:
                self._depth -= 1
            if outer and isinstance(out, torch.Tensor) and out.device.type == "meta":
                nbytes = out.numel() * out.element_size()
                self.live += nbytes
                self.peak = max(self.peak, self.live)
                weakref.finalize(out, self._release, nbytes)
            return out

        return wrapped

    def __enter__(self):
        for name in ("empty", "zeros", "empty_like"):
            self._saved[name] = getattr(torch, name)
            setattr(torch, name, self._wrap(self._saved[name]))
        return self

    def __exit__(self, *exc_info):
        for name, orig in self._saved.items():
            setattr(torch, name, orig)
        self._saved.clear()
        gc.collect()
        return False


class TestCutlassMoeBufferLifetime(CustomTestCase):
    M, TOPK, N, K, E = 8192, 8, 2048, 7168, 8

    def test_cutlass_fp8_and_w4a8_release_dead_intermediates(self):
        m, topk, n, k, e = self.M, self.TOPK, self.N, self.K, self.E
        gib = 1024**3
        noop = lambda *_a, **_kw: None

        def fake_quant(x, group_size=128):
            return (
                torch.empty_like(x, dtype=torch.float8_e4m3fn),
                torch.empty(
                    (x.shape[0], (x.shape[1] + group_size - 1) // group_size),
                    dtype=torch.float32,
                    device=x.device,
                ),
            )

        def fake_shuffle(q, scale, _a_map, rows):
            return (
                torch.empty((rows, q.shape[1]), dtype=q.dtype, device=q.device),
                torch.empty(
                    (rows, scale.shape[1]), dtype=scale.dtype, device=scale.device
                ),
            )

        fp8_args = {
            "a": torch.empty((m, k), device="meta", dtype=torch.bfloat16),
            "w1_q": torch.empty(
                (e, k, 2 * n), device="meta", dtype=torch.float8_e4m3fn
            ),
            "w2_q": torch.empty((e, n, k), device="meta", dtype=torch.float8_e4m3fn),
            "w1_scale": torch.empty(
                (e, k // 128, (2 * n) // 128), device="meta", dtype=torch.float32
            ),
            "w2_scale": torch.empty(
                (e, n // 128, k // 128), device="meta", dtype=torch.float32
            ),
            "topk_weights": torch.empty((m, topk), device="meta", dtype=torch.float32),
            "topk_ids": torch.empty((m, topk), device="meta", dtype=torch.int32),
            "a1_strides": torch.empty(e, device="meta", dtype=torch.int64),
            "c1_strides": torch.empty(e, device="meta", dtype=torch.int64),
            "a2_strides": torch.empty(e, device="meta", dtype=torch.int64),
            "c2_strides": torch.empty(e, device="meta", dtype=torch.int64),
            "workspace": torch.empty(90000, device="meta", dtype=torch.uint8),
            "a_ptrs": torch.empty(e, device="meta", dtype=torch.int64),
            "b_ptrs": torch.empty(e, device="meta", dtype=torch.int64),
            "out_ptrs": torch.empty(e, device="meta", dtype=torch.int64),
            "a_scales_ptrs": torch.empty(e, device="meta", dtype=torch.int64),
            "b_scales_ptrs": torch.empty(e, device="meta", dtype=torch.int64),
            "expert_offsets": torch.empty(e + 1, device="meta", dtype=torch.int32),
            "problem_sizes1": torch.empty((e, 3), device="meta", dtype=torch.int32),
            "problem_sizes2": torch.empty((e, 3), device="meta", dtype=torch.int32),
        }
        fp8_mod = ModuleType("sglang.kernels.ops.quantization.fp8_kernel")
        fp8_mod.sglang_per_token_group_quant_fp8 = fake_quant
        with ExitStack() as stack:
            for name, fn in (
                ("cutlass_prepare_moe_input", noop),
                ("shuffle_rows_with_scales", fake_shuffle),
                ("silu_and_mul", noop),
                ("shuffle_weighted_sum", noop),
                ("fp8_blockwise_scaled_grouped_mm", noop),
                (
                    "get_platform",
                    lambda: SimpleNamespace(is_sm90=False, is_sm100=False),
                ),
            ):
                stack.enter_context(patch.object(cutlass_moe, name, fn, create=True))
            stack.enter_context(patch.dict(sys.modules, {fp8_mod.__name__: fp8_mod}))
            with _MetaAllocTracker() as tracker:
                out = cutlass_moe.cutlass_fused_experts_fp8(**fp8_args)
        self.assertEqual(out.shape, (m, k))
        # Legacy peak held c1 + c2 + rep_a_q + intermediate + intermediate_q (~2.26 GiB).
        self.assertLess(tracker.peak / gib, 1.05)

        strides = torch.ones((e, 3), device="meta", dtype=torch.int64)
        w4a8_args = {
            "a": torch.empty((m, k), device="meta", dtype=torch.bfloat16),
            "w1_q": torch.empty((e, 2 * n, k // 2), device="meta", dtype=torch.int8),
            "w2_q": torch.empty((e, k, n // 2), device="meta", dtype=torch.int8),
            "w1_scale": torch.empty((e, 1, 1), device="meta", dtype=torch.float32),
            "w2_scale": torch.empty((e, 1, 1), device="meta", dtype=torch.float32),
            "topk_weights": torch.empty((m, topk), device="meta", dtype=torch.float32),
            "topk_ids": torch.empty((m, topk), device="meta", dtype=torch.int32),
            "a_strides1": strides,
            "b_strides1": strides,
            "c_strides1": strides,
            "a_strides2": strides,
            "b_strides2": strides,
            "c_strides2": strides,
            "s_strides13": strides,
            "s_strides2": strides,
            "expert_offsets": torch.empty(e + 1, device="meta", dtype=torch.int32),
            "problem_sizes1": torch.empty((e, 3), device="meta", dtype=torch.int32),
            "problem_sizes2": torch.empty((e, 3), device="meta", dtype=torch.int32),
            "a1_scale": torch.empty(1, device="meta", dtype=torch.float32),
            "a2_scale": torch.empty(1, device="meta", dtype=torch.float32),
            "routed_scaling_factor": 1.0,
        }
        with ExitStack() as stack:
            for name, fn in (
                ("cutlass_prepare_moe_input", noop),
                ("get_cutlass_w4a8_moe_mm_data", noop),
                ("pre_reorder_for_cutlass_moe", noop),
                ("post_reorder_for_cutlass_moe", noop),
                ("silu_mul_static_tensorwise_quant_for_cutlass_moe", noop),
                ("cutlass_w4a8_moe_mm", noop),
                (
                    "cutlass_w4_run_moe_ep_preproess",
                    lambda ids: torch.empty(
                        ids.numel(), device=ids.device, dtype=torch.int32
                    ),
                ),
            ):
                stack.enter_context(patch.object(w4a8_moe, name, fn, create=True))
            with _MetaAllocTracker() as tracker:
                out_w4a8 = w4a8_moe.cutlass_w4a8_moe(**w4a8_args)
        self.assertEqual(out_w4a8.shape, (m, k))
        # Legacy peak held gateup_input + c1 + c2 + intermediate_q (~2.05 GiB).
        self.assertLess(tracker.peak / gib, 1.05)


if __name__ == "__main__":
    unittest.main()
