"""Regression test for W4AFP8 DeepEP-normal post-reorder scaling."""

import gc
import sys
import unittest
import weakref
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
        self.live = self.peak = self._depth = 0
        self._saved = {}

    def _release(self, nbytes: int) -> None:
        self.live -= nbytes

    def _wrap(self, orig):
        def wrapped(*args, **kwargs):
            outer = self._depth == 0
            self._depth += 1
            try:
                out = orig(*args, **kwargs)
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

    def __exit__(self, *_exc):
        for name, orig in self._saved.items():
            setattr(torch, name, orig)
        gc.collect()
        return False


class TestCutlassMoeBufferLifetime(CustomTestCase):
    def test_cutlass_fp8_and_w4a8_release_dead_intermediates(self):
        m, topk, n, k, e = 8192, 8, 2048, 7168, 8
        gib = 1024**3
        noop = lambda *_a, **_kw: None
        meta = lambda shape, dtype: torch.empty(shape, device="meta", dtype=dtype)

        def fake_quant(x, group_size=128):
            return (
                torch.empty_like(x, dtype=torch.float8_e4m3fn),
                meta(
                    (x.shape[0], (x.shape[1] + group_size - 1) // group_size),
                    torch.float32,
                ),
            )

        def fake_shuffle(q, scale, _a_map, rows):
            return (
                meta((rows, q.shape[1]), q.dtype),
                meta((rows, scale.shape[1]), scale.dtype),
            )

        a = meta((m, k), torch.bfloat16)
        topk_w, topk_i = meta((m, topk), torch.float32), meta((m, topk), torch.int32)
        offsets, ps, vec = (
            meta((e + 1,), torch.int32),
            meta((e, 3), torch.int32),
            meta((e,), torch.int64),
        )
        fp8_inputs = (
            a,
            meta((e, k, 2 * n), torch.float8_e4m3fn),
            meta((e, n, k), torch.float8_e4m3fn),
            meta((e, k // 128, (2 * n) // 128), torch.float32),
            meta((e, n // 128, k // 128), torch.float32),
            topk_w,
            topk_i,
            *([vec] * 4),
            meta((90000,), torch.uint8),
            *([vec] * 5),
            offsets,
            ps,
            ps,
        )
        fp8_mod = ModuleType("sglang.kernels.ops.quantization.fp8_kernel")
        fp8_mod.sglang_per_token_group_quant_fp8 = fake_quant
        with (
            patch.multiple(
                cutlass_moe,
                create=True,
                cutlass_prepare_moe_input=noop,
                shuffle_rows_with_scales=fake_shuffle,
                silu_and_mul=noop,
                shuffle_weighted_sum=noop,
                fp8_blockwise_scaled_grouped_mm=noop,
                get_platform=lambda: SimpleNamespace(is_sm90=False, is_sm100=False),
            ),
            patch.dict(sys.modules, {fp8_mod.__name__: fp8_mod}),
            _MetaAllocTracker() as tracker,
        ):
            out = cutlass_moe.cutlass_fused_experts_fp8(*fp8_inputs)
        self.assertEqual(out.shape, (m, k))
        # Legacy peak held c1 + c2 + rep_a_q + intermediate + intermediate_q (~2.26 GiB).
        self.assertLess(tracker.peak / gib, 1.05)

        strides = meta((e, 3), torch.int64)
        w_scale, a_scale = meta((e, 1, 1), torch.float32), meta((1,), torch.float32)
        w4a8_inputs = (
            a,
            meta((e, 2 * n, k // 2), torch.int8),
            meta((e, k, n // 2), torch.int8),
            w_scale,
            w_scale,
            topk_w,
            topk_i,
            *([strides] * 8),
            offsets,
            ps,
            ps,
            a_scale,
            a_scale,
        )
        with (
            patch.multiple(
                w4a8_moe,
                create=True,
                cutlass_prepare_moe_input=noop,
                get_cutlass_w4a8_moe_mm_data=noop,
                pre_reorder_for_cutlass_moe=noop,
                post_reorder_for_cutlass_moe=noop,
                silu_mul_static_tensorwise_quant_for_cutlass_moe=noop,
                cutlass_w4a8_moe_mm=noop,
                cutlass_w4_run_moe_ep_preproess=lambda ids: meta(
                    (ids.numel(),), torch.int32
                ),
            ),
            _MetaAllocTracker() as tracker,
        ):
            out_w4a8 = w4a8_moe.cutlass_w4a8_moe(*w4a8_inputs)
        self.assertEqual(out_w4a8.shape, (m, k))
        # Legacy peak held gateup_input + c1 + c2 + intermediate_q (~2.05 GiB).
        self.assertLess(tracker.peak / gib, 1.05)


if __name__ == "__main__":
    unittest.main()
