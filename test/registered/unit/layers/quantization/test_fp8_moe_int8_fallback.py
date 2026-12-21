"""Tests for the block-wise FP8 -> block-wise INT8 MoE fallback on pre-SM89 GPUs."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=6, suite="base-a-test-cpu")

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.moe.moe_runner.triton_utils import (
    fused_moe_triton_config as moe_config,
)
from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe_triton_config import (
    get_default_config,
)
from sglang.srt.layers.moe.utils import MoeRunnerBackend
from sglang.srt.layers.quantization import fp8 as fp8_quant
from sglang.srt.layers.quantization.fp8 import (
    Fp8Config,
    Fp8MoEMethod,
    requant_block_fp8_to_int8,
)
from sglang.test.test_utils import CustomTestCase

BLOCK = [128, 128]


class _NoA2A:
    def is_none(self):
        return True

    def is_deepep(self):
        return False

    def is_mooncake(self):
        return False

    def is_nixl(self):
        return False

    def supports_aiter(self):
        return False


def _make_block_fp8(shape, block=BLOCK, seed=0, block_multipliers=None):
    """Build a block-wise FP8 tensor and its fp32 scales, plus the fp32 reference."""
    e, n, k = shape
    bn, bk = block
    gen = torch.Generator().manual_seed(seed)
    x = torch.randn(shape, generator=gen, dtype=torch.float32) * 0.5
    if block_multipliers is not None:
        mult = torch.tensor(block_multipliers, dtype=torch.float32).reshape(
            e, n // bn, 1, k // bk, 1
        )
        x = x.view(e, n // bn, bn, k // bk, bk) * mult
        x = x.reshape(shape)
    blocks = x.view(e, n // bn, bn, k // bk, bk)
    amax = blocks.abs().amax(dim=(2, 4))
    scale = (amax / 448.0).clamp_min(torch.finfo(torch.float32).tiny)
    scale_expanded = scale.repeat_interleave(bn, 1).repeat_interleave(bk, 2)
    weight = (x / scale_expanded).to(torch.float8_e4m3fn).contiguous()
    return weight, scale.contiguous(), x


def _make_method(
    *,
    weight_block_size=BLOCK,
    backend=MoeRunnerBackend.AUTO,
    capability=(8, 0),
    cutlass_supported=False,
    use_mxfp8=False,
    is_fp4_experts=False,
    resolved_backend=None,
):
    cfg = Fp8Config(
        is_checkpoint_fp8_serialized=True,
        weight_block_size=weight_block_size,
        use_mxfp8=use_mxfp8,
        is_fp4_experts=is_fp4_experts,
    )
    with (
        patch.object(fp8_quant, "_is_cuda", True),
        patch.object(fp8_quant, "cutlass_fp8_supported", return_value=cutlass_supported),
        patch.object(fp8_quant, "get_device_capability", return_value=capability),
        patch.object(fp8_quant, "get_moe_runner_backend", return_value=backend),
        patch.object(fp8_quant, "get_moe_a2a_backend", return_value=_NoA2A()),
    ):
        if resolved_backend is not None:
            with patch.object(
                Fp8MoEMethod,
                "_resolve_moe_runner_backend",
                return_value=resolved_backend,
            ):
                return Fp8MoEMethod(cfg)
        return Fp8MoEMethod(cfg)


class TestRequantBlockFp8ToInt8(CustomTestCase):
    def test_requant_in_place_and_within_quantization_bound(self):
        weight, scale, x_ref = _make_block_fp8(
            (2, 256, 256),
            seed=1,
            block_multipliers=[0.1, 0.5, 1.0, 2.0, 10.0, 0.5, 0.2, 4.0],
        )
        fp8_dequant = weight.float() * scale.repeat_interleave(128, 1).repeat_interleave(
            128, 2
        )
        ptr_before = weight.data_ptr()

        new_scale = requant_block_fp8_to_int8(weight, scale, BLOCK)

        self.assertEqual(weight.data_ptr(), ptr_before)
        self.assertEqual(new_scale.shape, scale.shape)
        self.assertEqual(new_scale.dtype, torch.float32)
        self.assertTrue(torch.isfinite(new_scale).all())
        self.assertTrue((new_scale > 0).all())

        q = weight.view(torch.int8)
        self.assertTrue((q >= -127).all() and (q <= 127).all())
        dequant = q.float() * new_scale.repeat_interleave(
            128, 1
        ).repeat_interleave(128, 2)

        # Each INT8 block's max error vs the FP8-dequantized reference is bounded
        # by half a quantization step (scale / 2); allow one step for safety.
        block_amax = dequant.view(2, 2, 128, 2, 128).abs().amax(dim=(2, 4))
        bound = block_amax.repeat_interleave(128, 1).repeat_interleave(128, 2) / 127.0
        self.assertTrue(
            ((dequant - fp8_dequant).abs() <= bound * 1.01).all(),
            "requant error exceeded one INT8 block step",
        )
        # And the requantized result must stay close to the original fp32 tensor.
        rel_err = (dequant - x_ref).abs().max() / x_ref.abs().max()
        self.assertLess(rel_err.item(), 0.05)

    def test_zero_and_large_blocks_are_handled(self):
        weight, scale, _ = _make_block_fp8((1, 256, 256), seed=2)
        weight[0, :128, :128] = 0
        scale[0, 0, 0] = 1.0
        new_scale = requant_block_fp8_to_int8(weight, scale, BLOCK)
        q = weight.view(torch.int8)
        self.assertTrue((q[0, :128, :128] == 0).all())
        self.assertTrue(torch.isfinite(new_scale).all())
        self.assertTrue((new_scale > 0).all())

    def test_rejects_bad_shape_scale_and_dtype(self):
        weight, scale, _ = _make_block_fp8((1, 256, 256), seed=3)
        with self.assertRaises(AssertionError):
            requant_block_fp8_to_int8(weight[:, :192, :], scale[:, :2, :], BLOCK)
        with self.assertRaises(AssertionError):
            requant_block_fp8_to_int8(weight, scale[:, :1, :], BLOCK)
        with self.assertRaises(AssertionError):
            requant_block_fp8_to_int8(weight, scale.half(), BLOCK)

    @unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
    def test_cuda_matches_cpu(self):
        weight_cpu, scale_cpu, _ = _make_block_fp8((2, 256, 256), seed=4)
        weight_gpu = weight_cpu.cuda()
        scale_gpu = scale_cpu.cuda()
        new_scale_cpu = requant_block_fp8_to_int8(weight_cpu, scale_cpu, BLOCK)
        new_scale_gpu = requant_block_fp8_to_int8(weight_gpu, scale_gpu, BLOCK)
        self.assertTrue(
            torch.equal(weight_cpu.view(torch.int8), weight_gpu.view(torch.int8).cpu())
        )
        torch.testing.assert_close(new_scale_gpu.cpu(), new_scale_cpu, rtol=0, atol=0)


class TestFp8MoEInt8FallbackMethod(CustomTestCase):
    def _layer(self):
        w13, s13, _ = _make_block_fp8((2, 256, 256), seed=5)
        w2, s2, _ = _make_block_fp8((2, 256, 128), seed=6)
        return SimpleNamespace(
            w13_weight=torch.nn.Parameter(w13, requires_grad=False),
            w2_weight=torch.nn.Parameter(w2, requires_grad=False),
            w13_weight_scale_inv=torch.nn.Parameter(s13, requires_grad=False),
            w2_weight_scale_inv=torch.nn.Parameter(s2, requires_grad=False),
        )

    def _method(self):
        method = Fp8MoEMethod.__new__(Fp8MoEMethod)
        method.weight_block_size = BLOCK
        method.w2_weight_block_size = None
        method.int8_block_fallback = True
        return method

    def test_requantizes_w13_and_w2_in_place(self):
        method = self._method()
        layer = self._layer()
        ptrs = {
            name: getattr(layer, name).data_ptr() for name in ("w13_weight", "w2_weight")
        }
        shapes = {
            name: tuple(getattr(layer, name).shape)
            for name in ("w13_weight", "w2_weight", "w13_weight_scale_inv")
        }
        method._requant_experts_fp8_to_int8(layer)
        # Weight buffers are reused in place; scales are replaced by new fp32 tensors.
        for name, ptr in ptrs.items():
            self.assertEqual(getattr(layer, name).data_ptr(), ptr)
        for name in ("w13_weight", "w2_weight"):
            self.assertEqual(getattr(layer, name).dtype, torch.int8)
        for name in ("w13_weight_scale_inv", "w2_weight_scale_inv"):
            self.assertEqual(getattr(layer, name).dtype, torch.float32)
            self.assertFalse(getattr(layer, name).format_ue8m0)
        for name, shape in shapes.items():
            self.assertEqual(tuple(getattr(layer, name).shape), shape)
        # Running it again must fail rather than re-requantizing INT8 as FP8.
        with self.assertRaises(ValueError):
            method._requant_experts_fp8_to_int8(layer)

    def test_rejects_mismatched_w2_block_size(self):
        method = self._method()
        method.w2_weight_block_size = [64, 128]
        with self.assertRaises(ValueError):
            method._requant_experts_fp8_to_int8(self._layer())

    def test_rejects_non_fp8_weight(self):
        method = self._method()
        layer = self._layer()
        layer.w13_weight = torch.nn.Parameter(
            torch.zeros((2, 256, 256), dtype=torch.bfloat16), requires_grad=False
        )
        with self.assertRaises(ValueError):
            method._requant_experts_fp8_to_int8(layer)

    def test_process_weights_dispatches_to_requant(self):
        method = self._method()
        seen = []
        method._requant_experts_fp8_to_int8 = lambda layer: seen.append(layer)
        layer = SimpleNamespace()
        method.process_weights_after_loading_block_quant(layer)
        self.assertEqual(seen, [layer])

    def test_fallback_flag_selection(self):
        # auto on base main resolves to Triton -> fallback active on SM80 block 128
        self.assertTrue(_make_method().int8_block_fallback)
        # explicit Triton also resolves to Triton -> active
        self.assertTrue(
            _make_method(backend=MoeRunnerBackend.TRITON).int8_block_fallback
        )
        # if auto resolves to another runner (e.g. Marlin W8A16 from #57721),
        # leave the weights in FP8 for that runner
        self.assertFalse(
            _make_method(resolved_backend=MoeRunnerBackend.MARLIN).int8_block_fallback
        )
        # an inherited explicit Marlin backend that is remapped to Triton keeps
        # the existing FP8 W8A8 path (test_fp8_moe_runner_ownership contract)
        self.assertFalse(
            _make_method(backend=MoeRunnerBackend.MARLIN).int8_block_fallback
        )
        # native FP8 GPUs, non-block checkpoints and other block sizes are untouched
        self.assertFalse(
            _make_method(cutlass_supported=True).int8_block_fallback
        )
        self.assertFalse(
            _make_method(weight_block_size=None).int8_block_fallback
        )
        self.assertFalse(
            _make_method(weight_block_size=[64, 64]).int8_block_fallback
        )
        self.assertFalse(
            _make_method(use_mxfp8=True, weight_block_size=[1, 32]).int8_block_fallback
        )
        self.assertFalse(
            _make_method(is_fp4_experts=True).int8_block_fallback
        )

    def test_triton_quant_info_switches_fp8_to_int8(self):
        layer = self._layer()
        layer.w13_input_scale = None
        layer.w2_input_scale = None
        method = self._method()
        method.block_quant = True
        method.use_mxfp8 = False
        info = method.get_triton_quant_info(layer)
        self.assertTrue(info.use_int8_w8a8)
        self.assertFalse(info.use_fp8_w8a8)

        method.int8_block_fallback = False
        info = method.get_triton_quant_info(layer)
        self.assertFalse(info.use_int8_w8a8)
        self.assertTrue(info.use_fp8_w8a8)


class TestInt8DefaultConfig(CustomTestCase):
    def test_small_and_large_m_configs(self):
        fake_exec = SimpleNamespace(
            deterministic=SimpleNamespace(enable_deterministic_inference=False)
        )
        with patch.object(moe_config, "get_exec", return_value=fake_exec):
            small = get_default_config(
                256, 128, 768, 2048, 8, "int8_w8a8", False, block_shape=BLOCK
            )
            large = get_default_config(
                5568, 128, 768, 2048, 8, "int8_w8a8", False, block_shape=BLOCK
            )
        self.assertEqual(small["BLOCK_SIZE_M"], 16)
        self.assertEqual(small["BLOCK_SIZE_N"], 128)
        self.assertEqual(small["BLOCK_SIZE_K"], 128)
        self.assertEqual(small["GROUP_SIZE_M"], 1)
        self.assertEqual(small["num_warps"], 4)
        self.assertEqual(small["num_stages"], 3)

        self.assertEqual(large["BLOCK_SIZE_M"], 64)
        self.assertEqual(large["BLOCK_SIZE_N"], 128)
        self.assertEqual(large["BLOCK_SIZE_K"], 128)
        self.assertEqual(large["GROUP_SIZE_M"], 32)
        self.assertEqual(large["num_warps"], 4)
        self.assertEqual(large["num_stages"], 3)


if __name__ == "__main__":
    unittest.main()
