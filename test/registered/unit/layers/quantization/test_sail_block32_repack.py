"""CPU unit tests for opt-in SGLANG_SAIL_BLOCK32_MODE ([32, 32] -> channelwise | bf16) repacking."""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.kernels.ops.speculative.dspark import dspark_draft_model
from sglang.srt.layers.quantization import fp8 as fp8_mod
from sglang.srt.layers.quantization.fp8 import Fp8LinearMethod
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _make_method() -> Fp8LinearMethod:
    method = Fp8LinearMethod.__new__(Fp8LinearMethod)
    method.block_quant = True
    method.weight_block_size = [32, 32]
    method.cutlass_fp8_supported = False
    method.use_per_token_if_dynamic = True
    method.use_marlin = False
    method.use_mxfp8 = False
    method.block_fp8_as_mxfp8 = False
    method.use_npu_block_fp8 = False
    method.use_xpu_w8a16 = False
    return method


class TestSailBlock32Repack(unittest.TestCase):
    def test_dequant_activation_tuple_formats(self):
        method = _make_method()
        xq = torch.ones((2, 64), dtype=torch.float32) * 2.0

        # Scalar scale
        out_scalar = method._dequant_sail_block32_activation_tuple(
            xq, torch.tensor(0.5), torch.float32
        )
        torch.testing.assert_close(out_scalar, torch.ones((2, 64)))

        # Per-token 1D scale
        out_tok = method._dequant_sail_block32_activation_tuple(
            xq, torch.tensor([0.5, 1.5]), torch.float32
        )
        torch.testing.assert_close(out_tok[0], torch.ones(64))
        torch.testing.assert_close(out_tok[1], torch.full((64,), 3.0))

        # 2D block scale [M, K//32]
        bs = torch.tensor([[0.5, 2.0], [1.0, 3.0]])
        out_blk = method._dequant_sail_block32_activation_tuple(xq, bs, torch.float32)
        torch.testing.assert_close(out_blk[0, :32], torch.ones(32))
        torch.testing.assert_close(out_blk[0, 32:], torch.full((32,), 4.0))

        # Transposed 2D block scale [K//32, M]
        out_blk_t = method._dequant_sail_block32_activation_tuple(
            xq, bs.t().contiguous(), torch.float32
        )
        torch.testing.assert_close(out_blk_t, out_blk)

        # UE8M0 uint8 block scale (128 -> 2^1 = 2.0, 126 -> 2^-1 = 0.5)
        u8 = torch.tensor([[128, 126], [127, 128]], dtype=torch.uint8)
        out_u8 = method._dequant_sail_block32_activation_tuple(xq, u8, torch.float32)
        torch.testing.assert_close(out_u8[0, :32], torch.full((32,), 4.0))
        torch.testing.assert_close(out_u8[0, 32:], torch.ones(32))

        # Incompatible scale shape raises RuntimeError
        with self.assertRaises(RuntimeError):
            method._dequant_sail_block32_activation_tuple(
                xq, torch.ones((2, 3)), torch.float32
            )

    def test_apply_channelwise_routes_direct_and_block_tuples(self):
        method = _make_method()
        layer = SimpleNamespace(
            weight=torch.zeros((64, 32), dtype=torch.float32),
            weight_scale=torch.ones((32, 1), dtype=torch.float32),
            _sail_block32_is_bf16=False,
            _sail_block32_is_cw=True,
        )
        calls = []

        def fake_apply_fp8_linear(**kwargs):
            calls.append(kwargs)
            return torch.zeros((2, 32))

        with mock.patch.object(fp8_mod, "apply_fp8_linear", side_effect=fake_apply_fp8_linear):
            # Per-token tuple -> direct pre-quantized path
            x_tok = (torch.ones((2, 64)), torch.ones((2, 1)), torch.bfloat16)
            method._apply_sail_block32_repacked(layer, x_tok, None, is_bf16=False)
            self.assertIsNotNone(calls[-1]["input_scale"])

            # 2D block-scale tuple -> dequantized before dynamic channelwise quant
            x_blk = (torch.ones((2, 64)), torch.ones((2, 2)), torch.bfloat16)
            method._apply_sail_block32_repacked(layer, x_blk, None, is_bf16=False)
            self.assertIsNone(calls[-1]["input_scale"])
            self.assertEqual(calls[-1]["input"].dtype, torch.bfloat16)

            # UE8M0 uint8 tuple -> dequantized before dynamic channelwise quant
            x_u8 = (torch.ones((2, 64)), torch.full((2, 2), 127, dtype=torch.uint8))
            method._apply_sail_block32_repacked(layer, x_u8, None, is_bf16=False)
            self.assertIsNone(calls[-1]["input_scale"])

    def test_dspark_commit_kv_proj_guards_repacked_linears(self):
        class _DummyLinear:
            def __init__(self, cw: bool, bf16: bool, val: float):
                self._sail_block32_is_cw = cw
                self._sail_block32_is_bf16 = bf16
                self.weight = torch.zeros((32, 32))
                self.quant_method = SimpleNamespace(
                    block_quant=True, w8a8_block_fp8_linear=object()
                )
                self._val = val

            def __call__(self, x):
                return (torch.full((x.shape[0], 4), self._val), None)

        cw_linears = [_DummyLinear(True, False, 1.0), _DummyLinear(True, False, 2.0)]
        bf16_linears = [_DummyLinear(False, True, 3.0)]

        self.assertFalse(dspark_draft_model._block_quant_stack_applies(wkv_linears=cw_linears))
        self.assertFalse(dspark_draft_model._fused_commit_kv_proj_supported(wkv_linears=cw_linears))
        self.assertFalse(dspark_draft_model._fused_commit_kv_proj_supported(wkv_linears=bf16_linears))

        with mock.patch.object(
            dspark_draft_model,
            "_stacked_wkv_weight",
            side_effect=AssertionError("should not stack repacked linears"),
        ):
            outs = dspark_draft_model.commit_kv_proj_fused(
                main_x=torch.zeros((2, 32)), wkv_linears=cw_linears
            )
            self.assertEqual(len(outs), 2)
            torch.testing.assert_close(outs[0], torch.full((2, 4), 1.0))
            torch.testing.assert_close(outs[1], torch.full((2, 4), 2.0))


if __name__ == "__main__":
    unittest.main()
