"""Ulysses O-projection input in one pass (FusedRMSNormGate.forward_quant_fp8_heads) against the norm-gate then
quantize_head_rows_fp8, and its gate falling back to those two launches off their default gfx950 launch."""

import types
import unittest
from unittest import mock

import torch

from sglang.kernels.ops.gemm.fp8_prefill_gemm import quantize_head_rows_fp8
from sglang.srt.rocm_muse_spark import fused_norm_gate, fused_op_tuning
from sglang.srt.rocm_muse_spark.sequence_parallel import _gated_heads_fp8
from sglang.srt.utils.device import is_gfx95_supported
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=20, stage="base-b", runner_config="1-gpu-small-amd-mi35x")


def _op():
    # The Ulysses output norm: no weight, eps of the checkpoint's o_norm.
    o_norm = types.SimpleNamespace(eps=1e-6, has_weight=False)
    return fused_norm_gate.FusedRMSNormGate(o_norm, use_o_gate=True, head_dim=64)


def _heads(world, rows, width):
    return (torch.randn(world, rows, width, device="cuda") * 4).to(torch.bfloat16)


def _two_launches(op, heads, gate):
    world, rows, width = heads.shape
    gated = op.forward_triton(
        heads.view(world * rows, width), gate.reshape(world * rows, width)
    )
    return quantize_head_rows_fp8(gated.view(world, rows, width))


def _gfx1250_rms_norm_gate_rule(op_name, defaults, **shape):
    # autotune_configs/fused_triton_ops/gfx1250.json's rms_norm_gate rule.
    if op_name == "rms_norm_gate" and shape["n_rows"] >= 65536:
        return {**defaults, "block_m": 16, "num_warps": 2}
    return dict(defaults)


def _assert_same(test, got, ref, msg):
    test.assertTrue(torch.equal(got[1], ref[1]), msg)
    test.assertTrue(
        torch.equal(got[0].view(torch.uint8), ref[0].view(torch.uint8)), msg
    )


@unittest.skipUnless(is_gfx95_supported(), "the fused kernel serves gfx950 only")
class TestUlyssesNormGateQuant(CustomTestCase):
    def test_applies_only_to_the_replayed_layout(self):
        op = _op()
        heads = _heads(4, 8, 2048)
        gate = _heads(4, 8, 2048)
        self.assertTrue(op.quant_fp8_heads_applies(heads, gate))
        self.assertFalse(
            op.quant_fp8_heads_applies(heads[:, :, :1024], gate[:, :, :1024])
        )  # not contiguous
        self.assertFalse(op.quant_fp8_heads_applies(heads.float(), gate))
        self.assertFalse(
            op.quant_fp8_heads_applies(heads[:3], gate[:3])
        )  # 96 heads per row
        with mock.patch.object(fused_norm_gate, "_is_gfx95", False):
            self.assertFalse(op.quant_fp8_heads_applies(heads, gate))
        with mock.patch.object(
            op, "_resolve_backend", return_value=fused_norm_gate.FusedOpBackend.NATIVE
        ):
            self.assertFalse(op.quant_fp8_heads_applies(heads, gate))
        op._effective_weight = torch.ones(64, device="cuda")
        self.assertFalse(op.quant_fp8_heads_applies(heads, gate))

    def test_bitwise_the_norm_gate_then_row_quant(self):
        # Both sides resolve their launch from this GPU's tuning table, unpatched.
        torch.manual_seed(0)
        op = _op()
        for world, width in ((4, 2048), (8, 1024)):
            for rows in (1, 2019, 4096):
                heads = _heads(world, rows, width)
                gate = torch.randn(world, rows + 7, width, device="cuda").to(
                    torch.bfloat16
                )[:, 3 : 3 + rows]
                self.assertTrue(op.quant_fp8_heads_applies(heads, gate))
                _assert_same(
                    self,
                    op.forward_quant_fp8_heads(heads, gate),
                    _two_launches(op, heads, gate),
                    (world, rows),
                )

    def test_non_default_launch_keeps_the_two_launches(self):
        # A launch adding in another order (gfx1250's rule from 65536 head rows on) must not take the fused kernel.
        torch.manual_seed(0)
        op = _op()
        attention = types.SimpleNamespace(_fused_o_norm_gate=op)
        small = (_heads(4, 64, 2048), _heads(4, 64, 2048))  # 8192 head rows
        chunk = (_heads(4, 2048, 2048), _heads(4, 2048, 2048))  # 512 Ki head rows
        with (
            mock.patch.object(fused_op_tuning, "resolve", _gfx1250_rms_norm_gate_rule),
            mock.patch.object(
                op, "forward_quant_fp8_heads", wraps=op.forward_quant_fp8_heads
            ) as fused,
        ):
            self.assertTrue(op.quant_fp8_heads_applies(*small))
            self.assertFalse(op.quant_fp8_heads_applies(*chunk))
            _assert_same(
                self,
                _gated_heads_fp8(attention, *chunk),
                _two_launches(op, *chunk),
                "fallback",
            )
            fused.assert_not_called()


if __name__ == "__main__":
    unittest.main()
