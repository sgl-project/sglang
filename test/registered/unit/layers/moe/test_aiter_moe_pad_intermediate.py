"""SGLANG_AITER_MOE_PAD_INTERMEDIATE: zero-pad unquantized MoE intermediate to 128."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.moe.fused_moe_native import fused_moe_forward_native
from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
from sglang.srt.layers.moe.utils import MoeA2ABackend, MoeRunnerBackend
from sglang.srt.layers.quantization import unquant
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _padded(size, *, flag=True, use_aiter=True, backend=MoeRunnerBackend.AUTO):
    with (
        envs.SGLANG_AITER_MOE_PAD_INTERMEDIATE.override(flag),
        patch.object(unquant, "_use_aiter", use_aiter),
        patch.object(unquant, "_skip_aiter_unquant", False),
        patch.object(unquant, "get_moe_runner_backend", return_value=backend),
        patch.object(unquant, "get_moe_a2a_backend", return_value=MoeA2ABackend.NONE),
    ):
        return unquant.aiter_moe_padded_intermediate_size(size)


def _loader(gated=True):
    return SimpleNamespace(
        moe_runner_config=MoeRunnerConfig(activation="gelu", is_gated=gated),
        quant_method=unquant.UnquantizedFusedMoEMethod(),
        use_padded_loading=False,
        use_presharded_weights=False,
        moe_tp_size=1,
        moe_tp_rank=0,
        quant_config=None,
    )


class TestAiterMoePadIntermediate(CustomTestCase):
    def test_pads_only_when_enabled_and_aiter_selectable(self):
        self.assertEqual(_padded(704), 768)
        self.assertEqual(_padded(704, backend=MoeRunnerBackend.AITER), 768)
        self.assertEqual(_padded(768), 768)
        self.assertEqual(_padded(704, flag=False), 704)
        self.assertEqual(_padded(704, use_aiter=False), 704)
        self.assertEqual(_padded(704, backend=MoeRunnerBackend.TRITON), 704)

    def test_padded_load_is_exact(self):
        torch.manual_seed(0)
        E, H, I, T, K = 4, 32, 44, 6, 2
        Ip = 64
        gate = torch.randn(E, I, H, dtype=torch.float64)
        up = torch.randn(E, I, H, dtype=torch.float64)
        down = torch.randn(E, H, I, dtype=torch.float64)

        w13 = torch.full((E, 2 * Ip, H), float("nan"), dtype=torch.float64)
        w2 = torch.full((E, H, Ip), float("nan"), dtype=torch.float64)
        loader = _loader()
        for e in range(E):
            FusedMoE._load_w13(loader, w13[e], 0, "w1", gate[e])
            FusedMoE._load_w13(loader, w13[e], 0, "w3", up[e])
            FusedMoE._load_w2(loader, w2[e], 1, "w2", down[e])

        self.assertFalse(torch.isnan(w13).any() or torch.isnan(w2).any())
        torch.testing.assert_close(w13[:, :I], gate)
        torch.testing.assert_close(w13[:, Ip : Ip + I], up)
        self.assertEqual(w13[:, I:Ip].abs().max().item(), 0.0)
        self.assertEqual(w13[:, Ip + I :].abs().max().item(), 0.0)
        torch.testing.assert_close(w2[:, :, :I], down)
        self.assertEqual(w2[:, :, I:].abs().max().item(), 0.0)

        x = torch.randn(T, H, dtype=torch.float64)
        topk_ids = torch.stack([torch.randperm(E)[:K] for _ in range(T)])
        topk_weights = torch.rand(T, K, dtype=torch.float64)
        dispatch = SimpleNamespace(
            hidden_states=x, topk_output=(topk_weights, topk_ids, None)
        )

        def run(w13_, w2_, activation):
            layer = SimpleNamespace(
                w13_weight=w13_,
                w2_weight=w2_,
                moe_runner_config=MoeRunnerConfig(activation=activation),
            )
            return fused_moe_forward_native(layer, dispatch).hidden_states

        ref_w13 = torch.cat([gate, up], dim=1)
        for activation in ("silu", "gelu"):
            torch.testing.assert_close(
                run(w13, w2, activation),
                run(ref_w13, down, activation),
                rtol=0,
                atol=1e-12,
            )


if __name__ == "__main__":
    unittest.main()
