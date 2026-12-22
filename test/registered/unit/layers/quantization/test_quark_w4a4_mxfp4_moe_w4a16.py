"""Quark MXFP4 MoE W4A16 (triton_kernels) path on consumer RDNA and gfx942.

The path replaces the AITER path on consumer RDNA (gfx11 / gfx120) and on gfx942
(CDNA3, no FP4 MoE kernel); other AMD GPUs, including gfx1250, keep AITER.
With EP > 1 the dispatcher maps experts owned by other ranks to -1; the W4A16
path must drop those slots instead of indexing with -1 (a GPU memory fault).
"""

import importlib
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.layers.moe import MoeRunnerConfig
from sglang.srt.layers.moe.token_dispatcher import StandardDispatchOutput
from sglang.srt.layers.moe.topk import StandardTopKOutput
from sglang.srt.layers.quantization.quark.schemes import quark_w4a4_mxfp4_moe
from sglang.srt.layers.quantization.quark.schemes.quark_w4a4_mxfp4_moe import (
    QuarkW4A4MXFp4MoE,
)
from sglang.srt.utils import is_hip
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=40, stage="base-b", runner_config="1-gpu-small-amd")

try:
    import triton_kernels  # noqa: F401

    _has_triton_kernels = True
except ImportError:
    _has_triton_kernels = False

# triton_kernels builds without the swiglu module fall back to the unfused path.
_has_fused_swiglu = (
    _has_triton_kernels
    and quark_w4a4_mxfp4_moe._fused_swiglu_oai(1.702, 7.0) is not None
)

NUM_EXPERTS, HIDDEN, INTERMEDIATE, TOP_K = 8, 512, 256, 2
EP_SIZE = 2
LOCAL_EXPERTS = NUM_EXPERTS // EP_SIZE


def _random_weights(seed: int) -> dict[str, torch.Tensor]:
    g = torch.Generator(device="cuda").manual_seed(seed)

    def u8(shape, low=0, high=256):
        return torch.randint(
            low, high, shape, dtype=torch.uint8, device="cuda", generator=g
        )

    # Scales stay near e8m0 bias 127 so outputs remain finite.
    return {
        "w13_weight": u8((NUM_EXPERTS, 2 * INTERMEDIATE, HIDDEN // 2)),
        "w2_weight": u8((NUM_EXPERTS, HIDDEN, INTERMEDIATE // 2)),
        "w13_weight_scale": u8((NUM_EXPERTS, 2 * INTERMEDIATE, HIDDEN // 32), 118, 124),
        "w2_weight_scale": u8((NUM_EXPERTS, HIDDEN, INTERMEDIATE // 32), 118, 124),
    }


def _build_rank(weights, experts: slice, runner_config: MoeRunnerConfig):
    scheme = QuarkW4A4MXFp4MoE(
        weight_config={"qscheme": "per_group"},
        input_config={"qscheme": "per_group", "is_dynamic": True},
    )
    layer = torch.nn.Module()
    for name, tensor in weights.items():
        param = torch.nn.Parameter(tensor[experts].clone(), requires_grad=False)
        layer.register_parameter(name, param)
    scheme.create_moe_runner(layer, runner_config)
    scheme.process_weights_after_loading(layer)
    return scheme, layer


def _run(scheme, layer, hidden_states, topk_weights, topk_ids):
    dispatch_output = StandardDispatchOutput(
        hidden_states=hidden_states,
        hidden_states_scale=None,
        topk_output=StandardTopKOutput(
            topk_weights=topk_weights, topk_ids=topk_ids, router_logits=None
        ),
    )
    return scheme.apply_weights(layer, dispatch_output).hidden_states


def _to_rank_local(topk_ids: torch.Tensor, rank: int) -> torch.Tensor:
    # Dispatcher contract under EP: local expert id, or -1 when another rank owns it.
    local = topk_ids - rank * LOCAL_EXPERTS
    owned = (local >= 0) & (local < LOCAL_EXPERTS)
    return torch.where(owned, local, -1).to(torch.int32)


def _w4a16_enabled_on(arch: str) -> bool:
    props = SimpleNamespace(gcnArchName=arch)
    with mock.patch("torch.cuda.get_device_properties", return_value=props):
        return importlib.reload(quark_w4a4_mxfp4_moe)._use_triton_w4a16


@unittest.skipUnless(is_hip(), "needs a ROCm build")
class TestQuarkMxfp4MoeW4A16Gate(unittest.TestCase):
    def setUp(self):
        # Re-import with the real device so later tests see the real gate.
        self.addCleanup(importlib.reload, quark_w4a4_mxfp4_moe)

    def test_gfx942_uses_the_w4a16_path(self):
        # gfx942 (CDNA3) has no FP4 MoE kernel, so it joins consumer RDNA on W4A16.
        self.assertTrue(_w4a16_enabled_on("gfx942:sramecc+:xnack-"))

    def test_gfx1250_keeps_the_aiter_path(self):
        # gfx1250 (MI455) also starts with gfx12, so a gfx12 prefix would misfire.
        self.assertFalse(_w4a16_enabled_on("gfx1250"))

    def test_consumer_rdna_uses_the_w4a16_path(self):
        for arch in ("gfx1100", "gfx1151", "gfx1200", "gfx1201:sramecc-:xnack-"):
            with self.subTest(arch=arch):
                self.assertTrue(_w4a16_enabled_on(arch))


@unittest.skipUnless(
    is_hip() and _has_triton_kernels, "needs a ROCm GPU and triton_kernels"
)
class TestQuarkMxfp4MoeW4A16ExpertParallel(unittest.TestCase):
    def setUp(self):
        patcher = mock.patch.object(quark_w4a4_mxfp4_moe, "_use_triton_w4a16", True)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.weights = _random_weights(seed=0)
        self.runner_config = MoeRunnerConfig(activation="silu")

        g = torch.Generator(device="cuda").manual_seed(1)
        num_tokens = 33
        self.hidden_states = (
            torch.randn(
                num_tokens, HIDDEN, dtype=torch.bfloat16, device="cuda", generator=g
            )
            * 0.1
        )
        logits = torch.randn(num_tokens, NUM_EXPERTS, device="cuda", generator=g)
        self.topk_weights, topk_ids = torch.topk(logits.softmax(-1), TOP_K, dim=-1)
        self.topk_ids = topk_ids.to(torch.int32)

    def test_ep_rank_outputs_sum_to_single_rank_output(self):
        full = _build_rank(self.weights, slice(None), self.runner_config)
        expected = _run(*full, self.hidden_states, self.topk_weights, self.topk_ids)

        combined = torch.zeros_like(expected, dtype=torch.float32)
        for rank in range(EP_SIZE):
            experts = slice(rank * LOCAL_EXPERTS, (rank + 1) * LOCAL_EXPERTS)
            scheme, layer = _build_rank(self.weights, experts, self.runner_config)
            local_ids = _to_rank_local(self.topk_ids, rank)
            self.assertTrue((local_ids < 0).any())
            out = _run(scheme, layer, self.hidden_states, self.topk_weights, local_ids)
            combined += out.float()

        torch.testing.assert_close(combined, expected.float(), rtol=2e-2, atol=2e-2)

    def test_tokens_routed_only_to_other_ranks_produce_zero_output(self):
        experts = slice(0, LOCAL_EXPERTS)
        scheme, layer = _build_rank(self.weights, experts, self.runner_config)
        all_remote = torch.full_like(self.topk_ids, -1)

        out = _run(scheme, layer, self.hidden_states, self.topk_weights, all_remote)

        self.assertEqual(out.shape, self.hidden_states.shape)
        self.assertTrue(torch.equal(out, torch.zeros_like(out)))

    def test_clamped_swiglu_config_is_rejected(self):
        # A clamp with no alpha is not the SwiGLU-OAI variant; it must raise
        # rather than silently apply the (up + 1) OAI bias.
        clamped = MoeRunnerConfig(activation="silu", gemm1_clamp_limit=7.0)

        with self.assertRaises(NotImplementedError):
            _build_rank(self.weights, slice(None), clamped)

    def test_clamped_swiglu_oai_config_is_supported(self):
        # The OpenAI variant (alpha + clamp, e.g. MiniMax-M3 / gpt-oss) is the
        # supported clamped path and must build and run.
        oai = MoeRunnerConfig(
            activation="silu", gemm1_alpha=1.702, gemm1_clamp_limit=7.0
        )
        scheme, layer = _build_rank(self.weights, slice(None), oai)
        out = _run(scheme, layer, self.hidden_states, self.topk_weights, self.topk_ids)
        self.assertEqual(out.shape, self.hidden_states.shape)

    @unittest.skipUnless(_has_fused_swiglu, "needs triton_kernels.swiglu")
    def test_fused_swiglu_oai_matches_the_unfused_path(self):
        # The gate-up GEMM fuses the clamped SwiGLU-OAI over interleaved gate/up
        # columns; it must match the split-halves torch path it replaces.
        oai = MoeRunnerConfig(
            activation="silu", gemm1_alpha=1.702, gemm1_clamp_limit=7.0
        )
        scheme, layer = _build_rank(self.weights, slice(None), oai)
        self.assertIsNotNone(scheme._w4a16_fused_act)
        fused = _run(
            scheme, layer, self.hidden_states, self.topk_weights, self.topk_ids
        )
        with mock.patch.object(
            quark_w4a4_mxfp4_moe, "_fused_swiglu_oai", return_value=None
        ):
            scheme, layer = _build_rank(self.weights, slice(None), oai)
        self.assertIsNone(scheme._w4a16_fused_act)
        unfused = _run(
            scheme, layer, self.hidden_states, self.topk_weights, self.topk_ids
        )
        torch.testing.assert_close(fused.float(), unfused.float(), rtol=2e-2, atol=2e-2)

    @unittest.skipUnless(_has_fused_swiglu, "needs triton_kernels.swiglu")
    def test_fused_swiglu_oai_ep_rank_outputs_sum_to_single_rank_output(self):
        # The fused epilogue must also drop the -1 (other-rank) slots.
        oai = MoeRunnerConfig(
            activation="silu", gemm1_alpha=1.702, gemm1_clamp_limit=7.0
        )
        scheme, layer = _build_rank(self.weights, slice(None), oai)
        self.assertIsNotNone(scheme._w4a16_fused_act)
        expected = _run(
            scheme, layer, self.hidden_states, self.topk_weights, self.topk_ids
        )

        combined = torch.zeros_like(expected, dtype=torch.float32)
        for rank in range(EP_SIZE):
            experts = slice(rank * LOCAL_EXPERTS, (rank + 1) * LOCAL_EXPERTS)
            scheme, layer = _build_rank(self.weights, experts, oai)
            self.assertIsNotNone(scheme._w4a16_fused_act)
            local_ids = _to_rank_local(self.topk_ids, rank)
            self.assertTrue((local_ids < 0).any())
            out = _run(scheme, layer, self.hidden_states, self.topk_weights, local_ids)
            combined += out.float()

        torch.testing.assert_close(combined, expected.float(), rtol=2e-2, atol=2e-2)

    @unittest.skipUnless(_has_fused_swiglu, "needs triton_kernels.swiglu")
    def test_fused_swiglu_oai_remote_only_tokens_produce_zero_output(self):
        oai = MoeRunnerConfig(
            activation="silu", gemm1_alpha=1.702, gemm1_clamp_limit=7.0
        )
        scheme, layer = _build_rank(self.weights, slice(0, LOCAL_EXPERTS), oai)
        self.assertIsNotNone(scheme._w4a16_fused_act)
        all_remote = torch.full_like(self.topk_ids, -1)

        out = _run(scheme, layer, self.hidden_states, self.topk_weights, all_remote)

        self.assertEqual(out.shape, self.hidden_states.shape)
        self.assertTrue(torch.equal(out, torch.zeros_like(out)))


if __name__ == "__main__":
    unittest.main()
