"""Quark MXFP4-weight / FP8-activation MoE (gpt-oss) on gfx942, which runs it as W4A16.

gfx942 has no FP4 MoE kernel, so QuarkW4A8MXFp4MoE hands its experts, with their
biases, to the triton_kernels path of QuarkW4A4MXFp4MoE. The reference decodes the
MXFP4 bytes itself and computes in float64. The tile table's gpt-oss-120b entries are
compared with triton_kernels' default tiles.

A gfx942 image without triton_kernels cannot load these checkpoints, so there the
tests fail instead of skipping.
"""

import contextlib
import itertools
import unittest
from unittest import mock

import torch

from sglang.kernels.arch import current_arch
from sglang.srt.layers.moe import MoeRunnerConfig
from sglang.srt.layers.moe.token_dispatcher import StandardDispatchOutput
from sglang.srt.layers.moe.topk import StandardTopKOutput
from sglang.srt.layers.quantization.quark.schemes import (
    QuarkW4A4MXFp4MoE,
    QuarkW4A8MXFp4MoE,
    quark_w4a4_mxfp4_moe,
)
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=120, stage="base-b", runner_config="1-gpu-small-amd")

# Probed here, not through _fused_swiglu_oai, so that breaking it fails the test.
try:
    from triton_kernels.matmul import FnSpecs, FusedActivation  # noqa: F401
    from triton_kernels.swiglu import swiglu_fn  # noqa: F401

    _has_fused_swiglu = True
except ImportError:
    _has_fused_swiglu = False

EXPERTS, HIDDEN, TOP_K = 8, 2880, 4
ALPHA, LIMIT = 1.702, 7.0
_MAGNITUDES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _is_gfx942() -> bool:
    hip = current_arch().hip
    return hip is not None and hip.gcn_arch == "gfx942"


# fp4x2 bytes [E, N, K / 2], the low nibble the even K, and E8M0 codes [E, N, K / 32].
def _decode(codes: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    nibbles = torch.stack([codes & 0xF, codes >> 4], dim=-1).flatten(-2).long()
    magnitude = torch.tensor(_MAGNITUDES, dtype=torch.float64, device=codes.device)
    value = magnitude[nibbles & 7] * torch.where((nibbles & 8) != 0, -1.0, 1.0)
    return value * torch.exp2(scales.double() - 127).repeat_interleave(32, dim=-1)


@unittest.skipUnless(_is_gfx942(), "needs gfx942")
class TestQuarkW4A8Mxfp4MoeGfx942(CustomTestCase):
    def test_the_image_has_triton_kernels(self):
        import triton_kernels  # noqa: F401

    def test_loads_and_runs_a_gpt_oss_120b_layer_at_tp2(self):
        scheme, layer, weights = self._layer(1440, experts=128)
        x = torch.randn(33, HIDDEN, device="cuda").to(torch.bfloat16)
        order = torch.rand(33, 128, device="cuda").argsort(dim=-1)
        topk_ids = order[:, :TOP_K].to(torch.int32)
        topk_weights = torch.rand(33, TOP_K, device="cuda")
        out = self._apply(scheme, layer, x, topk_ids, topk_weights)
        want = self._reference(weights, x, topk_ids, topk_weights)
        self.assertLess(((out.double() - want).norm() / want.norm()).item(), 5e-3)

    def _layer(self, intermediate: int, experts: int = EXPERTS, decode: bool = True):
        scheme = QuarkW4A8MXFp4MoE(
            weight_config=dict(
                dtype="fp4",
                qscheme="per_group",
                group_size=32,
                is_dynamic=False,
                scale_format="e8m0",
            ),
            input_config=dict(dtype="fp8_e4m3", qscheme="per_tensor", is_dynamic=False),
        )
        layer = torch.nn.Module()
        layer.hidden_size = HIDDEN
        layer.intermediate_size_per_partition = intermediate
        with torch.device("cuda"):
            scheme.create_weights(
                layer,
                num_experts=experts,
                hidden_size=HIDDEN,
                intermediate_size_per_partition=intermediate,
                params_dtype=torch.bfloat16,
                with_bias=True,
            )
        g = torch.Generator(device="cuda").manual_seed(intermediate)
        for name in ("w13", "w2"):
            getattr(layer, f"{name}_weight").random_(0, 256, generator=g)
            # Scales near the E8M0 bias keep the outputs finite.
            getattr(layer, f"{name}_weight_scale").random_(116, 121, generator=g)
            getattr(layer, f"{name}_weight_bias").normal_(generator=g)
        weights = None
        if decode:
            weights = {
                name: (
                    _decode(
                        getattr(layer, f"{name}_weight"),
                        getattr(layer, f"{name}_weight_scale"),
                    ),
                    getattr(layer, f"{name}_weight_bias").double(),
                )
                for name in ("w13", "w2")
            }
        scheme.create_moe_runner(
            layer,
            MoeRunnerConfig(
                activation="silu",
                gemm1_alpha=ALPHA,
                gemm1_clamp_limit=LIMIT,
                top_k=TOP_K,
            ),
        )
        scheme.process_weights_after_loading(layer)
        return scheme, layer, weights

    @staticmethod
    def _apply(scheme, layer, x, topk_ids, topk_weights):
        return scheme.apply_weights(
            layer,
            StandardDispatchOutput(
                hidden_states=x,
                hidden_states_scale=None,
                topk_output=StandardTopKOutput(
                    topk_weights=topk_weights, topk_ids=topk_ids, router_logits=None
                ),
            ),
        ).hidden_states

    @staticmethod
    def _reference(weights, x, topk_ids, topk_weights):
        (w13, b13), (w2, b2) = weights["w13"], weights["w2"]
        out = torch.zeros(x.shape, dtype=torch.float64, device=x.device)
        for e in range(len(w13)):
            rows, slots = torch.where(topk_ids == e)
            if rows.numel() == 0:
                continue
            gate, up = (x[rows].double() @ w13[e].T + b13[e]).chunk(2, dim=-1)
            gate, up = gate.clamp(max=LIMIT), up.clamp(-LIMIT, LIMIT)
            act = gate * torch.sigmoid(ALPHA * gate) * (up + 1)
            y = (act @ w2[e].T + b2[e]) * topk_weights[rows, slots].double()[:, None]
            out.index_add_(0, rows, y)
        return out

    def test_matches_a_float64_reference_with_biases(self):
        # gpt-oss-120b's share of an expert at TP1, TP2 and TP4 (720 is not whole
        # MX blocks: the scheme pads it to 736).
        # Each with the activation fused into the gate-up GEMM and as separate kernels.
        paths = (True, False) if _has_fused_swiglu else (False,)
        for intermediate, fused in itertools.product((2880, 1440, 720), paths):
            with contextlib.ExitStack() as patches:
                if not fused:
                    patches.enter_context(
                        mock.patch.object(
                            quark_w4a4_mxfp4_moe, "_fused_swiglu_oai", return_value=None
                        )
                    )
                scheme, layer, weights = self._layer(intermediate)
            self.assertTrue(layer._derived_weight_cache_error)
            self.assertEqual(scheme._w4a16._w4a16_fused_act is not None, fused)
            for tokens in (1, 33, 600):
                with self.subTest(
                    intermediate=intermediate, fused=fused, tokens=tokens
                ):
                    g = torch.Generator(device="cuda").manual_seed(tokens)
                    x = torch.randn(tokens, HIDDEN, device="cuda", generator=g)
                    x = (5 * x).to(torch.bfloat16)  # gate and up reach the clamp
                    order = torch.rand(tokens, EXPERTS, device="cuda", generator=g)
                    topk_ids = order.argsort(dim=-1)[:, :TOP_K].to(torch.int32)
                    topk_weights = torch.rand(tokens, TOP_K, device="cuda", generator=g)
                    out = self._apply(scheme, layer, x, topk_ids, topk_weights)
                    want = self._reference(weights, x, topk_ids, topk_weights)
                    self.assertEqual(out.dtype, torch.bfloat16)
                    error = (out.double() - want).norm() / want.norm()
                    self.assertLess(error.item(), 5e-3)

    def _load(self, intermediate: int):
        """(W4A16 scheme, conversions, peak bytes above the loaded tensors) of a layer."""
        process = QuarkW4A4MXFp4MoE._process_weights_triton_w4a16
        peaks = []

        def measured(moe, layer):
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            loaded = torch.cuda.memory_allocated()
            process(moe, layer)
            peaks.append(torch.cuda.max_memory_allocated() - loaded)

        with (
            mock.patch.object(
                QuarkW4A4MXFp4MoE, "_process_weights_triton_w4a16", measured
            ),
            mock.patch.object(
                quark_w4a4_mxfp4_moe,
                "_swizzle_mxfp4",
                wraps=quark_w4a4_mxfp4_moe._swizzle_mxfp4,
            ) as swizzle,
        ):
            scheme, _, _ = self._layer(intermediate, experts=128, decode=False)
        return scheme._w4a16, swizzle.call_count, peaks[0]

    @unittest.skipUnless(_has_fused_swiglu, "needs triton_kernels.swiglu")
    def test_biased_layers_convert_w13_once(self):
        # TP1, TP2 and TP4. The biases rule the small-batch kernel out, so W13 is
        # converted already interleaved, at most two experts above the unfused peak.
        for intermediate in (2880, 1440, 720):
            with self.subTest(intermediate=intermediate):
                with mock.patch.object(
                    quark_w4a4_mxfp4_moe, "_fused_swiglu_oai", return_value=None
                ):
                    unfused, _, unfused_peak = self._load(intermediate)
                self.assertIsNone(unfused._w4a16_fused_act)
                one_expert = 2 * unfused.intermediate_size * HIDDEN // 2
                del unfused
                fused, conversions, fused_peak = self._load(intermediate)
                self.assertIsNotNone(fused._w4a16_fused_act)
                self.assertEqual(conversions, 2)  # W13 and W2
                self.assertLessEqual(fused_peak, unfused_peak + 2 * one_expert)

    def test_tuned_tiles_match_the_default_in_every_bucket(self):
        for intermediate in (2880, 1440):  # TP1, TP2
            self._check_tiles(intermediate)

    def _check_tiles(self, intermediate: int):
        from triton_kernels.matmul_details import opt_flags

        scheme, layer, _ = self._layer(intermediate, experts=128, decode=False)
        moe = scheme._w4a16
        table = moe._w4a16_tile_table
        self.assertIsNotNone(table)
        # Every bucket's largest size, and past the last one: wrong tiles showed only on
        # large prefills.
        for tokens in (4, 16, 64, 256, 512, 1536, 3072, 6144, 12288, 32768, 65536):
            with self.subTest(intermediate=intermediate, tokens=tokens):
                g = torch.Generator(device="cuda").manual_seed(tokens)
                x = torch.randn(tokens, HIDDEN, device="cuda", generator=g)
                order = torch.rand(tokens, 128, device="cuda", generator=g)
                dispatch_output = StandardDispatchOutput(
                    hidden_states=(5 * x).to(torch.bfloat16),  # outweighs the biases
                    hidden_states_scale=None,
                    topk_output=StandardTopKOutput(
                        topk_weights=torch.rand(
                            tokens, TOP_K, device="cuda", generator=g
                        ),
                        topk_ids=order.argsort(dim=-1)[:, :TOP_K].to(torch.int32),
                        router_logits=None,
                    ),
                )
                outs = []
                for tiles in (None, table):
                    moe._w4a16_tile_table = tiles
                    with mock.patch.object(
                        opt_flags,
                        "scoped_opt_flags_constraints",
                        wraps=opt_flags.scoped_opt_flags_constraints,
                    ) as scoped:
                        outs.append(
                            scheme.apply_weights(layer, dispatch_output).hidden_states
                        )
                    self.assertEqual(scoped.call_count, 0 if tiles is None else 2)
                torch.cuda.synchronize()
                default, tuned = (out.float() for out in outs)
                self.assertTrue(torch.isfinite(default).all())
                error = (tuned - default).norm() / default.norm()
                self.assertLess(error.item(), 5e-3)
                torch.testing.assert_close(
                    tuned, default, rtol=2e-2, atol=2e-2 * default.abs().max().item()
                )


if __name__ == "__main__":
    unittest.main()
