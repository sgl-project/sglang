"""Qwen3.8 decode switches on gfx95: HIP routing, the fused shared-expert router and the pre-quantized FP8 linear."""

import json
import os
import subprocess
import sys
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

from sglang.kernels.ops.attention.fla.layernorm_gated import RMSNorm as RMSNormGated
from sglang.kernels.ops.moe.fused_moe_triton_kernels import (
    fused_append_shared_experts_with_weights,
)
from sglang.kernels.ops.quantization.fp8_kernel import fp8_dtype
from sglang.srt.layers.moe.topk import (
    aiter_topk_gating_with_shared_max_rows,
    fused_topk,
)
from sglang.srt.layers.quantization import fp8_utils
from sglang.srt.layers.quantization.fp8_utils import (
    PerTokenFp8Activation,
    apply_fp8_linear,
    apply_fp8_linear_prequantized_per_token,
)
from sglang.srt.layers.quantization.quark.schemes.quark_w8a8_fp8 import QuarkW8A8Fp8
from sglang.srt.models import qwen3_5
from sglang.srt.models.qwen2_moe import _QwenFusedSharedRouter
from sglang.srt.models.qwen3_5 import Qwen3_5GatedDeltaNet
from sglang.srt.utils import is_gfx95_supported
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

# The AMD CI container and the ROCm image run with SGLANG_USE_AITER=1, which the
# aiter paths below are chosen by at import.
register_amd_ci(est_time=60, suite="base-b-test-1-gpu-small-amd-mi35x")

_HIDDEN = 2560
_EXPERTS = 512
_TOP_K = 10
_SHARED_COLUMN = 600

_FLAGS_SCRIPT = """
import json
from sglang.srt.layers import logits_processor
from sglang.srt.models import qwen3_5
print(json.dumps({
    "fused_proj_conv": qwen3_5._gdn_decode_fused_proj_conv,
    "fused_norm_quant": qwen3_5._gdn_fused_norm_quant,
    "aiter_lm_head": logits_processor._use_aiter_lm_head,
}))
"""


def _import_time_flags(**env):
    base = {
        k: v
        for k, v in os.environ.items()
        if not k.startswith("SGLANG_OPT_")
        and k != "SGLANG_ENABLE_GDN_DECODE_FUSED_PROJ_CONV"
    }
    out = subprocess.run(
        [sys.executable, "-c", _FLAGS_SCRIPT],
        env={**base, "SGLANG_USE_AITER": "1", **env},
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return json.loads(out.strip().splitlines()[-1])


def _distinct_logit_inputs(num_tokens: int):
    """Inputs whose router logits are exact in bf16 and distinct per row.

    Expert e reads only hidden column e and the shared gate only column 600, so
    every GEMM tiling returns the same logits and top-k has no ties.
    """
    hidden = torch.randn(num_tokens, _HIDDEN, device="cuda").to(torch.bfloat16)
    for row in range(num_tokens):
        hidden[row, :_EXPERTS] = (
            torch.randperm(_EXPERTS, device="cuda").float() - _EXPERTS // 2
        ) / 32
    gate = torch.zeros(_EXPERTS, _HIDDEN, dtype=torch.bfloat16, device="cuda")
    gate[torch.arange(_EXPERTS), torch.arange(_EXPERTS)] = 1
    shared = torch.zeros(1, _HIDDEN, dtype=torch.bfloat16, device="cuda")
    shared[0, _SHARED_COLUMN] = 1
    return hidden, gate, shared


def _linear(weight: torch.Tensor) -> torch.nn.Linear:
    layer = torch.nn.Linear(
        weight.shape[1], weight.shape[0], bias=False, dtype=weight.dtype
    ).cuda()
    layer.weight.data.copy_(weight)
    return layer


def _unfused_route(hidden, gate, shared, renormalize):
    """The default path: router GEMM, softmax top-k, then the shared slot appended."""
    weights, ids = fused_topk(
        hidden_states=hidden,
        gating_output=F.linear(hidden, gate.weight),
        topk=_TOP_K,
        renormalize=renormalize,
    )
    ids, weights = fused_append_shared_experts_with_weights(
        ids,
        weights,
        None,
        1,
        N=_EXPERTS,
        fuse_gate=True,
        hidden_states=hidden,
        gate_weight=shared.weight,
        scale=1.0,
    )
    return weights, ids


def _by_expert(weights, ids):
    order = ids[:, :_TOP_K].long().argsort(dim=1)
    return (
        weights[:, :_TOP_K].gather(1, order),
        ids[:, :_TOP_K].long().gather(1, order),
    )


@unittest.skipUnless(is_gfx95_supported(), "the fused router and switches are gfx95's")
class TestImportTimeRouting(CustomTestCase):
    def test_defaults_on_hip(self):
        self.assertEqual(
            _import_time_flags(),
            {
                "fused_proj_conv": True,
                "fused_norm_quant": False,
                "aiter_lm_head": False,
            },
        )

    def test_switches_on_hip(self):
        flags = _import_time_flags(
            SGLANG_ENABLE_GDN_DECODE_FUSED_PROJ_CONV="0",
            SGLANG_OPT_QWEN4_FUSED_GDN_NORM_QUANT="1",
            SGLANG_OPT_AITER_LM_HEAD_GEMM="1",
        )
        self.assertEqual(
            flags,
            {"fused_proj_conv": False, "fused_norm_quant": True, "aiter_lm_head": True},
        )


@unittest.skipUnless(
    is_gfx95_supported(), "aiter topk_gating writes the shared slot on gfx95"
)
class TestFusedSharedRouter(CustomTestCase):
    def _router(self, gate, shared, renormalize, max_rows=128):
        return _QwenFusedSharedRouter(
            gate=gate,
            shared_expert_gate=shared,
            top_k=_TOP_K,
            renormalize=renormalize,
            max_rows=max_rows,
        )

    def _assert_matches_unfused(self, router, hidden, gate, shared, renormalize):
        fused = router.route(hidden)
        weights, ids = _unfused_route(hidden, gate, shared, renormalize)
        self.assertEqual(tuple(fused.topk_ids.shape), (hidden.shape[0], _TOP_K + 1))
        fused_w, fused_ids = _by_expert(fused.topk_weights, fused.topk_ids)
        ref_w, ref_ids = _by_expert(weights, ids)
        torch.testing.assert_close(fused_ids, ref_ids, rtol=0, atol=0)
        torch.testing.assert_close(fused_w, ref_w, rtol=1e-4, atol=1e-6)
        self.assertTrue(bool((fused.topk_ids[:, _TOP_K] == _EXPERTS).all()))
        torch.testing.assert_close(
            fused.topk_weights[:, _TOP_K], weights[:, _TOP_K], rtol=1e-4, atol=1e-5
        )

    def test_eligible_for_qwen3_8_flash_next(self):
        rows = aiter_topk_gating_with_shared_max_rows(
            hidden_size=_HIDDEN,
            hidden_dtype=torch.bfloat16,
            num_routed_experts=_EXPERTS,
            gating_dtype=torch.bfloat16,
        )
        self.assertGreaterEqual(rows, 128)

    def test_same_experts_weights_and_shared_gate_as_unfused(self):
        torch.manual_seed(0)
        for renormalize in (True, False):
            for num_tokens in (1, 5, 16, 64, 128):
                with self.subTest(renormalize=renormalize, num_tokens=num_tokens):
                    hidden, gate_w, shared_w = _distinct_logit_inputs(num_tokens)
                    gate, shared = _linear(gate_w), _linear(shared_w)
                    router = self._router(gate, shared, renormalize)
                    self._assert_matches_unfused(
                        router, hidden, gate, shared, renormalize
                    )

    def test_random_weights_route_on_their_own_logits(self):
        torch.manual_seed(1)
        gate = _linear(
            torch.randn(_EXPERTS, _HIDDEN, device="cuda").to(torch.bfloat16) * 0.02
        )
        shared = _linear(
            torch.randn(1, _HIDDEN, device="cuda").to(torch.bfloat16) * 0.02
        )
        router = self._router(gate, shared, renormalize=True)
        hidden = torch.randn(64, _HIDDEN, device="cuda").to(torch.bfloat16)
        fused = router.route(hidden)
        torch.testing.assert_close(
            fused.router_logits.float(),
            F.linear(hidden, gate.weight).float(),
            rtol=2e-2,
            atol=2e-2,
        )
        weights, ids = fused_topk(
            hidden_states=hidden,
            gating_output=fused.router_logits,
            topk=_TOP_K,
            renormalize=True,
        )
        fused_w, fused_ids = _by_expert(fused.topk_weights, fused.topk_ids)
        ref_w, ref_ids = _by_expert(weights, ids)
        torch.testing.assert_close(fused_ids, ref_ids, rtol=0, atol=0)
        torch.testing.assert_close(fused_w, ref_w, rtol=1e-4, atol=1e-6)
        torch.testing.assert_close(
            fused.topk_weights[:, _TOP_K],
            torch.sigmoid(F.linear(hidden, shared.weight).float()).squeeze(1),
            rtol=1e-2,
            atol=1e-2,
        )

    def test_weight_updates_reach_the_fused_gate(self):
        torch.manual_seed(2)
        hidden, gate_w, shared_w = _distinct_logit_inputs(8)
        gate, shared = _linear(gate_w), _linear(shared_w)
        router = self._router(gate, shared, renormalize=True)
        self.assertTrue(router.weights_aliased())
        # An in-place reload (as a checkpoint load does) must reach the fused GEMM.
        perm = torch.randperm(_EXPERTS, device="cuda")
        gate.weight.data.copy_(gate_w[perm])
        shared.weight.data.zero_()
        shared.weight.data[0, _SHARED_COLUMN + 1] = 1
        self._assert_matches_unfused(router, hidden, gate, shared, True)
        gate.weight.data = gate.weight.data.clone()
        self.assertFalse(router.weights_aliased())


@unittest.skipUnless(is_gfx95_supported(), "measured on gfx950's rowwise FP8 GEMMs")
class TestPrequantizedPerTokenFp8Linear(CustomTestCase):
    def _weight(self, n, k):
        w = torch.randn(n, k, device="cuda") * 0.05
        scale = w.abs().amax(dim=1, keepdim=True) / torch.finfo(fp8_dtype).max
        wq = (w / scale).to(fp8_dtype)
        if fp8_utils.use_aiter_bpreshuffle_gemm(n):
            from aiter.ops.shuffle import shuffle_weight

            return wq, shuffle_weight(wq, (16, 16)).t(), scale
        return wq, wq.t(), scale

    def test_quark_dynamic_per_token_scheme_accepts_it(self):
        scheme = QuarkW8A8Fp8(
            {"qscheme": "per_channel"}, {"qscheme": "per_channel", "is_dynamic": True}
        )
        self.assertTrue(scheme.accepts_prequantized_input)

    def test_same_output_as_quantizing_inside_the_linear(self):
        torch.manual_seed(0)
        k = 512
        # N=128 takes the aiter preshuffled GEMM, N=80 torch._scaled_mm.
        for n in (128, 80):
            wq, weight, weight_scale = self._weight(n, k)
            for m in (2, 5, 32, 256):
                with self.subTest(n=n, m=m):
                    x = torch.randn(m, k, device="cuda").to(torch.bfloat16)
                    expected = apply_fp8_linear(
                        input=x,
                        weight=weight,
                        weight_scale=weight_scale,
                        cutlass_fp8_supported=False,
                        use_per_token_if_dynamic=True,
                    )
                    data, scale = fp8_utils.per_token_group_quant_fp8(x, k)
                    act = PerTokenFp8Activation(data=data, scale=scale)
                    out = apply_fp8_linear_prequantized_per_token(
                        activation=act,
                        weight=weight,
                        weight_scale=weight_scale,
                        bias=None,
                        output_dtype=torch.bfloat16,
                    )
                    self.assertEqual(out.dtype, torch.bfloat16)
                    torch.testing.assert_close(out, expected, rtol=0, atol=0)
                    dequant = (data.float() * scale) @ (wq.float() * weight_scale).t()
                    torch.testing.assert_close(
                        out.float(), dequant, rtol=2e-2, atol=2e-2
                    )


@unittest.skipUnless(
    is_gfx95_supported(), "the fused GDN norm + quant is measured on gfx95"
)
class TestFusedGatedNormQuant(CustomTestCase):
    """aiter's fused GDN gated RMSNorm + per-token FP8 quant against the unfused norm, then quant."""

    _HEADS = 16
    _HEAD_DIM = 128

    def _gdn(self, activation):
        gdn = Qwen3_5GatedDeltaNet.__new__(Qwen3_5GatedDeltaNet)
        torch.nn.Module.__init__(gdn)
        gdn.norm = RMSNormGated(
            self._HEAD_DIM,
            eps=1e-6,
            group_size=None,
            norm_before_gate=True,
            dtype=torch.bfloat16,
            activation=activation,
        ).cuda()
        with torch.no_grad():
            gdn.norm.weight.copy_(1 + 0.1 * torch.randn_like(gdn.norm.weight))
        return gdn

    def _z(self, num_tokens, strided):
        width = self._HEADS * self._HEAD_DIM
        if not strided:
            return torch.randn(
                num_tokens, self._HEADS, self._HEAD_DIM, device="cuda"
            ).to(torch.bfloat16)
        # The prefill z is a column slice of the packed projection.
        packed = torch.randn(num_tokens, 3 * width, device="cuda").to(torch.bfloat16)
        return packed[:, width : 2 * width].view(
            num_tokens, self._HEADS, self._HEAD_DIM
        )

    def _gated_rms_norm_fp32(self, gdn, x, z):
        x = x.float().view(z.shape)
        z = z.float()
        gate = torch.sigmoid(z) if gdn.norm.activation == "sigmoid" else F.silu(z)
        rms = torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + gdn.norm.eps)
        normed = x * rms * gdn.norm.weight.float() * gate
        return normed.reshape(z.shape[0], -1)

    def _check(self, gdn, num_tokens, strided, padded_rows=0):
        width = self._HEADS * self._HEAD_DIM
        z = self._z(num_tokens, strided)
        x = torch.randn(num_tokens * self._HEADS, self._HEAD_DIM, device="cuda").to(
            torch.bfloat16
        )
        if padded_rows:
            x[-padded_rows * self._HEADS :] = 0
        from aiter.ops.gated_rmsnorm_fp8_per_token_quant import (
            gated_rmsnorm_fp8_per_token_quant,
        )

        with (
            patch.object(
                qwen3_5,
                "gated_rmsnorm_fp8_per_token_quant",
                gated_rmsnorm_fp8_per_token_quant,
                create=True,
            ),
            patch.object(qwen3_5, "fp8_dtype", fp8_dtype, create=True),
        ):
            act = gdn._fused_gated_norm_quant(core_attn_out=x, z=z, z_shape_og=z.shape)
        self.assertIsInstance(act, PerTokenFp8Activation)
        self.assertEqual(tuple(act.data.shape), (num_tokens, width))
        self.assertEqual(act.data.dtype, fp8_dtype)
        self.assertEqual(tuple(act.scale.shape), (num_tokens, 1))

        # The fused op quantizes the fp32 norm output: each value is its nearest
        # e4m3 step (half a step is at most 1/16 of it, 2^-10 when subnormal).
        scale = act.scale.clamp(min=torch.finfo(torch.float32).tiny)
        exact = self._gated_rms_norm_fp32(gdn, x, z) / scale
        err = (act.data.float() - exact).abs()
        self.assertTrue(bool((err <= exact.abs() / 16 * 1.001 + 2.0**-9).all()))

        # The unfused path quantizes the bf16-rounded norm output: the scales agree
        # to bf16 precision and the values to one e4m3 step.
        normed = gdn.norm(x, z.reshape(-1, self._HEAD_DIM)).reshape(num_tokens, width)
        ref_data, ref_scale = fp8_utils.per_token_group_quant_fp8(normed, width)
        torch.testing.assert_close(act.scale, ref_scale, rtol=1e-2, atol=1e-6)
        deq = act.data.float() * act.scale
        ref = ref_data.float() * ref_scale
        one_step = torch.maximum(deq.abs(), ref.abs()) / 8 * 1.01 + ref_scale * 2.0**-8
        self.assertTrue(bool(((deq - ref).abs() <= one_step).all()))
        # Compared as values: the two paths may give zeros opposite signs.
        same = (act.data.float() == ref_data.float()).float()
        self.assertGreater(same.mean().item(), 0.95)
        if padded_rows:
            self.assertTrue(bool((act.data[-padded_rows:].float() == 0).all()))

    def test_matches_unfused_norm_then_quant(self):
        torch.manual_seed(0)
        for activation in ("swish", "sigmoid"):
            gdn = self._gdn(activation)
            for num_tokens in (1, 7, 64, 300):
                for strided in (False, True):
                    with self.subTest(
                        activation=activation, num_tokens=num_tokens, strided=strided
                    ):
                        self._check(gdn, num_tokens, strided)

    def test_dp_padded_rows_quantize_to_zero(self):
        torch.manual_seed(1)
        self._check(self._gdn("swish"), num_tokens=8, strided=False, padded_rows=3)


if __name__ == "__main__":
    unittest.main()
