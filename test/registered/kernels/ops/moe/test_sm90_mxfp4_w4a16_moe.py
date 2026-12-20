"""GPU unit tests for SM90 persistent W4A16 MXFP4 fused MoE kernel (decode +
2-CTA prefill), M=0 Attn-DP idle safety, and deterministic auto-fallback."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.kernels.ops.moe.sm90_mxfp4_w4a16_moe import (
    Sm90Mxfp4XdecLayerState,
    _load_decode_module,
    _load_prefill_module,
    can_use_sm90_mxfp4_xdec,
    pack_mxfp4_weights,
    run_sm90_mxfp4_xdec_moe,
    select_expert_cap,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=180, stage="base-b-kernel-unit", runner_config="1-gpu-large")


def _dequant_mxfp4_ref(packed_u8: torch.Tensor, sf_u8: torch.Tensor) -> torch.Tensor:
    lut = torch.tensor(
        [
            0.0,
            0.5,
            1.0,
            1.5,
            2.0,
            3.0,
            4.0,
            6.0,
            -0.0,
            -0.5,
            -1.0,
            -1.5,
            -2.0,
            -3.0,
            -4.0,
            -6.0,
        ],
        device=packed_u8.device,
        dtype=torch.float32,
    )
    r, half_k = packed_u8.shape
    codes = torch.stack((packed_u8 & 15, packed_u8 >> 4), dim=-1).reshape(r, half_k * 2)
    vals = lut[codes.long()]
    scales = (
        (sf_u8.to(torch.int32) << 23).view(torch.float32).repeat_interleave(32, dim=1)
    )
    return vals * scales


def _ref_mxfp4_clamped_relu2_moe(
    *,
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    w1_u8: torch.Tensor,
    w1_s: torch.Tensor,
    w2_u8: torch.Tensor,
    w2_s: torch.Tensor,
    num_local_experts: int,
    routed_scaling_factor: float = 1.0,
) -> torch.Tensor:
    m, h = x.shape
    out = torch.zeros((m, h), device=x.device, dtype=torch.float32)
    x_f32 = x.float()
    for e in range(num_local_experts):
        mask = topk_ids == e
        if not mask.any():
            continue
        t_idx, k_idx = mask.nonzero(as_tuple=True)
        w1_f = _dequant_mxfp4_ref(w1_u8[e], w1_s[e])
        w2_f = _dequant_mxfp4_ref(w2_u8[e], w2_s[e])
        h1 = x_f32[t_idx] @ w1_f.t()
        c = (16.0 * torch.tanh(h1 / 16.0)).to(torch.bfloat16)
        act = torch.relu(c).square().to(torch.bfloat16).float()
        y = (act @ w2_f.t()).to(torch.bfloat16).float()
        w = topk_weights[t_idx, k_idx].float() * routed_scaling_factor
        out.index_add_(0, t_idx, y * w.unsqueeze(-1))
    return out.to(torch.bfloat16)


class TestSm90Mxfp4W4A16Moe(CustomTestCase):
    def _run_shape(
        self,
        hidden_size: int,
        intermediate_size: int,
        num_local_experts: int,
        batch_sizes: list[int],
    ) -> None:
        if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (
            9,
            0,
        ):
            self.skipTest("Requires Hopper SM90 GPU")

        torch.manual_seed(0)
        device = torch.device("cuda")
        w1_u8 = torch.randint(
            0,
            256,
            (num_local_experts, intermediate_size, hidden_size // 2),
            dtype=torch.uint8,
            device=device,
        )
        w1_s = torch.randint(
            118,
            128,
            (num_local_experts, intermediate_size, hidden_size // 32),
            dtype=torch.uint8,
            device=device,
        )
        w2_u8 = torch.randint(
            0,
            256,
            (num_local_experts, hidden_size, intermediate_size // 2),
            dtype=torch.uint8,
            device=device,
        )
        w2_s = torch.randint(
            118,
            128,
            (num_local_experts, hidden_size, intermediate_size // 32),
            dtype=torch.uint8,
            device=device,
        )

        w1_p, gs1 = pack_mxfp4_weights(
            weight_u8=w1_u8, scale_u8=w1_s, permute_g1_slab=True
        )
        w2_p, gs2 = pack_mxfp4_weights(weight_u8=w2_u8, scale_u8=w2_s)
        expert_cap, max_chunk_m = select_expert_cap(num_local_experts)
        decode_mod = _load_decode_module(hidden_size, intermediate_size, expert_cap)
        prefill_mod = _load_prefill_module(hidden_size, intermediate_size, expert_cap)
        state = Sm90Mxfp4XdecLayerState(
            w13_packed=w1_p,
            gs13=gs1,
            w2_packed=w2_p,
            gs2=gs2,
            num_local_experts=num_local_experts,
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            expert_cap=expert_cap,
            max_chunk_m=max_chunk_m,
            top_k=10,
            decode_mod=decode_mod,
            prefill_mod=prefill_mod,
        )

        for m in batch_sizes:
            x = (
                torch.randn((m, hidden_size), device=device, dtype=torch.bfloat16)
                * 0.25
            )
            if m == 0:
                topk_ids = torch.empty((0, 10), device=device, dtype=torch.int32)
                topk_weights = torch.empty((0, 10), device=device, dtype=torch.float32)
                out = run_sm90_mxfp4_xdec_moe(
                    state=state,
                    hidden_states=x,
                    topk_ids=topk_ids,
                    topk_weights=topk_weights,
                    routed_scaling_factor=1.0,
                )
                self.assertEqual(out.shape, (0, hidden_size))
                continue

            topk_ids = (
                torch.rand((m, num_local_experts), device=device)
                .topk(10, dim=-1)
                .indices.to(torch.int32)
            )
            # Exercise EP non-local experts (-1) on every 3rd slot when E < 512.
            if num_local_experts < 512:
                topk_ids[:, ::3] = -1
            topk_weights = torch.rand((m, 10), device=device, dtype=torch.float32)
            routed_scale = 1.25 if m == 4 else 1.0

            out = run_sm90_mxfp4_xdec_moe(
                state=state,
                hidden_states=x,
                topk_ids=topk_ids,
                topk_weights=topk_weights,
                routed_scaling_factor=routed_scale,
            )
            ref = _ref_mxfp4_clamped_relu2_moe(
                x=x,
                topk_ids=topk_ids,
                topk_weights=topk_weights,
                w1_u8=w1_u8,
                w1_s=w1_s,
                w2_u8=w2_u8,
                w2_s=w2_s,
                num_local_experts=num_local_experts,
                routed_scaling_factor=routed_scale,
            )
            cos = torch.nn.functional.cosine_similarity(
                out.float().flatten(), ref.float().flatten(), dim=0
            ).item()
            rel = (out.float() - ref.float()).abs().max().item() / (
                ref.float().abs().max().item() + 1e-6
            )
            self.assertGreater(cos, 0.9999, f"m={m}: cos={cos} rel={rel}")
            self.assertLess(rel, 0.015, f"m={m}: cos={cos} rel={rel}")

    def test_nano_shape_decode_chunked_and_prefill(self):
        self._run_shape(768, 4096, 512, [0, 1, 4, 16, 17, 64, 600, 1024])

    def test_flash_shape_decode_and_prefill(self):
        self._run_shape(1536, 7168, 64, [0, 1, 4, 16, 17, 64, 1024])

    def test_deterministic_auto_fallback_and_zero_dual_storage_gate(self):
        layer = torch.nn.Module()
        layer.moe_runner_config = SimpleNamespace(
            is_gated=False,
            activation="relu2",
            gemm1_clamp_limit=16.0,
            top_k=10,
            routed_scaling_factor=3.16,
        )
        layer.params_dtype = torch.bfloat16
        layer.with_bias = False
        layer.num_local_experts = 64
        layer.hidden_size = 1536
        layer.intermediate_size_per_partition = 7168

        with (
            patch(
                "sglang.kernels.ops.moe.sm90_mxfp4_w4a16_moe.batch_invariant_or_deterministic",
                return_value=True,
            ),
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(torch.cuda, "get_device_capability", return_value=(9, 0)),
        ):
            self.assertFalse(can_use_sm90_mxfp4_xdec(layer))

    def test_prefill_workspace_fixed_no_realloc_and_cg_bypass(self):
        from sglang.kernels.ops.moe import sm90_mxfp4_w4a16_moe as mod

        if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (
            9,
            0,
        ):
            self.skipTest("Requires Hopper SM90 GPU")

        device = torch.device("cuda")
        H, I, E, K = 768, 4096, 16, 4
        torch.manual_seed(1)
        w1_u8 = torch.randint(0, 256, (E, I, H // 2), dtype=torch.uint8, device=device)
        w1_s = torch.randint(
            118, 128, (E, I, H // 32), dtype=torch.uint8, device=device
        )
        w2_u8 = torch.randint(0, 256, (E, H, I // 2), dtype=torch.uint8, device=device)
        w2_s = torch.randint(
            118, 128, (E, H, I // 32), dtype=torch.uint8, device=device
        )
        w1_p, gs1 = pack_mxfp4_weights(
            weight_u8=w1_u8, scale_u8=w1_s, permute_g1_slab=True
        )
        w2_p, gs2 = pack_mxfp4_weights(weight_u8=w2_u8, scale_u8=w2_s)
        expert_cap, max_chunk_m = select_expert_cap(E)
        decode_mod = _load_decode_module(H, I, expert_cap)
        prefill_mod = _load_prefill_module(H, I, expert_cap)
        state = Sm90Mxfp4XdecLayerState(
            w13_packed=w1_p,
            gs13=gs1,
            w2_packed=w2_p,
            gs2=gs2,
            num_local_experts=E,
            hidden_size=H,
            intermediate_size=I,
            expert_cap=expert_cap,
            max_chunk_m=max_chunk_m,
            top_k=K,
            decode_mod=decode_mod,
            prefill_mod=prefill_mod,
        )
        ws_before = mod._get_prefill_workspace(
            device=device,
            prefill_mod=prefill_mod,
            hidden_size=H,
            intermediate_size=I,
            expert_cap=expert_cap,
            top_k=K,
            num_global_experts=state.num_global_experts,
        )
        dev_idx = (
            device.index if device.index is not None else torch.cuda.current_device()
        )
        key = (dev_idx, H, I, expert_cap, K, state.num_global_experts)
        ws_ptrs_before = tuple(
            t.data_ptr() for t in ws_before if isinstance(t, torch.Tensor)
        )

        # M > _PREFILL_MAX_M (8192 + 128 = 8320): must chunk without reallocating
        # or replacing the cached prefill workspace.
        M = mod._PREFILL_MAX_M + 128
        x = torch.randn(M, H, device=device, dtype=torch.bfloat16) * 0.2
        ids = torch.randint(0, E, (M, K), device=device, dtype=torch.int32)
        tw = torch.softmax(torch.randn(M, K, device=device, dtype=torch.float32), -1)
        out = run_sm90_mxfp4_xdec_moe(
            state=state, hidden_states=x, topk_ids=ids, topk_weights=tw
        )
        self.assertEqual(out.shape, (M, H))
        self.assertIs(mod._PREFILL_WS_CACHE[key], ws_before)
        ws_ptrs_after = tuple(
            t.data_ptr()
            for t in mod._PREFILL_WS_CACHE[key]
            if isinstance(t, torch.Tensor)
        )
        self.assertEqual(ws_ptrs_before, ws_ptrs_after)

        # During CUDA graph capture without a pre-allocated workspace, 2-CTA prefill
        # must be bypassed cleanly rather than allocating under capture.
        saved_ws = mod._PREFILL_WS_CACHE.pop(key, None)
        try:
            with (
                patch.object(
                    torch.cuda, "is_current_stream_capturing", return_value=True
                ),
                patch.object(
                    mod,
                    "_get_prefill_workspace",
                    side_effect=AssertionError(
                        "must not call prefill workspace during CG when uncached"
                    ),
                ),
            ):
                out_cg = run_sm90_mxfp4_xdec_moe(
                    state=state,
                    hidden_states=x[:1024],
                    topk_ids=ids[:1024],
                    topk_weights=tw[:1024],
                )
            self.assertEqual(out_cg.shape, (1024, H))
        finally:
            if saved_ws is not None:
                mod._PREFILL_WS_CACHE[key] = saved_ws


if __name__ == "__main__":
    unittest.main()
