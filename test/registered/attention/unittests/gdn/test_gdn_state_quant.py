"""Unit tests for Per-Row INT8 GDN recurrent state quantization."""

import os
import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

from sglang.kernels.ops.attention.fla.fused_recurrent import (
    fused_recurrent_gated_delta_rule_packed_decode,
    fused_recurrent_gdn_int8_packed_decode,
    gdn_gather_dequant_int8_ssm,
    gdn_quant_scatter_int8_ssm,
)
from sglang.kernels.ops.mamba.mamba_state_scatter_triton import (
    track_mamba_scale_all_layers,
)
from sglang.srt.configs.mamba_utils import (
    Mamba2CacheParams,
    Mamba2StateDType,
    Mamba2StateShape,
    get_gdn_state_quant_mode,
)
from sglang.srt.mem_cache.memory_pool import MambaPool
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=20, stage="base-b", runner_config="1-gpu-small")


def _quantize_int8(h_f32: torch.Tensor, scale_dtype: torch.dtype = torch.float32):
    row_max = h_f32.abs().amax(dim=-1).clamp_min(1e-12)
    h_scale = (row_max / 127.0).to(scale_dtype)
    inv_s = 1.0 / h_scale.float().unsqueeze(-1)
    h_q = (h_f32 * inv_s).round().clamp(-127.0, 127.0).to(torch.int8)
    return h_q, h_scale


def _dequantize_int8(h_q: torch.Tensor, h_scale: torch.Tensor):
    return h_q.float() * h_scale.float().unsqueeze(-1)


def _sqnr_db(ref: torch.Tensor, test: torch.Tensor) -> float:
    sig = ref.float().pow(2).sum().item()
    noise = (ref.float() - test.float()).pow(2).sum().item()
    if noise == 0.0:
        return 100.0
    return float(10.0 * torch.log10(torch.tensor(sig / max(noise, 1e-30))).item())


def _make_inputs(B: int, H: int, HV: int, K: int, V: int, seed: int = 42):
    g = torch.Generator(device="cuda").manual_seed(seed)
    qkv_dim = H * K + H * K + HV * V
    mixed_qkv = (
        torch.randn(B, qkv_dim, device="cuda", dtype=torch.bfloat16, generator=g) * 0.5
    )
    a = torch.randn(B, HV, device="cuda", dtype=torch.bfloat16, generator=g) * 0.3
    b = torch.randn(B, HV, device="cuda", dtype=torch.bfloat16, generator=g) * 0.3
    A_log = torch.randn(HV, device="cuda", dtype=torch.float32, generator=g) * 0.2 - 1.0
    dt_bias = torch.randn(HV, device="cuda", dtype=torch.bfloat16, generator=g) * 0.2
    return mixed_qkv, a, b, A_log, dt_bias


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class TestGDNStateQuantInt8(CustomTestCase):
    def _run_multistep_accuracy(self, H: int, HV: int, steps: int = 16):
        B, K, V, num_slots = 8, 128, 128, 16
        scale = K**-0.5

        gen = torch.Generator(device="cuda").manual_seed(123)
        row_scales = torch.exp(torch.linspace(-2.5, 2.5, V, device="cuda")).view(
            1, 1, V, 1
        )
        h_init = (
            torch.randn(
                num_slots, HV, V, K, device="cuda", dtype=torch.float32, generator=gen
            )
            * row_scales
        )

        h_ref = h_init.clone()
        h_q, h_scale = _quantize_int8(h_init, torch.float32)
        indices = torch.tensor(
            [0, 2, 4, 5, 7, 9, 11, 13], device="cuda", dtype=torch.int64
        )
        out_ref = torch.empty(B, 1, HV, V, device="cuda", dtype=torch.bfloat16)
        out_q = torch.empty(B, 1, HV, V, device="cuda", dtype=torch.bfloat16)

        for step in range(steps):
            mixed_qkv, a, b, A_log, dt_bias = _make_inputs(
                B, H, HV, K, V, seed=100 + step
            )
            fused_recurrent_gated_delta_rule_packed_decode(
                mixed_qkv=mixed_qkv,
                a=a,
                b=b,
                A_log=A_log,
                dt_bias=dt_bias,
                scale=scale,
                initial_state=h_ref,
                out=out_ref,
                ssm_state_indices=indices,
                use_qk_l2norm_in_kernel=True,
            )
            fused_recurrent_gdn_int8_packed_decode(
                mixed_qkv=mixed_qkv,
                a=a,
                b=b,
                A_log=A_log,
                dt_bias=dt_bias,
                scale=scale,
                h_q=h_q,
                h_scale=h_scale,
                out=out_q,
                ssm_state_indices=indices,
                use_qk_l2norm_in_kernel=True,
            )

        self.assertTrue(torch.isfinite(out_q).all().item())
        self.assertTrue(torch.isfinite(h_scale).all().item())
        out_sqnr = _sqnr_db(out_ref, out_q)
        cos = F.cosine_similarity(
            out_ref.float().flatten(), out_q.float().flatten(), dim=0
        ).item()
        h_deq = _dequantize_int8(h_q, h_scale)
        state_sqnr = _sqnr_db(h_ref[indices], h_deq[indices])

        self.assertGreater(out_sqnr, 30.0)
        self.assertGreater(state_sqnr, 30.0)
        self.assertGreater(cos, 0.999)

    def test_multistep_accuracy_gva_16_16(self):
        self._run_multistep_accuracy(H=16, HV=16, steps=16)

    def test_multistep_accuracy_gva_16_32(self):
        self._run_multistep_accuracy(H=16, HV=32, steps=16)

    def test_slow_decay_long_recursion_stability(self):
        """Regression guard ensuring FP32 per-row scale avoids BF16 decay lock-up on slow-decay heads (exp(g)~=0.999)."""
        B, H, HV, K, V, num_slots = 4, 16, 32, 128, 128, 8
        scale = K**-0.5
        gen = torch.Generator(device="cuda").manual_seed(77)
        row_scales = torch.exp(torch.linspace(-2.5, 2.5, V, device="cuda")).view(
            1, 1, V, 1
        )
        h_init = (
            torch.randn(
                num_slots, HV, V, K, device="cuda", dtype=torch.float32, generator=gen
            )
            * row_scales
        )
        h_ref = h_init.clone()
        h_q, h_scale = _quantize_int8(h_init, torch.float32)
        indices = torch.tensor([0, 1, 2, 3], device="cuda", dtype=torch.int64)
        out_ref = torch.empty(B, 1, HV, V, device="cuda", dtype=torch.bfloat16)
        out_q = torch.empty(B, 1, HV, V, device="cuda", dtype=torch.bfloat16)

        # Slow decay: exp(A_log) ~= 0.001, softplus(0.54) ~= 1.0 => exp(g) ~= 0.999
        A_log = torch.full((HV,), -6.9, device="cuda", dtype=torch.float32)
        dt_bias = torch.full((HV,), 0.54, device="cuda", dtype=torch.bfloat16)
        a = torch.zeros(B, HV, device="cuda", dtype=torch.bfloat16)
        b = torch.full((B, HV), -4.0, device="cuda", dtype=torch.bfloat16)
        qkv_dim = H * K + H * K + HV * V

        for step in range(1, 1025):
            g_step = torch.Generator(device="cuda").manual_seed(2000 + step)
            mixed_qkv = (
                torch.randn(
                    B, qkv_dim, device="cuda", dtype=torch.bfloat16, generator=g_step
                )
                * 0.005
            )
            mixed_qkv[:, : 2 * H * K] = (
                torch.randn(
                    B, 2 * H * K, device="cuda", dtype=torch.bfloat16, generator=g_step
                )
                * 0.5
            )
            fused_recurrent_gated_delta_rule_packed_decode(
                mixed_qkv, a, b, A_log, dt_bias, scale, h_ref, out_ref, indices, True
            )
            fused_recurrent_gdn_int8_packed_decode(
                mixed_qkv,
                a,
                b,
                A_log,
                dt_bias,
                scale,
                h_q,
                h_scale,
                out_q,
                indices,
                True,
            )

        h_deq = _dequantize_int8(h_q[indices], h_scale[indices])
        state_sqnr = _sqnr_db(h_ref[indices], h_deq)
        out_sqnr = _sqnr_db(out_ref, out_q)
        norm_ratio = (h_deq.norm() / h_ref[indices].norm()).item()

        self.assertGreater(state_sqnr, 20.0)
        self.assertGreater(out_sqnr, 20.0)
        self.assertAlmostEqual(norm_ratio, 1.0, delta=0.05)

    def test_padding_slot_and_cold_slot(self):
        B, H, HV, K, V, num_slots = 4, 16, 16, 128, 128, 8
        scale = K**-0.5
        mixed_qkv, a, b, A_log, dt_bias = _make_inputs(B, H, HV, K, V, seed=7)

        h_init = torch.zeros(num_slots, HV, V, K, device="cuda", dtype=torch.float32)
        h_init[1] = torch.randn(HV, V, K, device="cuda", dtype=torch.float32) * 0.2
        h_q, h_scale = _quantize_int8(h_init, torch.float32)
        h_q[0].zero_()
        h_scale[0].zero_()

        sentinel_q = h_q[5].clone()
        sentinel_s = h_scale[5].clone()
        indices = torch.tensor([0, 1, -1, -1], device="cuda", dtype=torch.int64)
        out = torch.full((B, 1, HV, V), 123.0, device="cuda", dtype=torch.bfloat16)

        fused_recurrent_gdn_int8_packed_decode(
            mixed_qkv=mixed_qkv,
            a=a,
            b=b,
            A_log=A_log,
            dt_bias=dt_bias,
            scale=scale,
            h_q=h_q,
            h_scale=h_scale,
            out=out,
            ssm_state_indices=indices,
            use_qk_l2norm_in_kernel=True,
        )

        self.assertTrue(torch.isfinite(out[:2]).all().item())
        self.assertTrue(torch.equal(out[2:], torch.zeros_like(out[2:])))
        self.assertTrue(torch.isfinite(h_scale[0]).all().item())
        self.assertTrue(torch.isfinite(h_scale[1]).all().item())
        self.assertTrue(torch.equal(h_q[5], sentinel_q))
        self.assertTrue(torch.equal(h_scale[5], sentinel_s))

        # Repeated dummy slot 0 + negative padding + live slot must not corrupt live slot.
        h_q_ref, h_s_ref = _quantize_int8(h_init, torch.float32)
        out_ref = torch.empty((1, 1, HV, V), device="cuda", dtype=torch.bfloat16)
        fused_recurrent_gdn_int8_packed_decode(
            mixed_qkv=mixed_qkv[1:2],
            a=a[1:2],
            b=b[1:2],
            A_log=A_log,
            dt_bias=dt_bias,
            scale=scale,
            h_q=h_q_ref,
            h_scale=h_s_ref,
            out=out_ref,
            ssm_state_indices=torch.tensor([1], device="cuda", dtype=torch.int64),
            use_qk_l2norm_in_kernel=True,
        )
        h_q_rep, h_s_rep = _quantize_int8(h_init, torch.float32)
        out_rep = torch.full((B, 1, HV, V), 99.0, device="cuda", dtype=torch.bfloat16)
        fused_recurrent_gdn_int8_packed_decode(
            mixed_qkv=mixed_qkv,
            a=a,
            b=b,
            A_log=A_log,
            dt_bias=dt_bias,
            scale=scale,
            h_q=h_q_rep,
            h_scale=h_s_rep,
            out=out_rep,
            ssm_state_indices=torch.tensor(
                [0, 1, 0, -1], device="cuda", dtype=torch.int64
            ),
            use_qk_l2norm_in_kernel=True,
        )
        self.assertTrue(torch.equal(out_rep[1:2], out_ref))
        self.assertTrue(torch.equal(out_rep[3:], torch.zeros_like(out_rep[3:])))
        self.assertTrue(torch.equal(h_q_rep[1], h_q_ref[1]))
        self.assertTrue(torch.equal(h_s_rep[1], h_s_ref[1]))

    def test_cuda_graph_replay(self):
        B, H, HV, K, V, num_slots = 4, 16, 32, 128, 128, 8
        scale = K**-0.5
        mixed_qkv, a, b, A_log, dt_bias = _make_inputs(B, H, HV, K, V, seed=99)
        h_init = (
            torch.randn(num_slots, HV, V, K, device="cuda", dtype=torch.float32) * 0.1
        )

        h_q_eager, h_s_eager = _quantize_int8(h_init, torch.float32)
        h_q_graph, h_s_graph = h_q_eager.clone(), h_s_eager.clone()
        indices = torch.tensor([0, 1, 2, 3], device="cuda", dtype=torch.int64)
        out_eager = torch.empty(B, 1, HV, V, device="cuda", dtype=torch.bfloat16)
        out_graph = torch.empty(B, 1, HV, V, device="cuda", dtype=torch.bfloat16)

        h_q_warm, h_s_warm = h_q_eager.clone(), h_s_eager.clone()
        fused_recurrent_gdn_int8_packed_decode(
            mixed_qkv=mixed_qkv,
            a=a,
            b=b,
            A_log=A_log,
            dt_bias=dt_bias,
            scale=scale,
            h_q=h_q_warm,
            h_scale=h_s_warm,
            out=out_eager,
            ssm_state_indices=indices,
            use_qk_l2norm_in_kernel=True,
        )
        torch.cuda.synchronize()

        for _ in range(2):
            fused_recurrent_gdn_int8_packed_decode(
                mixed_qkv=mixed_qkv,
                a=a,
                b=b,
                A_log=A_log,
                dt_bias=dt_bias,
                scale=scale,
                h_q=h_q_eager,
                h_scale=h_s_eager,
                out=out_eager,
                ssm_state_indices=indices,
                use_qk_l2norm_in_kernel=True,
            )

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            fused_recurrent_gdn_int8_packed_decode(
                mixed_qkv=mixed_qkv,
                a=a,
                b=b,
                A_log=A_log,
                dt_bias=dt_bias,
                scale=scale,
                h_q=h_q_graph,
                h_scale=h_s_graph,
                out=out_graph,
                ssm_state_indices=indices,
                use_qk_l2norm_in_kernel=True,
            )
        g.replay()
        g.replay()
        torch.cuda.synchronize()

        self.assertTrue(torch.equal(out_eager, out_graph))
        self.assertTrue(torch.equal(h_q_eager, h_q_graph))
        self.assertTrue(torch.equal(h_s_eager, h_s_graph))

    def test_mamba_pool_quant_gdn_gating_and_lifecycle(self):
        shape = Mamba2StateShape.create(
            tp_world_size=1,
            intermediate_size=2048,
            n_groups=1,
            num_heads=16,
            head_dim=128,
            state_size=128,
            conv_kernel=4,
        )
        # Non-GDN params (supports_int8_state_quant=False) MUST reject SGLANG_GDN_STATE_QUANT=int8
        non_gdn_params = Mamba2CacheParams(
            shape=shape,
            dtype=Mamba2StateDType(conv=torch.bfloat16, temporal=torch.float32),
            layers=[0, 1],
            supports_int8_state_quant=False,
        )
        with patch.dict(os.environ, {"SGLANG_GDN_STATE_QUANT": "int8"}):
            with self.assertRaises(ValueError):
                _ = non_gdn_params.mamba_cache_per_req
            with self.assertRaises(ValueError):
                MambaPool(
                    size=8,
                    spec_state_size=0,
                    cache_params=non_gdn_params,
                    mamba_layer_ids=[0, 1],
                    device="cuda",
                )

        # Invalid env value MUST raise ValueError
        with patch.dict(os.environ, {"SGLANG_GDN_STATE_QUANT": "int4"}):
            with self.assertRaises(ValueError):
                get_gdn_state_quant_mode()

        # GDN params (supports_int8_state_quant=True)
        gdn_params = Mamba2CacheParams(
            shape=shape,
            dtype=Mamba2StateDType(conv=torch.bfloat16, temporal=torch.float32),
            layers=[0, 1],
            supports_int8_state_quant=True,
        )
        with patch.dict(os.environ, {}, clear=False):
            os.environ.pop("SGLANG_GDN_STATE_QUANT", None)
            fp32_bytes = gdn_params.mamba_cache_per_req
            pool_off = MambaPool(
                size=8,
                spec_state_size=0,
                cache_params=gdn_params,
                mamba_layer_ids=[0, 1],
                device="cuda",
            )
            self.assertEqual(pool_off.mamba_cache.temporal.dtype, torch.float32)
            self.assertIsNone(pool_off.mamba_cache.temporal_scale)

        with patch.dict(os.environ, {"SGLANG_GDN_STATE_QUANT": "int8"}):
            int8_bytes = gdn_params.mamba_cache_per_req
            conv_bytes = sum(int(s[0] * s[1]) for s in shape.conv) * 2
            hv, v_dim, k_dim = shape.temporal
            self.assertEqual(
                int8_bytes, (conv_bytes + hv * v_dim * k_dim + hv * v_dim * 4) * 2
            )
            self.assertGreater(fp32_bytes / int8_bytes, 3.5)

            pool = MambaPool(
                size=8,
                spec_state_size=0,
                cache_params=gdn_params,
                mamba_layer_ids=[0, 1],
                device="cuda",
            )
            self.assertEqual(pool.mamba_cache.temporal.dtype, torch.int8)
            self.assertIsNotNone(pool.mamba_cache.temporal_scale)
            self.assertEqual(pool.mamba_cache.temporal_scale.dtype, torch.float32)
            self.assertEqual(pool.mamba_cache.temporal_scale.shape, (2, 9, 16, 128))

            pool.mamba_cache.temporal[:, 2].fill_(7)
            pool.mamba_cache.temporal_scale[:, 2].fill_(0.25)
            pool.mamba_cache.temporal_scale[:, 3].fill_(float("nan"))

            pool.clear_slots(torch.tensor([3], device="cuda", dtype=torch.int64))
            self.assertTrue(
                torch.isfinite(pool.mamba_cache.temporal_scale[:, 3]).all().item()
            )
            self.assertTrue((pool.mamba_cache.temporal_scale[:, 3] == 0).all().item())

            pool.copy_from(
                torch.tensor([2], device="cuda", dtype=torch.int64),
                torch.tensor([5], device="cuda", dtype=torch.int64),
            )
            self.assertTrue(
                torch.equal(
                    pool.mamba_cache.temporal[:, 5], pool.mamba_cache.temporal[:, 2]
                )
            )
            self.assertTrue(
                torch.equal(
                    pool.mamba_cache.temporal_scale[:, 5],
                    pool.mamba_cache.temporal_scale[:, 2],
                )
            )

            # Scale-only tracking kernel test
            pool.mamba_cache.temporal_scale[:, 6].zero_()
            track_mamba_scale_all_layers(
                pool.mamba_cache.temporal_scale,
                torch.tensor([2, 3], device="cuda", dtype=torch.int64),
                torch.tensor([True, False], device="cuda", dtype=torch.bool),
                torch.tensor([6, 7], device="cuda", dtype=torch.int64),
                batch_size=2,
            )
            self.assertTrue(
                torch.equal(
                    pool.mamba_cache.temporal_scale[:, 6],
                    pool.mamba_cache.temporal_scale[:, 2],
                )
            )

    def test_kernel_input_validation(self):
        B, H, HV, K, V = 2, 16, 32, 128, 128
        mixed_qkv, a, b, A_log, dt_bias = _make_inputs(B, H, HV, K, V, seed=5)
        h_q = torch.zeros(4, HV, V, K, device="cuda", dtype=torch.int8)
        h_scale = torch.ones(4, HV, V, device="cuda", dtype=torch.float32)
        out = torch.empty(B, 1, HV, V, device="cuda", dtype=torch.bfloat16)
        idx = torch.tensor([0, 1], device="cuda", dtype=torch.int64)

        with self.assertRaises(ValueError):
            fused_recurrent_gdn_int8_packed_decode(
                mixed_qkv,
                a,
                b,
                A_log,
                dt_bias,
                K**-0.5,
                h_q.to(torch.float32),
                h_scale,
                out,
                idx,
            )
        with self.assertRaises(ValueError):
            fused_recurrent_gdn_int8_packed_decode(
                mixed_qkv,
                a,
                b,
                A_log,
                dt_bias,
                K**-0.5,
                h_q,
                h_scale.to(torch.float16),
                out,
                idx,
            )

        # Additional tightened validations: out shape, indices dtype/len, A_log/dt_bias, strides
        with self.assertRaises(ValueError):
            fused_recurrent_gdn_int8_packed_decode(
                mixed_qkv,
                a,
                b,
                A_log,
                dt_bias,
                K**-0.5,
                h_q,
                h_scale,
                torch.empty(B, HV, V + 1, device="cuda", dtype=torch.bfloat16),
                idx,
            )
        with self.assertRaises(ValueError):
            fused_recurrent_gdn_int8_packed_decode(
                mixed_qkv,
                a,
                b,
                A_log,
                dt_bias,
                K**-0.5,
                h_q,
                h_scale,
                out,
                idx.to(torch.float32),
            )
        with self.assertRaises(ValueError):
            fused_recurrent_gdn_int8_packed_decode(
                mixed_qkv,
                a,
                b,
                A_log[:-1],
                dt_bias,
                K**-0.5,
                h_q,
                h_scale,
                out,
                idx,
            )
        with self.assertRaises(ValueError):
            fused_recurrent_gdn_int8_packed_decode(
                mixed_qkv,
                a.transpose(0, 1).contiguous().transpose(0, 1),
                b,
                A_log,
                dt_bias,
                K**-0.5,
                h_q,
                h_scale,
                out,
                idx,
            )
        with self.assertRaises(ValueError):
            fused_recurrent_gdn_int8_packed_decode(
                mixed_qkv,
                a,
                b,
                A_log,
                dt_bias,
                K**-0.5,
                h_q.transpose(-1, -2),
                h_scale,
                out,
                idx,
            )

    def test_fused_prefill_bridge_mixed_slots_and_no_live_slot_corruption(self):
        """Mixed valid + cold (-1) + dummy (0) batch must never corrupt slot 0 or live slot size."""
        num_slots = 8  # slots 1..7 are live; slot 0 is reserved dummy padding
        HV, V, K = 8, 64, 64
        torch.manual_seed(42)

        h_q = torch.randint(
            -100, 100, (num_slots, HV, V, K), device="cuda", dtype=torch.int8
        )
        h_scale = (
            torch.rand(num_slots, HV, V, device="cuda", dtype=torch.float32) * 0.05
            + 0.01
        )

        # Snapshot slot 0 (dummy), slot 3 (untouched live), and slot 7 (last live slot == shape[0]-1!)
        slot0_q_before = h_q[0].clone()
        slot0_s_before = h_scale[0].clone()
        slot3_q_before = h_q[3].clone()
        slot3_s_before = h_scale[3].clone()
        last_slot = num_slots - 1
        last_q_before = h_q[last_slot].clone()
        last_s_before = h_scale[last_slot].clone()

        # Batch mixes: valid hit (2), invalid (-1), dummy (0), valid hit (5)
        cache_indices = torch.tensor([2, -1, 0, 5], device="cuda", dtype=torch.int32)
        scratch = torch.full((4, HV, V, K), 999.0, device="cuda", dtype=torch.float32)

        gdn_gather_dequant_int8_ssm(h_q, h_scale, cache_indices, scratch)

        # Cold (-1) and dummy (0) rows must be exact zeros
        self.assertTrue(torch.equal(scratch[1], torch.zeros_like(scratch[1])))
        self.assertTrue(torch.equal(scratch[2], torch.zeros_like(scratch[2])))
        # Valid rows must match exact dequantization
        ref2 = h_q[2].float() * h_scale[2].unsqueeze(-1)
        ref5 = h_q[5].float() * h_scale[5].unsqueeze(-1)
        self.assertTrue(torch.allclose(scratch[0], ref2, atol=1e-6))
        self.assertTrue(torch.allclose(scratch[3], ref5, atol=1e-6))

        # Mutate ALL 4 scratch rows (including invalid rows!) and scatter back
        updated = torch.randn(4, HV, V, K, device="cuda", dtype=torch.float32)
        gdn_quant_scatter_int8_ssm(updated, h_q, h_scale, cache_indices)

        # Slot 0, untouched slot 3, AND last live slot (shape[0]-1) must be 100% untouched!
        self.assertTrue(torch.equal(h_q[0], slot0_q_before))
        self.assertTrue(torch.equal(h_scale[0], slot0_s_before))
        self.assertTrue(torch.equal(h_q[3], slot3_q_before))
        self.assertTrue(torch.equal(h_scale[3], slot3_s_before))
        self.assertTrue(torch.equal(h_q[last_slot], last_q_before))
        self.assertTrue(torch.equal(h_scale[last_slot], last_s_before))

        # Valid slots (2 and 5) must round-trip accurately
        for row_i, slot_i in [(0, 2), (3, 5)]:
            deq = h_q[slot_i].float() * h_scale[slot_i].unsqueeze(-1)
            cos = torch.nn.functional.cosine_similarity(
                deq.flatten(), updated[row_i].flatten(), dim=0
            ).item()
            self.assertGreater(cos, 0.999)

    def test_fused_prefill_bridge_multichunk_continuity(self):
        """Two-chunk prefill via INT8 bridge must closely match single-pass FP32 reference."""
        from sglang.kernels.ops.attention.fla.chunk import chunk_gated_delta_rule

        torch.manual_seed(123)
        H, HV, K, V = 4, 8, 64, 64
        T1, T2 = 64, 64
        T = T1 + T2

        q = torch.randn(1, T, H, K, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(1, T, H, K, device="cuda", dtype=torch.bfloat16)
        v = torch.randn(1, T, HV, V, device="cuda", dtype=torch.bfloat16)
        g = -torch.rand(1, T, HV, device="cuda", dtype=torch.float32) * 0.1
        beta = torch.sigmoid(torch.randn(1, T, HV, device="cuda", dtype=torch.float32))

        # Reference: single-pass FP32
        h_ref = torch.zeros(1, HV, V, K, device="cuda", dtype=torch.float32)
        zero_idx = torch.tensor([0], device="cuda", dtype=torch.int64)
        o_ref, _, _ = chunk_gated_delta_rule(
            q=q,
            k=k,
            v=v,
            g=g,
            beta=beta,
            initial_state=h_ref,
            initial_state_indices=zero_idx,
            cu_seqlens=torch.tensor([0, T], device="cuda", dtype=torch.int64),
            use_qk_l2norm_in_kernel=True,
            inplace_update=True,
        )

        # Two-chunk prefill bridged through INT8 pool (slot 1)
        h_q = torch.zeros(4, HV, V, K, device="cuda", dtype=torch.int8)
        h_scale = torch.zeros(4, HV, V, device="cuda", dtype=torch.float32)
        scratch = torch.empty(1, HV, V, K, device="cuda", dtype=torch.float32)
        slot_idx = torch.tensor([1], device="cuda", dtype=torch.int64)

        # Chunk 1: cold -> bridge scatter
        gdn_gather_dequant_int8_ssm(h_q, h_scale, slot_idx, scratch)
        o1, _, _ = chunk_gated_delta_rule(
            q=q[:, :T1],
            k=k[:, :T1],
            v=v[:, :T1],
            g=g[:, :T1],
            beta=beta[:, :T1],
            initial_state=scratch,
            initial_state_indices=zero_idx,
            cu_seqlens=torch.tensor([0, T1], device="cuda", dtype=torch.int64),
            use_qk_l2norm_in_kernel=True,
            inplace_update=True,
        )
        gdn_quant_scatter_int8_ssm(scratch, h_q, h_scale, slot_idx)

        # Chunk 2: gather-dequant -> extend -> scatter
        gdn_gather_dequant_int8_ssm(h_q, h_scale, slot_idx, scratch)
        o2, _, _ = chunk_gated_delta_rule(
            q=q[:, T1:],
            k=k[:, T1:],
            v=v[:, T1:],
            g=g[:, T1:],
            beta=beta[:, T1:],
            initial_state=scratch,
            initial_state_indices=zero_idx,
            cu_seqlens=torch.tensor([0, T2], device="cuda", dtype=torch.int64),
            use_qk_l2norm_in_kernel=True,
            inplace_update=True,
        )
        gdn_quant_scatter_int8_ssm(scratch, h_q, h_scale, slot_idx)
        h2 = scratch

        o_chunked = torch.cat([o1, o2], dim=1)
        cos_o = torch.nn.functional.cosine_similarity(
            o_chunked.float().flatten(), o_ref.float().flatten(), dim=0
        ).item()
        cos_h = torch.nn.functional.cosine_similarity(
            h2.float().flatten(), h_ref.float().flatten(), dim=0
        ).item()
        self.assertGreater(cos_o, 0.998)
        self.assertGreater(cos_h, 0.998)

    def test_mamba_pool_slot_sibling_lifecycle_and_track_extend(self):
        """Verify temporal_scale sibling handles cpu copy/load, transfer entries, replay, and extend tracking."""
        from types import SimpleNamespace

        from sglang.kernels.ops.mamba.mamba_state_scatter_triton import (
            track_mamba_scale_if_needed,
        )
        from sglang.srt.configs.mamba_utils import Mamba2CacheParams, Mamba2StateShape
        from sglang.srt.environ import envs
        from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
            MambaAttnBackendBase,
        )
        from sglang.srt.mem_cache.memory_pool import MambaPool

        shape = Mamba2StateShape.create(
            tp_world_size=1,
            intermediate_size=128,
            n_groups=2,
            num_heads=4,
            head_dim=32,
            state_size=32,
            conv_kernel=4,
        )
        gdn_params = Mamba2CacheParams(
            shape=shape, layers=[0, 1], supports_int8_state_quant=True
        )
        with envs.SGLANG_GDN_STATE_QUANT.override("int8"):
            pool = MambaPool(
                size=8,
                spec_state_size=0,
                cache_params=gdn_params,
                mamba_layer_ids=[0, 1],
                device="cuda",
            )
            # Registered as a slot sibling (exactly once)
            self.assertEqual(len(pool._slot_siblings), 1)
            transfer_entries = list(pool._iter_transfer_state_entries())
            scale_entries = [e for e in transfer_entries if e[0] == "temporal_scale"]
            # Exactly one temporal_scale entry per layer (no duplication)
            self.assertEqual(len(scale_entries), 2)

            # DevicePoolInfo includes temporal_scale in extra_checkpoint_buffers
            infos = pool.get_device_pool_infos()
            self.assertEqual(len(infos[0].buffer_info.extra_checkpoint_buffers), 2)

            # Populate slot 2 and verify get_cpu_copy / load_cpu_copy round-trip
            pool.mamba_cache.temporal[:, 2].fill_(42)
            pool.mamba_cache.temporal_scale[:, 2].fill_(0.25)
            idx2 = torch.tensor([2], device="cuda", dtype=torch.int64)
            idx4 = torch.tensor([4], device="cuda", dtype=torch.int64)
            cpu_copy = pool.get_cpu_copy(idx2)
            pool.clear_slots(idx4)
            self.assertTrue(torch.all(pool.mamba_cache.temporal_scale[:, 4] == 0))
            pool.load_cpu_copy(cpu_copy, idx4)
            self.assertTrue(
                torch.equal(
                    pool.mamba_cache.temporal[:, 4], pool.mamba_cache.temporal[:, 2]
                )
            )
            self.assertTrue(
                torch.equal(
                    pool.mamba_cache.temporal_scale[:, 4],
                    pool.mamba_cache.temporal_scale[:, 2],
                )
            )

            # Single-layer scale tracking kernel
            pool.mamba_cache.temporal_scale[0, 5].zero_()
            track_mamba_scale_if_needed(
                pool.mamba_cache.temporal_scale[0],
                torch.tensor([2, 3], device="cuda", dtype=torch.int64),
                torch.tensor([True, False], device="cuda", dtype=torch.bool),
                torch.tensor([5, 6], device="cuda", dtype=torch.int64),
                batch_size=2,
            )
            self.assertTrue(
                torch.equal(
                    pool.mamba_cache.temporal_scale[0, 5],
                    pool.mamba_cache.temporal_scale[0, 2],
                )
            )

            # _track_mamba_state_extend: h_track_buf + recompute + final branches
            ssm_l0 = pool.mamba_cache.temporal[0]
            scale_l0 = pool.mamba_cache.temporal_scale[0]
            HV, V, K = ssm_l0.shape[1:]
            h_track_buf = torch.randn(2, HV, V, K, device="cuda", dtype=torch.float32)
            recomp_states = torch.randn(
                1, 1, HV, V, K, device="cuda", dtype=torch.float32
            )
            fake_meta = SimpleNamespace(
                has_mamba_track_mask=True,
                track_ssm_h_src=torch.tensor([0], device="cuda", dtype=torch.int64),
                track_ssm_h_batch_src=torch.tensor(
                    [0], device="cuda", dtype=torch.int64
                ),
                track_ssm_h_dst=torch.tensor([6], device="cuda", dtype=torch.int64),
                track_ssm_recompute_dst=torch.tensor(
                    [7], device="cuda", dtype=torch.int64
                ),
                track_ssm_final_src=torch.tensor([2], device="cuda", dtype=torch.int64),
                track_ssm_final_dst=torch.tensor([8], device="cuda", dtype=torch.int64),
            )
            dummy_backend = SimpleNamespace(
                _quantize_gdn_state_int8_into_pool=MambaAttnBackendBase._quantize_gdn_state_int8_into_pool
            )
            MambaAttnBackendBase._track_mamba_state_extend(
                dummy_backend,
                forward_batch=SimpleNamespace(),
                h=None,
                ssm_states=ssm_l0,
                forward_metadata=fake_meta,
                track_states=recomp_states,
                h_track_buf=h_track_buf,
                ssm_scales=scale_l0,
            )
            # Check h_track_buf -> slot 6
            deq6 = ssm_l0[6].float() * scale_l0[6].unsqueeze(-1)
            cos6 = torch.nn.functional.cosine_similarity(
                deq6.flatten(), h_track_buf[0].flatten(), dim=0
            ).item()
            self.assertGreater(cos6, 0.999)
            # Check recompute -> slot 7
            deq7 = ssm_l0[7].float() * scale_l0[7].unsqueeze(-1)
            cos7 = torch.nn.functional.cosine_similarity(
                deq7.flatten(), recomp_states[0, 0].flatten(), dim=0
            ).item()
            self.assertGreater(cos7, 0.999)
            # Check final copy 2 -> 8
            self.assertTrue(torch.equal(ssm_l0[8], ssm_l0[2]))
            self.assertTrue(torch.equal(scale_l0[8], scale_l0[2]))

    def test_attention_hook_fail_fast_guards(self):
        """Every unsupported flag combination with SGLANG_GDN_STATE_QUANT=int8 must raise ValueError."""
        from unittest.mock import patch

        from sglang.srt.arg_groups.attention_hook import handle_linear_attn_backend
        from sglang.srt.environ import envs
        from sglang.srt.server_args import ServerArgs

        def _make_args(**overrides):
            args = ServerArgs(model_path="dummy")
            args.linear_attn_decode_backend = "triton"
            args.linear_attn_prefill_backend = "triton"
            for k, v in overrides.items():
                setattr(args, k, v)
            return args

        with envs.SGLANG_GDN_STATE_QUANT.override("int8"):
            # Valid baseline passes
            with envs.SGLANG_ENABLE_GDN_PREFILL_GRAPH_EXTEND.override(False):
                handle_linear_attn_backend(_make_args())

            # Aux hidden-state capture mode uses --speculative-algorithm EAGLE3 only
            # as a capture convention; handle_aux_hidden_state_capture resolves
            # cfg.speculative_algorithm to None while leaving the raw CLI field set.
            from sglang.srt.arg_groups.validation_hook import (
                handle_aux_hidden_state_capture,
            )

            with envs.SGLANG_ENABLE_GDN_PREFILL_GRAPH_EXTEND.override(False):
                aux_args = _make_args(
                    enable_return_aux_hidden_states=True,
                    speculative_algorithm="EAGLE3",
                )
                handle_aux_hidden_state_capture(aux_args)
                handle_linear_attn_backend(aux_args)

            # Unsupported flag combinations
            bad_cases = [
                {"linear_attn_decode_backend": "flashinfer"},
                {"enable_linear_replayssm": True},
                {"enable_linear_replayssm_spec": True},
                {"disaggregation_mode": "prefill"},
                {"enable_hierarchical_cache": True},
                {"enable_unified_memory": True},
                {"enable_lmcache": True},
                {"radix_cache_backend": "mooncake"},
                {"enable_mis": True},
                {"speculative_algorithm": "EAGLE"},
                {"enable_int8_mamba_checkpoint": True},
                {"enable_deterministic_inference": True},
                {"enable_unified_cache_external_linker": True},
            ]
            with envs.SGLANG_ENABLE_GDN_PREFILL_GRAPH_EXTEND.override(False):
                for case in bad_cases:
                    with self.subTest(case=case):
                        with self.assertRaises(ValueError):
                            handle_linear_attn_backend(_make_args(**case))

            # Explicit SGLANG_ENABLE_GDN_PREFILL_GRAPH_EXTEND=True must raise
            with envs.SGLANG_ENABLE_GDN_PREFILL_GRAPH_EXTEND.override(True):
                with self.assertRaises(ValueError):
                    handle_linear_attn_backend(_make_args())

            # Non-CUDA platform must raise
            with envs.SGLANG_ENABLE_GDN_PREFILL_GRAPH_EXTEND.override(False):
                with patch(
                    "sglang.srt.arg_groups.attention_hook.get_platform"
                ) as mock_plat:
                    mock_plat.return_value.is_cuda = False
                    mock_plat.return_value.is_hip = False
                    mock_plat.return_value.is_npu = False
                    mock_plat.return_value.is_cpu = False
                    with self.assertRaises(ValueError):
                        handle_linear_attn_backend(_make_args())

    def test_tiny_row_scale_inv_s_consistency(self):
        """Rows with row_max <= 1e-10 must use the same stored scale for encode and decode."""
        HV, V, K, num_slots = 4, 16, 128, 4
        h_q = torch.zeros(num_slots, HV, V, K, device="cuda", dtype=torch.int8)
        h_s = torch.zeros(num_slots, HV, V, device="cuda", dtype=torch.float32)
        src = torch.zeros(1, HV, V, K, device="cuda", dtype=torch.float32)
        src[0, :, :, 0] = 1e-11
        src[0, :, :, 1] = -5e-12
        idx = torch.tensor([1], device="cuda", dtype=torch.int64)

        gdn_quant_scatter_int8_ssm(src_f32=src, h_q=h_q, h_scale=h_s, cache_indices=idx)
        deq = torch.empty_like(src)
        gdn_gather_dequant_int8_ssm(h_q=h_q, h_scale=h_s, cache_indices=idx, out=deq)
        # Peak should quantize to 127 and reconstruct accurately (~1e-11), not 0.079x.
        self.assertEqual(int(h_q[1, 0, 0, 0].item()), 127)
        torch.testing.assert_close(
            deq[0, :, :, 0], src[0, :, :, 0], rtol=1e-2, atol=1e-14
        )

    def test_prefill_bridge_slot0_sink_flashinfer_and_triton(self):
        """Verify scratch row-0 dummy sink preserves first live request under FlashInfer
        state_pool_io (live_rows = indices > 0) for both B=1 and mixed-padding batches.
        (Exercises FlashInfer pool-IO contract; full production Triton forward_extend ->
        forward_decode wiring is tested in test_real_backend_extend_to_decode_roundtrip.)"""
        from sglang.srt.layers.attention.linear.kernels.state_pool_io import (
            gather_pool_states,
            scatter_pool_states,
        )

        H, HV, K, V, num_slots = 4, 8, 128, 128, 24
        torch.manual_seed(2026)
        h_init = torch.zeros(num_slots, HV, V, K, device="cuda", dtype=torch.float32)
        h_init[17] = torch.randn(HV, V, K, device="cuda", dtype=torch.float32) * 0.25
        h_init[21] = torch.randn(HV, V, K, device="cuda", dtype=torch.float32) * 0.25

        from types import SimpleNamespace

        from sglang.srt.layers.attention.linear.gdn_backend import GDNAttnBackend

        backend = object.__new__(GDNAttnBackend)
        backend.req_to_token_pool = SimpleNamespace(size=64)
        backend._ext_ssm_scratch = None

        for case_name, raw_slots in (
            ("single_unpadded_b1", [17]),
            ("mixed_with_padding", [17, -1, 21]),
        ):
            with self.subTest(case=case_name):
                h_q, h_s = _quantize_int8(h_init, torch.float32)
                cache_indices = torch.tensor(
                    raw_slots, device="cuda", dtype=torch.int64
                )
                ext_ssm_buf, ext_cache_indices = backend._prepare_int8_extend_bridge(
                    ssm_states=h_q,
                    ssm_scales=h_s,
                    cache_indices=cache_indices,
                )

                # Simulate FlashInfer's exact state pool IO (indices > 0 are live).
                safe_idx, live_rows, gathered = gather_pool_states(
                    ext_ssm_buf, ext_cache_indices
                )
                # First live request (slot 17) must NOT be zeroed!
                self.assertTrue(bool(live_rows[0].item()))
                self.assertGreater(gathered[0].abs().max().item(), 0.05)

                # Apply a simple deterministic state update and scatter back via FlashInfer IO.
                updated = gathered * 0.9 + 0.05
                scatter_pool_states(ext_ssm_buf, safe_idx, live_rows, updated)
                gdn_quant_scatter_int8_ssm(
                    src_f32=ext_ssm_buf[1:],
                    h_q=h_q,
                    h_scale=h_s,
                    cache_indices=cache_indices,
                )

                # Verify slot 17 holds the updated state (NOT zeros) and subsequent decode works.
                deq_17 = h_q[17].float() * h_s[17].unsqueeze(-1)
                expected_17 = h_init[17] * 0.9 + 0.05
                cos = torch.nn.functional.cosine_similarity(
                    deq_17.flatten(), expected_17.flatten(), dim=0
                ).item()
                self.assertGreater(cos, 0.999)
                self.assertTrue(torch.equal(h_q[0], torch.zeros_like(h_q[0])))

                # Subsequent INT8 decode step on slot 17 must match FP32 decode closely.
                mixed_qkv, a, b, A_log, dt_bias = _make_inputs(1, H, HV, K, V, seed=31)
                h_fp32 = torch.zeros(
                    num_slots, HV, V, K, device="cuda", dtype=torch.float32
                )
                h_fp32[17].copy_(expected_17)
                o_ref = torch.empty((1, 1, HV, V), device="cuda", dtype=torch.bfloat16)
                o_i8 = torch.empty_like(o_ref)
                idx17 = torch.tensor([17], device="cuda", dtype=torch.int64)
                fused_recurrent_gated_delta_rule_packed_decode(
                    mixed_qkv,
                    a,
                    b,
                    A_log,
                    dt_bias,
                    K**-0.5,
                    h_fp32,
                    o_ref,
                    idx17,
                    use_qk_l2norm_in_kernel=True,
                )
                fused_recurrent_gdn_int8_packed_decode(
                    mixed_qkv,
                    a,
                    b,
                    A_log,
                    dt_bias,
                    K**-0.5,
                    h_q,
                    h_s,
                    o_i8,
                    idx17,
                    use_qk_l2norm_in_kernel=True,
                )
                out_cos = torch.nn.functional.cosine_similarity(
                    o_ref.float().flatten(), o_i8.float().flatten(), dim=0
                ).item()
                self.assertGreater(out_cos, 0.995)

    def test_prewarm_flashinfer_extend_uses_fp32_for_int8_pool(self):
        """FlashInfer prewarm must receive float32 (matching the FP32 extend scratch),
        never int8, so SM100 does not fail at startup."""
        from types import SimpleNamespace
        from unittest.mock import patch

        from sglang.srt.layers.attention.linear.gdn_backend import GDNAttnBackend
        from sglang.srt.layers.attention.linear.kernels.gdn_flashinfer import (
            FlashInferGDNKernel,
        )

        class _FakeFIKernel(FlashInferGDNKernel):
            def __init__(self):
                self.seen_dtypes = []

            def prewarm_extend(self, **kwargs):
                self.seen_dtypes.append(kwargs["pool_state_dtype"])
                return 1

        for case_name, temporal_dtype, has_scale, expected_dtype in (
            ("int8_pool_passes_fp32", torch.int8, True, torch.float32),
            ("bf16_pool_passes_bf16", torch.bfloat16, False, torch.bfloat16),
        ):
            with self.subTest(case=case_name):
                fake_kernel = _FakeFIKernel()
                backend = object.__new__(GDNAttnBackend)
                backend.kernel_dispatcher = SimpleNamespace(extend_kernel=fake_kernel)
                backend._model_runner = SimpleNamespace(dtype=torch.bfloat16)
                backend.device = "cuda"
                backend.state_pool = SimpleNamespace(
                    mamba_cache=SimpleNamespace(
                        temporal=torch.empty((2, 4, 4, 4), dtype=temporal_dtype),
                        temporal_scale=(
                            torch.empty((2, 4, 4), dtype=torch.float32)
                            if has_scale
                            else None
                        ),
                    )
                )
                with patch(
                    "sglang.srt.layers.attention.linear.gdn_backend.get_exec",
                    return_value=SimpleNamespace(
                        mamba=SimpleNamespace(enable_mamba_extra_buffer=False)
                    ),
                ):
                    from sglang.srt.layers.radix_linear_attention import (
                        RadixLinearAttention,
                    )

                    fake_layer = object.__new__(RadixLinearAttention)
                    fake_layer.num_q_heads = 16
                    fake_layer.num_v_heads = 32
                    fake_layer.head_k_dim = 128
                    fake_layer.head_v_dim = 128
                    fake_model = SimpleNamespace(modules=lambda: [fake_layer])
                    backend.prewarm_flashinfer_extend(fake_model)
                self.assertEqual(fake_kernel.seen_dtypes, [expected_dtype])

    def test_real_backend_extend_to_decode_roundtrip(self):
        """End-to-end production GDNAttnBackend.forward_extend() x2 -> forward_decode() x1
        regression test with non-contiguous physical slots, swapped batch order, padding
        row, and untouched sentinel slot against an independent FP32 reference."""
        from types import SimpleNamespace

        from sglang.srt.layers.attention.linear.gdn_backend import (
            GDNAttnBackend,
            GDNKernelDispatcher,
        )
        from sglang.srt.layers.attention.linear.utils import LinearAttnKernelBackend

        # Small CI-friendly dims; physical slots 3 & 1 fit within scratch rows [0..3]
        # so regressing ext_cache_indices -> physical cache_indices causes a clean
        # numerical mismatch (state swap) rather than an out-of-bounds CUDA fault.
        H, HV, K, V, num_slots = 4, 8, 64, 64, 8
        qkv_dim = H * K + H * K + HV * V
        conv_width = 4
        device = "cuda"

        torch.manual_seed(2027)
        h_init = torch.zeros(num_slots, HV, V, K, device=device, dtype=torch.float32)
        h_init[3] = (
            torch.randn(HV, V, K, device=device, dtype=torch.float32) * 0.4 + 0.15
        )
        h_init[1] = (
            torch.randn(HV, V, K, device=device, dtype=torch.float32) * 0.4 - 0.15
        )
        # Sentinel slot 5: must remain byte-identical (INT8 + FP32 scale) throughout.
        h_init[5] = torch.randn(HV, V, K, device=device, dtype=torch.float32) * 0.3

        h_q, h_s = _quantize_int8(h_init, torch.float32)
        h_fp32 = h_init.clone()
        sentinel_q_orig = h_q[5].clone()
        sentinel_s_orig = h_s[5].clone()

        conv_init = (
            torch.randn(
                num_slots, qkv_dim, conv_width - 1, device=device, dtype=torch.bfloat16
            )
            * 0.1
        )
        conv_i8 = conv_init.clone()
        conv_fp32 = conv_init.clone()

        layer = SimpleNamespace(
            layer_id=0,
            num_q_heads=H,
            num_k_heads=H,
            num_v_heads=HV,
            head_q_dim=K,
            head_k_dim=K,
            head_v_dim=V,
            q_dim=H * K,
            k_dim=H * K,
            v_dim=HV * V,
            conv_weights=torch.randn(
                qkv_dim, conv_width, device=device, dtype=torch.bfloat16
            )
            * 0.1,
            bias=None,
            activation="silu",
            A_log=torch.randn(HV, device=device, dtype=torch.float32) * 0.2 - 1.0,
            dt_bias=torch.randn(HV, device=device, dtype=torch.bfloat16) * 0.2,
        )

        dispatcher = GDNKernelDispatcher(
            decode_backend=LinearAttnKernelBackend.TRITON,
            prefill_backend=LinearAttnKernelBackend.TRITON,
            verify_backend=LinearAttnKernelBackend.TRITON,
        )

        def _make_backend(conv_buf, ssm_buf, scale_buf):
            be = object.__new__(GDNAttnBackend)
            be.prefill_graph_metadata = None
            be.mis_metadata = None
            be.requires_contiguous_prefill_state = False
            be._use_strided_target_verify_qkv = False
            be.kernel_prefill_metadata = None
            be.req_to_token_pool = SimpleNamespace(size=16)
            be._ext_ssm_scratch = None
            be.kernel_dispatcher = dispatcher
            layer_cache = SimpleNamespace(
                conv=[conv_buf],
                temporal=ssm_buf,
                temporal_scale=scale_buf,
                replayssm_d=None,
                replayssm_k=None,
                replayssm_g=None,
            )
            be.state_layer_cache = lambda _layer_id, lc=layer_cache: lc
            be._track_mamba_state_decode = lambda *args, **kwargs: None
            return be

        be_i8 = _make_backend(conv_i8, h_q, h_s)
        be_fp32 = _make_backend(conv_fp32, h_fp32, None)

        def _run_extend(slots, seq_lens, prefix_lens, seed):
            total_toks = sum(seq_lens)
            mixed_qkv, a, b, _, _ = _make_inputs(total_toks, H, HV, K, V, seed=seed)
            cu = [0]
            for sl in seq_lens:
                cu.append(cu[-1] + sl)
            meta = SimpleNamespace(
                query_start_loc=torch.tensor(cu, device=device, dtype=torch.int32),
                mamba_cache_indices=torch.tensor(
                    slots, device=device, dtype=torch.int64
                ),
                retrieve_next_token=None,
                retrieve_next_sibling=None,
                retrieve_parent_token=None,
                has_mamba_track_mask=False,
                conv_block_table=None,
                state_checkpoint_cu_starts=None,
                num_state_checkpoints=0,
                state_checkpoint_every_n_tokens=0,
                replayssm_write_pos=None,
                replayssm_force_flush=None,
            )
            fb = SimpleNamespace(
                forward_mode=SimpleNamespace(is_target_verify=lambda: False),
                extend_prefix_lens=torch.tensor(
                    prefix_lens, device=device, dtype=torch.int32
                ),
                extend_seq_lens_cpu=list(seq_lens),
                batch_size=len(slots),
            )
            be_i8.forward_metadata = meta
            be_fp32.forward_metadata = meta
            out_i8 = be_i8.forward_extend(layer, fb, mixed_qkv, a, b)
            out_fp32 = be_fp32.forward_extend(layer, fb, mixed_qkv, a, b)
            return out_i8, out_fp32

        # Extend #1: physical slots [3, 0 (padding), 1] -> scratch indices [1, -1, 3]
        out1_i8, out1_fp32 = _run_extend([3, 0, 1], [4, 4, 4], [1, 0, 1], seed=301)
        # Check valid token spans (seq 0: tokens 0..4, seq 2: tokens 8..12)
        for tok_slice in (slice(0, 4), slice(8, 12)):
            cos = torch.nn.functional.cosine_similarity(
                out1_i8[:, tok_slice].float().flatten(),
                out1_fp32[:, tok_slice].float().flatten(),
                dim=0,
            ).item()
            self.assertGreater(cos, 0.995)
        for slot in (3, 1):
            cos = torch.nn.functional.cosine_similarity(
                _dequantize_int8(h_q[slot], h_s[slot]).flatten(),
                h_fp32[slot].flatten(),
                dim=0,
            ).item()
            self.assertGreater(cos, 0.998)

        # Extend #2: swap batch order [1, 0 (padding), 3] while keeping physical slots fixed
        out2_i8, out2_fp32 = _run_extend([1, 0, 3], [3, 3, 3], [5, 0, 5], seed=302)
        for tok_slice in (slice(0, 3), slice(6, 9)):
            cos = torch.nn.functional.cosine_similarity(
                out2_i8[:, tok_slice].float().flatten(),
                out2_fp32[:, tok_slice].float().flatten(),
                dim=0,
            ).item()
            self.assertGreater(cos, 0.995)
        for slot in (1, 3):
            cos = torch.nn.functional.cosine_similarity(
                _dequantize_int8(h_q[slot], h_s[slot]).flatten(),
                h_fp32[slot].flatten(),
                dim=0,
            ).item()
            self.assertGreater(cos, 0.998)

        # Decode #1 through production GDNAttnBackend.forward_decode()
        dec_slots = [3, 0, 1]
        mixed_qkv_d, a_d, b_d, _, _ = _make_inputs(3, H, HV, K, V, seed=303)
        dec_meta = SimpleNamespace(
            query_start_loc=torch.tensor(
                [0, 1, 2, 3], device=device, dtype=torch.int32
            ),
            mamba_cache_indices=torch.tensor(
                dec_slots, device=device, dtype=torch.int64
            ),
            replayssm_write_pos=None,
            replayssm_force_flush=None,
        )
        dec_fb = SimpleNamespace(batch_size=3)
        be_i8.forward_metadata = dec_meta
        be_fp32.forward_metadata = dec_meta
        out_d_i8 = be_i8.forward_decode(layer, dec_fb, mixed_qkv_d, a_d, b_d)
        out_d_fp32 = be_fp32.forward_decode(layer, dec_fb, mixed_qkv_d, a_d, b_d)

        for row in (0, 2):
            cos = torch.nn.functional.cosine_similarity(
                out_d_i8[:, row].float().flatten(),
                out_d_fp32[:, row].float().flatten(),
                dim=0,
            ).item()
            self.assertGreater(cos, 0.995)
        for slot in (3, 1):
            cos = torch.nn.functional.cosine_similarity(
                _dequantize_int8(h_q[slot], h_s[slot]).flatten(),
                h_fp32[slot].flatten(),
                dim=0,
            ).item()
            self.assertGreater(cos, 0.998)

        # Sentinel slot 5 must remain byte-identical in both INT8 state and FP32 scale.
        self.assertTrue(torch.equal(h_q[5], sentinel_q_orig))
        self.assertTrue(torch.equal(h_s[5], sentinel_s_orig))

    def test_extend_bridge_scratch_lifecycle_small_large_small(self):
        """Resident _ext_ssm_scratch must be dropped before allocating a resized
        scratch or a >scratch_cap burst (no dual residency at allocation time)."""
        import gc
        import weakref
        from types import SimpleNamespace
        from unittest.mock import patch

        from sglang.srt.layers.attention.linear.gdn_backend import GDNAttnBackend

        HV, V, K, num_slots = 2, 8, 16, 80
        device = "cuda"
        torch.manual_seed(404)
        h_init = (
            torch.randn(num_slots, HV, V, K, device=device, dtype=torch.float32) * 0.2
        )
        h_q, h_s = _quantize_int8(h_init, torch.float32)

        backend = object.__new__(GDNAttnBackend)
        backend.req_to_token_pool = SimpleNamespace(size=64)  # scratch_cap = 65
        backend._ext_ssm_scratch = None

        def _call_bridge(num_seqs: int, old_ref=None):
            orig_empty = torch.empty
            saw_alloc = []

            def _checked_empty(shape, *args, **kwargs):
                if tuple(shape) == (num_seqs + 1, HV, V, K):
                    saw_alloc.append(True)
                    if old_ref is not None:
                        gc.collect()
                        self.assertIsNone(
                            old_ref(),
                            "Previous _ext_ssm_scratch must be freed BEFORE allocating "
                            f"new buffer of shape {shape}",
                        )
                return orig_empty(shape, *args, **kwargs)

            idx = torch.arange(1, num_seqs + 1, device=device, dtype=torch.int64)
            with patch("torch.empty", side_effect=_checked_empty):
                ext_buf, ext_idx = backend._prepare_int8_extend_bridge(h_q, h_s, idx)
            self.assertEqual(ext_buf.shape[0], num_seqs + 1)
            self.assertEqual(ext_idx.tolist(), list(range(1, num_seqs + 1)))
            expected = _dequantize_int8(h_q[1 : num_seqs + 1], h_s[1 : num_seqs + 1])
            torch.testing.assert_close(ext_buf[1:], expected, rtol=1e-5, atol=1e-5)
            if old_ref is not None:
                self.assertTrue(saw_alloc, "Expected scratch allocation to occur")

        # Phase 1: small batch allocates resident scratch
        _call_bridge(4)
        self.assertIsNotNone(backend._ext_ssm_scratch)
        self.assertEqual(backend._ext_ssm_scratch.shape[0], 5)
        ref_phase1 = weakref.ref(backend._ext_ssm_scratch)

        # Phase 2: small batch growth drops phase-1 scratch BEFORE allocating phase-2
        _call_bridge(8, old_ref=ref_phase1)
        self.assertIsNotNone(backend._ext_ssm_scratch)
        self.assertEqual(backend._ext_ssm_scratch.shape[0], 9)
        ref_phase2 = weakref.ref(backend._ext_ssm_scratch)

        # Phase 3: burst > scratch_cap drops phase-2 scratch BEFORE allocating burst buf
        _call_bridge(70, old_ref=ref_phase2)
        self.assertIsNone(backend._ext_ssm_scratch)

        # Phase 4: subsequent small batch re-establishes resident scratch cleanly
        _call_bridge(6)
        self.assertIsNotNone(backend._ext_ssm_scratch)
        self.assertEqual(backend._ext_ssm_scratch.shape[0], 7)

    def test_temporal_scale_chunked_copy_slots(self):
        """_TemporalScaleSlotState.copy_slots must chunk source gathers using
        _MAMBA_TEMPORAL_COPY_CHUNK_BYTES (verified as [2, 2, 1] across layers/slots)."""
        from unittest.mock import patch

        import sglang.srt.mem_cache.memory_pool as mp_mod

        num_layers, num_slots, HV, V = 3, 12, 4, 8
        device = "cuda"
        scale = torch.arange(
            num_layers * num_slots * HV * V, device=device, dtype=torch.float32
        ).view(num_layers, num_slots, HV, V)
        orig = scale.clone()

        gather_chunk_sizes = []

        class _ChunkSpyTensor:
            def __init__(self, inner: torch.Tensor):
                self._inner = inner

            @property
            def shape(self):
                return self._inner.shape

            def numel(self):
                return self._inner.numel()

            def element_size(self):
                return self._inner.element_size()

            def __getitem__(self, key):
                if isinstance(key, tuple) and len(key) == 2 and torch.is_tensor(key[1]):
                    gather_chunk_sizes.append(int(key[1].numel()))
                return self._inner[key]

            def __setitem__(self, key, value):
                self._inner[key] = value

        sibling = mp_mod._TemporalScaleSlotState(
            _ChunkSpyTensor(scale), layer_ids=[0, 1, 2]
        )

        slot_bytes = scale.element_size() * (scale.numel() // scale.shape[1])
        src = torch.tensor([1, 2, 3, 4, 5], device=device, dtype=torch.int64)
        dst = torch.tensor([6, 7, 8, 9, 10], device=device, dtype=torch.int64)

        # Force chunk step = 2 so 5 slots must gather in [2, 2, 1] chunks
        with patch.object(mp_mod, "_MAMBA_TEMPORAL_COPY_CHUNK_BYTES", 2 * slot_bytes):
            sibling.copy_slots(src, dst)

        self.assertEqual(gather_chunk_sizes, [2, 2, 1])
        for s_idx, d_idx in zip(src.tolist(), dst.tolist()):
            self.assertTrue(torch.equal(scale[:, d_idx], orig[:, s_idx]))
            self.assertTrue(torch.equal(scale[:, s_idx], orig[:, s_idx]))
        # Untouched sentinel slots 0 and 11 must remain identical
        for untouched in (0, 11):
            self.assertTrue(torch.equal(scale[:, untouched], orig[:, untouched]))

    def test_linear_attn_kernel_resolution_and_runner_facts_int8(self):
        """With SGLANG_GDN_STATE_QUANT=int8, linear_state_dtype resolves to torch.int8,
        _check_runner_linear_attn_facts passes against a real int8 MambaPool, and
        SM90/SM100 prefill auto-default stays TRITON."""
        from types import SimpleNamespace
        from unittest.mock import patch

        from sglang.srt.configs.hybrid_arch import linear_state_dtype
        from sglang.srt.configs.model_execution import ModelRole, _resolve_one
        from sglang.srt.configs.qwen3_next import Qwen3NextConfig
        from sglang.srt.environ import envs
        from sglang.srt.layers.attention.attention_registry import (
            _check_runner_linear_attn_facts,
        )
        from sglang.srt.layers.attention.linear.selection import (
            LinearAttnLaunch,
            LinearAttnPlatformFacts,
        )
        from sglang.srt.layers.attention.linear.utils import (
            LinearAttnKernelBackend,
        )
        from sglang.srt.mem_cache.memory_pool import MambaPool

        hf_cfg = Qwen3NextConfig(
            hidden_size=256,
            intermediate_size=512,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            linear_conv_kernel_dim=4,
            linear_key_head_dim=128,
            linear_value_head_dim=128,
            linear_num_key_heads=2,
            linear_num_value_heads=4,
            full_attention_interval=2,
        )
        model_cfg = SimpleNamespace(
            hf_config=hf_cfg,
            hf_text_config=hf_cfg,
            is_draft_model=False,
            linear_attn_registry_result=None,
        )

        launch = LinearAttnLaunch(
            backend="triton",
            decode_backend=None,
            prefill_backend=None,
            verify_backend=None,
            deterministic_inference=False,
            chunked_prefill_size=8192,
            dynamic_chunking=False,
            two_batch_overlap=False,
            full_prefill_cuda_graph=False,
        )

        with envs.SGLANG_GDN_STATE_QUANT.override("int8"):
            self.assertEqual(linear_state_dtype(model_cfg), torch.int8)

            for cap in ((9, 0), (10, 0)):
                platform = LinearAttnPlatformFacts(
                    is_cuda=True,
                    is_npu=False,
                    device_capability=cap,
                    cuda_version="13.0",
                    flashinfer_gdn_prefill_available=lambda: True,
                )
                resolved_cfg = _resolve_one(
                    model_cfg,
                    state_config=model_cfg,
                    launch=launch,
                    platform=platform,
                )
                self.assertEqual(resolved_cfg.linear_attn_facts.state_dtype, torch.int8)
                self.assertEqual(
                    resolved_cfg.linear_attn_backends.prefill,
                    LinearAttnKernelBackend.TRITON,
                )
                self.assertEqual(
                    resolved_cfg.linear_attn_backends.decode,
                    LinearAttnKernelBackend.TRITON,
                )

            with patch(
                "sglang.srt.configs.qwen3_next.linear_attn_tp_size", return_value=1
            ):
                cache_params = hf_cfg.mamba2_cache_params
            pool = MambaPool(
                size=4,
                spec_state_size=0,
                cache_params=cache_params,
                mamba_layer_ids=hf_cfg.linear_layer_ids,
                device="cuda",
            )
            self.assertEqual(pool.mamba_cache.temporal.dtype, torch.int8)

            platform_cur = LinearAttnPlatformFacts(
                is_cuda=True,
                is_npu=False,
                device_capability=torch.cuda.get_device_capability(),
                cuda_version=torch.version.cuda,
                flashinfer_gdn_prefill_available=lambda: False,
            )
            entry = _resolve_one(
                model_cfg,
                state_config=model_cfg,
                launch=launch,
                platform=platform_cur,
            )
            fake_runner = SimpleNamespace(
                model_role=ModelRole.TARGET,
                model_config=model_cfg,
                token_to_kv_pool=SimpleNamespace(
                    layer_router=SimpleNamespace(part_view=lambda _part: pool)
                ),
            )
            with patch(
                "sglang.srt.configs.model_execution.model_execution_config",
                return_value=entry,
            ):
                _check_runner_linear_attn_facts(fake_runner)

    def test_attention_hook_sm100_default_and_flashinfer_guard_offline(self):
        """On SM100+ with SGLANG_GDN_STATE_QUANT=int8:
        1) mamba_ssm_dtype='bfloat16' with default decode backend stays triton (not hijacked to flashinfer).
        2) explicit linear_attn_decode_backend='flashinfer' raises ValueError offline without calling model_config_of."""
        from unittest.mock import patch

        from sglang.srt.arg_groups.attention_hook import (
            handle_linear_attn_backend,
            ssm_state_dtype,
        )
        from sglang.srt.environ import envs
        from sglang.srt.server_args import ServerArgs

        with (
            envs.SGLANG_GDN_STATE_QUANT.override("int8"),
            envs.SGLANG_ENABLE_GDN_PREFILL_GRAPH_EXTEND.override(False),
            patch("sglang.srt.arg_groups.attention_hook.get_platform") as mock_plat,
            patch("torch.cuda.get_device_capability", return_value=(10, 0)),
        ):
            mock_plat.return_value.is_cuda = True
            mock_plat.return_value.is_sm100 = True
            mock_plat.return_value.is_hip = False
            mock_plat.return_value.is_npu = False
            mock_plat.return_value.is_cpu = False

            # Case 1: SM100 + bf16 default must NOT auto-select flashinfer decode
            args_default = ServerArgs(
                model_path="dummy",
                mamba_ssm_dtype="bfloat16",
                linear_attn_decode_backend=None,
            )
            from sglang.srt.arg_groups.overrides import resolution_result

            with patch(
                "sglang.srt.arg_groups.attention_hook.model_config_of",
                side_effect=AssertionError("must not call model_config_of"),
            ):
                handle_linear_attn_backend(args_default)
            self.assertNotEqual(args_default.linear_attn_decode_backend, "flashinfer")
            self.assertNotEqual(
                resolution_result(args_default, "linear_attn_decode_backend"),
                "flashinfer",
            )

            # Case 2: explicit flashinfer decode fails fast with INT8 ValueError offline
            args_fi = ServerArgs(
                model_path="dummy",
                linear_attn_decode_backend="flashinfer",
            )
            with patch(
                "sglang.srt.arg_groups.attention_hook.model_config_of",
                side_effect=AssertionError("must not call model_config_of"),
            ):
                with self.assertRaisesRegex(
                    ValueError,
                    "SGLANG_GDN_STATE_QUANT=int8 requires --linear-attn-decode-backend triton",
                ):
                    handle_linear_attn_backend(args_fi)

            # Case 3: ssm_state_dtype maps torch.int8 -> "int8" without KeyError
            args_auto = ServerArgs(model_path="dummy", mamba_ssm_dtype=None)
            with (
                patch(
                    "sglang.srt.arg_groups.attention_hook.model_config_of",
                    return_value=object(),
                ),
                patch(
                    "sglang.srt.configs.hybrid_arch.linear_state_dtype",
                    return_value=torch.int8,
                ),
            ):
                self.assertEqual(ssm_state_dtype(args_auto), "int8")


if __name__ == "__main__":
    unittest.main()
