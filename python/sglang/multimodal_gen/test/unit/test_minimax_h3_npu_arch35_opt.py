# SPDX-License-Identifier: Apache-2.0
"""Unit and numerical parity tests for MiniMax-H3 Ascend 950 (arch35) TileLang ops."""

from __future__ import annotations

import math
import types
import unittest
from unittest.mock import MagicMock, patch

import torch
import torch.nn as nn
import torch.nn.functional as F

from sglang.multimodal_gen.runtime.layers.attention.backends.ascend_fa import (
    AscendFAImpl,
)
from sglang.multimodal_gen.runtime.layers.linear import LinearBase
from sglang.multimodal_gen.runtime.layers.lora.linear import BaseLayerWithLoRA
from sglang.multimodal_gen.runtime.layers.quantization.modelslim_mxfp8_scheme import (
    ModelSlimMXFP8Scheme,
)
from sglang.multimodal_gen.runtime.models.dits import (
    minimax_h3_npu_arch35_opt as dit_opt,
)
from sglang.multimodal_gen.runtime.models.vaes import (
    minimax_h3_vae_npu_arch35_opt as vae_opt,
)
from sglang.multimodal_gen.runtime.models.vaes.alias_free import UpSample1d
from sglang.multimodal_gen.runtime.models.vaes.fast_path_gate import VaeFastPathGate


def _is_arch35_hw_ready() -> bool:
    return (
        dit_opt.is_minimax_h3_arch35_tilelang_enabled()
        and hasattr(torch, "npu")
        and torch.npu.is_available()
    )


def _dequant_mxfp8_rowwise(q_u8: torch.Tensor, sc_u8: torch.Tensor) -> torch.Tensor:
    q_f32 = q_u8.view(torch.float8_e4m3fn).float()
    sc_f32 = (sc_u8.to(torch.int32) << 23).view(torch.float32)
    return (q_f32.view(*q_f32.shape[:-1], -1, 32) * sc_f32.unsqueeze(-1)).reshape_as(
        q_f32
    )


# ===========================================================================
# 1. Platform / Arch35 Gating, Fallbacks, & Runtime Safety Tests (CPU-runnable)
# ===========================================================================
class TestMiniMaxH3Arch35Guards(unittest.TestCase):
    def test_arch35_gate_disabled_on_non_arch35_npu(self):
        with (
            patch.object(dit_opt.current_platform, "is_npu", return_value=True),
            patch.object(dit_opt, "_is_arch35_npu", return_value=False),
            patch.object(vae_opt.current_platform, "is_npu", return_value=True),
            patch.object(vae_opt, "_is_arch35_npu", return_value=False),
        ):
            self.assertFalse(dit_opt.is_minimax_h3_arch35_tilelang_enabled())
            self.assertFalse(vae_opt.is_minimax_h3_vae_arch35_tilelang_enabled())
            dummy = nn.Module()
            self.assertIsNone(dit_opt.maybe_optimize_minimax_h3_dit_npu_arch35(dummy))
            self.assertIs(vae_opt.maybe_optimize_minimax_h3_vae_npu_arch35(dummy), dummy)

    def test_arch35_gate_respects_kill_switch_env(self):
        with (
            patch.object(dit_opt, "_is_arch35_npu", return_value=True),
            patch.object(vae_opt, "_is_arch35_npu", return_value=True),
            patch.dict(
                "os.environ",
                {"SGLANG_DIFFUSION_ENABLE_MINIMAX_H3_ARCH35_TILELANG": "0"},
            ),
        ):
            self.assertFalse(dit_opt.is_minimax_h3_arch35_tilelang_enabled())
            self.assertFalse(vae_opt.is_minimax_h3_vae_arch35_tilelang_enabled())

    def test_arch35_gate_disabled_when_tilelang_missing(self):
        with (
            patch.object(dit_opt, "_is_arch35_npu", return_value=True),
            patch.object(vae_opt, "_is_arch35_npu", return_value=True),
            patch(
                "sglang.multimodal_gen.runtime.models.dits.minimax_h3_npu_arch35_kernels.is_tilelang_ascend_available",
                return_value=False,
            ),
            patch(
                "sglang.multimodal_gen.runtime.models.vaes.minimax_h3_vae_npu_arch35_kernels.is_tilelang_ascend_available",
                return_value=False,
            ),
        ):
            self.assertFalse(dit_opt.is_minimax_h3_arch35_tilelang_enabled())
            self.assertFalse(vae_opt.is_minimax_h3_vae_arch35_tilelang_enabled())

    def test_plain_mxfp8_linear_rejects_lora_wrapper(self):
        class _DummyLinear(LinearBase):
            def __init__(self):
                super().__init__(32, 32)
                self.weight = nn.Parameter(
                    torch.zeros((32, 32), dtype=torch.float8_e4m3fn),
                    requires_grad=False,
                )
                self.weight_scale = nn.Parameter(
                    torch.zeros((32, 1), dtype=torch.uint8), requires_grad=False
                )

            def forward(self, x):
                return x, None

        plain = _DummyLinear()
        self.assertTrue(dit_opt._is_plain_mxfp8_linear(plain))
        wrapped = BaseLayerWithLoRA(plain)
        self.assertFalse(dit_opt._is_plain_mxfp8_linear(wrapped))

    def test_cache_dit_boundary_sets(self):
        # Standard 50-block model (no Cache-DiT wrapper)
        model_std = types.SimpleNamespace(blocks=[object() for _ in range(50)])
        mat, pres, known = dit_opt.MiniMaxH3Arch35TileLangRuntime.compute_cache_dit_sets(
            model_std
        )
        self.assertEqual(mat, {49})
        self.assertEqual(pres, set())
        self.assertTrue(known)

        # Cache-DiT wrapped blocks (Fn=1, Bn=1, N=50)
        cm = MagicMock()
        cm.Fn_compute_blocks.return_value = 1
        cm.Bn_compute_blocks.return_value = 1
        wrapper = types.SimpleNamespace(
            context_manager=cm,
            cache_context="ctx0",
            transformer_blocks=[object() for _ in range(50)],
        )
        model_cd = types.SimpleNamespace(blocks=[wrapper])
        mat, pres, known = dit_opt.MiniMaxH3Arch35TileLangRuntime.compute_cache_dit_sets(
            model_cd
        )
        self.assertEqual(mat, {0, 48, 49})
        self.assertEqual(pres, {0, 1, 49})
        self.assertTrue(known)

    def test_adaln_lru_eviction_and_epoch_invalidation(self):
        rt = dit_opt.MiniMaxH3Arch35TileLangRuntime(
            enable_adaln_cache=True, adaln_cache_max_steps=2
        )
        dummy_model = types.SimpleNamespace(blocks=[object()], _arch35_dit_blocks=())
        adaln_in = torch.zeros((2, 16), dtype=torch.bfloat16)

        with patch.object(dit_opt, "conditioning_weights_epoch", return_value=1):
            rt.begin_step(dummy_model, {"adaln_timestep_bits": (10,)})
            d1 = rt.get_step_cache_dict(adaln_in)
            d1[0] = ("v1",)
            rt.begin_step(dummy_model, {"adaln_timestep_bits": (20,)})
            d2 = rt.get_step_cache_dict(adaln_in)
            d2[0] = ("v2",)
            # Touch step (10,) so (20,) becomes LRU
            rt.begin_step(dummy_model, {"adaln_timestep_bits": (10,)})
            self.assertEqual(rt.get_step_cache_dict(adaln_in)[0], ("v1",))
            # Insert step (30,) -> evicts (20,), keeps (10,)
            rt.begin_step(dummy_model, {"adaln_timestep_bits": (30,)})
            rt.get_step_cache_dict(adaln_in)[0] = ("v3",)
            self.assertEqual(len(rt._adaln_lru), 2)
            rt.begin_step(dummy_model, {"adaln_timestep_bits": (10,)})
            self.assertIn(0, rt.get_step_cache_dict(adaln_in))
            rt.begin_step(dummy_model, {"adaln_timestep_bits": (20,)})
            self.assertNotIn(0, rt.get_step_cache_dict(adaln_in))

        # Advancing conditioning_weights_epoch must flush the entire LRU
        with patch.object(dit_opt, "conditioning_weights_epoch", return_value=2):
            rt.begin_step(dummy_model, {"adaln_timestep_bits": (10,)})
            self.assertEqual(len(rt._adaln_lru), 0)

    def test_step_scoped_caches_cleared_between_steps(self):
        rt = dit_opt.MiniMaxH3Arch35TileLangRuntime()
        idx1 = torch.tensor([0, 1, 2, 0], dtype=torch.int64)
        out1 = rt.get_indices_i32(idx1)
        self.assertIs(rt.get_indices_i32(idx1), out1)

        rope1 = torch.randn(4, 96, dtype=torch.float32)
        c1, s1 = rt.get_rope_pad64(rope1)
        self.assertIs(rt.get_rope_pad64(rope1)[0], c1)

        rt.end_step()
        self.assertEqual(len(rt._idx_cache), 0)
        self.assertEqual(len(rt._rope_cache), 0)
        self.assertIsNone(rt._cur_step_adaln_q)

    def test_choose_chunk_h(self):
        self.assertEqual(dit_opt.MiniMaxH3Arch35TileLangRuntime.choose_chunk_h(12000), 14)
        self.assertEqual(dit_opt.MiniMaxH3Arch35TileLangRuntime.choose_chunk_h(32000), 8)

    def test_rotary_compatible_rejects_non_broadcast_batch(self):
        cos_ok = torch.ones(1, 16, 1, 48).expand(7, -1, -1, -1)
        sin_ok = torch.zeros(1, 16, 1, 48).expand(7, -1, -1, -1)
        self.assertTrue(vae_opt._rotary_compatible((cos_ok, sin_ok), 16))

        cos_bad_batch = torch.ones(7, 16, 1, 48)
        sin_bad_batch = torch.zeros(7, 16, 1, 48)
        self.assertFalse(vae_opt._rotary_compatible((cos_bad_batch, sin_bad_batch), 16))

        cos_bad_dim = torch.ones(1, 16, 1, 64)
        sin_bad_dim = torch.zeros(1, 16, 1, 64)
        self.assertFalse(vae_opt._rotary_compatible((cos_bad_dim, sin_bad_dim), 16))

    def test_video_vae_gate_disabled_bypasses_fast_path(self):
        called = []

        class _FakeViT3D(vae_opt.ViT3DDecoder):
            def __init__(self):
                nn.Module.__init__(self)
                self.transformer_blocks = nn.ModuleList()
                self._sgl_gate = VaeFastPathGate()

            def forward_transformer_blocks(self, hidden_states, rotary_pos_emb):
                called.append("orig")
                return hidden_states + 1.0

        fake_vae = nn.Module()
        fake_vae.decoder = _FakeViT3D()
        fake_vae.decoder_tile_batch = 64
        fake_vae._sgl_gate = fake_vae.decoder._sgl_gate

        vae_opt._install_video_vae_arch35(fake_vae, tile_batch=7, precompile=False)
        self.assertEqual(fake_vae.decoder_tile_batch, 7)

        # quality="exact" -> gate disabled -> original path runs
        fake_vae._sgl_gate.enabled = False
        x = torch.zeros(1, 4, 2048, dtype=torch.float32)
        out = fake_vae.decoder.forward_transformer_blocks(x, None)
        self.assertEqual(called, ["orig"])
        self.assertTrue(torch.equal(out, x + 1.0))

        # Respect --performance-mode memory (decoder_tile_batch == 1)
        vae_opt.uninstall_minimax_h3_vae_npu_arch35(fake_vae)
        fake_vae.decoder_tile_batch = 1
        vae_opt._install_video_vae_arch35(fake_vae, tile_batch=7, precompile=False)
        self.assertEqual(fake_vae.decoder_tile_batch, 1)
        vae_opt.uninstall_minimax_h3_vae_npu_arch35(fake_vae)

    def test_ascend_fa_packed_trailing_padding_and_alignment_guard(self):
        impl = AscendFAImpl.__new__(AscendFAImpl)
        impl.causal = False
        impl.softmax_scale = 0.125
        impl._head_size = 128
        impl._quant_scheme = "MXFP8"
        impl._is_cross_attention = False
        impl.packed_trailing_padding = True
        impl._sd_metadata = None
        impl._sd_executor = None

        mxfp8_calls = []

        def _fake_mxfp8(q, k, v, *, actual_seq_qlen, actual_seq_kvlen, **kw):
            mxfp8_calls.append((q.shape[0], list(actual_seq_qlen)))
            return q + 1.0

        impl._forward_mxfp8_tnd = _fake_mxfp8

        # Case 1: trailing padding (used=100, T_pad=128) -> slices [:100], zeroes [100:]
        q = torch.ones((128, 4, 128), dtype=torch.bfloat16)
        cu = torch.tensor([0, 100, 128], dtype=torch.int32)
        out = impl.forward_varlen(
            q, q, q, cu_seqlens=cu, max_seqlen=100, cu_seqlens_host=(0, 100, 128)
        )
        self.assertEqual(mxfp8_calls, [(100, [100])])
        self.assertTrue(torch.equal(out[:100], q[:100] + 1.0))
        self.assertTrue(torch.equal(out[100:], torch.zeros_like(q[100:])))

        # Case 2: used == 0 -> returns zeros without invoking MXFP8 FA
        mxfp8_calls.clear()
        cu_empty = torch.tensor([0, 0, 128], dtype=torch.int32)
        out_zero = impl.forward_varlen(
            q, q, q, cu_seqlens=cu_empty, max_seqlen=0, cu_seqlens_host=(0, 0, 128)
        )
        self.assertEqual(mxfp8_calls, [])
        self.assertTrue(torch.equal(out_zero, torch.zeros_like(q)))

        # Case 3: unaligned multi-segment without trailing padding -> falls back to BF16 varlen
        impl.packed_trailing_padding = False
        cu_multi = torch.tensor([0, 50, 128], dtype=torch.int32)
        with patch(
            "sglang.multimodal_gen.runtime.layers.attention.backends.ascend_fa.fused_infer_attention_varlen",
            return_value=q + 2.0,
        ) as mock_varlen:
            out_fb = impl.forward_varlen(
                q, q, q, cu_seqlens=cu_multi, max_seqlen=78, cu_seqlens_host=(0, 50, 128)
            )
            mock_varlen.assert_called_once()
            self.assertEqual(mxfp8_calls, [])
            self.assertTrue(torch.equal(out_fb, q + 2.0))

    def test_modelslim_mxfp8_scheme_tuple_bypass(self):
        import sglang.multimodal_gen.runtime.layers.quantization.modelslim_mxfp8_scheme as ms

        scheme = ModelSlimMXFP8Scheme()
        layer = types.SimpleNamespace(
            weight=torch.zeros((64, 64), dtype=torch.float8_e4m3fn),
            weight_scale=torch.zeros((64, 1, 2), dtype=torch.uint8),
        )
        qx = torch.zeros((2, 4, 64), dtype=torch.float8_e4m3fn)
        sc = torch.zeros((8, 1, 2), dtype=torch.uint8)

        fake_npu = types.SimpleNamespace(float8_e8m0fnu="e8m0")
        fake_matmul = MagicMock()
        fake_matmul.quant_matmul.return_value = torch.ones((8, 64), dtype=torch.bfloat16)
        fake_quant = MagicMock()

        with (
            patch.object(ms, "torch_npu", fake_npu, create=True),
            patch.object(ms, "npu_matmul_ops", fake_matmul, create=True),
            patch.object(ms, "npu_quant_ops", fake_quant, create=True),
        ):
            out = scheme.apply_weights(layer, (qx, sc))
            fake_quant.dynamic_mx_quant.assert_not_called()
            fake_matmul.quant_matmul.assert_called_once()
            self.assertEqual(tuple(out.shape), (2, 4, 64))


# ===========================================================================
# 2. Ascend 950 (arch35) Hardware Kernel Numerical Parity Tests
# ===========================================================================
@unittest.skipUnless(
    _is_arch35_hw_ready(), "Requires Ascend 950 (arch35) NPU with TileLang installed"
)
class TestMiniMaxH3Arch35HardwareKernels(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.dev = torch.device("npu:0")

    def test_k2_v2_bit_exact_with_k3_plus_k1(self):
        from sglang.multimodal_gen.runtime.models.dits.minimax_h3_npu_arch35_kernels import (
            compile_ascend_kernel,
            make_indexed_gate_add_v2,
            make_indexed_gate_rmsnorm_adaln_mxfp8_v2,
            make_rmsnorm_indexed_adaln_mxfp8_v2,
        )

        M, H, K_tbl = 256, 5376, 6
        eps = 1e-6
        k1 = compile_ascend_kernel(make_rmsnorm_indexed_adaln_mxfp8_v2(H, BR=4))
        k2 = compile_ascend_kernel(make_indexed_gate_rmsnorm_adaln_mxfp8_v2(H, BR=4))
        k3 = compile_ascend_kernel(make_indexed_gate_add_v2(H, BR=4))

        res = torch.randn(M, H, device=self.dev, dtype=torch.bfloat16)
        upd = torch.randn(M, H, device=self.dev, dtype=torch.bfloat16)
        gate = torch.randn(K_tbl, H, device=self.dev, dtype=torch.bfloat16) * 0.2
        shift = torch.randn(K_tbl, H, device=self.dev, dtype=torch.bfloat16) * 0.2
        ws = torch.randn(K_tbl, H, device=self.dev, dtype=torch.float32) + 1.0
        idx = torch.randint(0, K_tbl, (M,), device=self.dev, dtype=torch.int32)

        res_ref = torch.empty_like(res)
        q_ref = torch.empty(M, H, device=self.dev, dtype=torch.uint8)
        s_ref = torch.empty(M, H // 32, device=self.dev, dtype=torch.uint8)
        k3(res, upd, gate, idx, res_ref, M)
        k1(res_ref, shift, ws, idx, q_ref, s_ref, M, eps)

        res_k2 = torch.empty_like(res)
        q_k2 = torch.empty_like(q_ref)
        s_k2 = torch.empty_like(s_ref)
        k2(res, upd, gate, shift, ws, idx, res_k2, q_k2, s_k2, M, eps)
        torch.npu.synchronize()

        self.assertTrue(torch.equal(res_k2, res_ref))
        self.assertTrue(torch.equal(q_k2, q_ref))
        self.assertTrue(torch.equal(s_k2, s_ref))

        # Check numerical parity against FP32 reference and 0 NaNs
        deq = _dequant_mxfp8_rowwise(q_k2, s_k2)
        self.assertEqual(torch.isnan(deq).sum().item(), 0)
        res_f32 = (res.float() + gate[idx.long()].float() * upd.float()).bfloat16().float()
        rstd = torch.rsqrt(res_f32.pow(2).mean(dim=-1, keepdim=True) + eps)
        ref_mod = res_f32 * rstd * ws[idx.long()] + shift[idx.long()].float()
        cos = F.cosine_similarity(deq.flatten(), ref_mod.flatten(), dim=0).item()
        self.assertGreater(cos, 0.998)

    def test_swiglu_v2_accuracy_and_extreme_negative_safety(self):
        from sglang.multimodal_gen.runtime.models.dits.minimax_h3_npu_arch35_kernels import (
            compile_ascend_kernel,
            make_swiglu_mxfp8_v2,
        )

        M, H_half = 64, 14336
        k_sw = compile_ascend_kernel(make_swiglu_mxfp8_v2(H_half, BR=8, BK=2048))

        x = torch.randn(M, H_half * 2, device=self.dev, dtype=torch.bfloat16)
        # Inject extreme negative & positive outliers into gate to verify zero NaN/Inf
        x[0, :64] = -100.0
        x[1, :64] = -1000.0
        x[2, :64] = 1000.0
        x[3, :64] = 0.0

        q = torch.empty(M, H_half, device=self.dev, dtype=torch.uint8)
        s = torch.empty(M, H_half // 32, device=self.dev, dtype=torch.uint8)
        k_sw(x, q, s, M)
        torch.npu.synchronize()

        deq = _dequant_mxfp8_rowwise(q, s)
        self.assertEqual(torch.isnan(deq).sum().item(), 0)
        self.assertEqual(torch.isinf(deq).sum().item(), 0)

        g, u = x.float().chunk(2, dim=-1)
        ref = F.silu(g) * u
        cos = F.cosine_similarity(deq[4:].flatten(), ref[4:].flatten(), dim=0).item()
        self.assertGreater(cos, 0.998)

    def test_cv_qk_v_and_fa_post_v2_tail_shapes(self):
        from sglang.multimodal_gen.runtime.models.dits.minimax_h3_npu_arch35_kernels import (
            build_permuted_hadamard_and_shuf,
            compile_ascend_kernel,
            compute_safe_tile_schedule,
            make_cv_qk_interleaved_mxfp8_v2,
            make_fa_chunk_to_mxfp8_v2,
            make_v_chunked_mxfp8_v2,
        )

        H_rot, shuf = build_permuted_hadamard_and_shuf(self.dev)
        qw = (torch.randn(128, device=self.dev, dtype=torch.bfloat16) * 0.2 + 1.0)
        kw = (torch.randn(128, device=self.dev, dtype=torch.bfloat16) * 0.2 + 1.0)

        for chunk_h, bt in ((8, 32), (14, 16)):
            num_chunks = 56 // chunk_h
            k_cv = compile_ascend_kernel(
                make_cv_qk_interleaved_mxfp8_v2(56, chunk_h, BT_AIC=bt)
            )
            k_v = compile_ascend_kernel(make_v_chunked_mxfp8_v2(56, chunk_h))
            k_fa = compile_ascend_kernel(
                make_fa_chunk_to_mxfp8_v2(CHUNK_H=chunk_h, TOTAL_H=56, BT=bt)
            )

            # Test both aligned and unaligned short/medium tail lengths
            for T_real in (32, 33, 63, 65, 500):
                T_pad = ((T_real + 63) // 64) * 64
                t_blk64 = T_pad // 64
                qkv = torch.randn(T_pad, 56 * 3 * 128, device=self.dev, dtype=torch.bfloat16)
                cos_p = F.pad(torch.cos(torch.randn(T_pad, 48, device=self.dev)), (0, 16)).contiguous()
                sin_p = F.pad(torch.sin(torch.randn(T_pad, 48, device=self.dev)), (0, 16)).contiguous()

                q_fp8 = torch.empty(num_chunks, T_real, chunk_h * 128, device=self.dev, dtype=torch.uint8)
                q_sc = torch.empty(num_chunks, T_real, chunk_h * 4, device=self.dev, dtype=torch.uint8)
                k_fp8 = torch.empty_like(q_fp8)
                k_sc = torch.empty_like(q_sc)
                v_fp8 = torch.empty(num_chunks, T_pad, chunk_h, 128, device=self.dev, dtype=torch.uint8)
                v_sc = torch.empty(num_chunks, t_blk64, chunk_h, 128, 2, device=self.dev, dtype=torch.uint8)

                cv_eff, cv_base, cv_rem = compute_safe_tile_schedule(
                    T_real, bt, 28 // num_chunks
                )
                fa_eff, fa_base, fa_rem = compute_safe_tile_schedule(T_real, bt, 56)

                k_cv(
                    qkv,
                    qw,
                    kw,
                    H_rot,
                    cos_p,
                    sin_p,
                    shuf,
                    q_fp8,
                    q_sc,
                    k_fp8,
                    k_sc,
                    T_real,
                    cv_eff,
                    cv_base,
                    cv_rem,
                    1e-6,
                )
                k_v(qkv.view(T_pad, 168, 128), v_fp8, v_sc, T_real, t_blk64)

                # FA post across all chunks
                fa_in = torch.randn(T_real, 56 * 128, device=self.dev, dtype=torch.bfloat16)
                q_7168 = torch.zeros(T_pad, 7168, device=self.dev, dtype=torch.uint8)
                s_7168 = torch.zeros(T_pad, 224, device=self.dev, dtype=torch.uint8)
                for ci in range(num_chunks):
                    c_d = chunk_h * 128
                    c_s = chunk_h * 4
                    chunk_slice = fa_in[:, ci * c_d : (ci + 1) * c_d].contiguous()
                    k_fa(
                        chunk_slice,
                        q_7168,
                        s_7168,
                        ci * c_d,
                        ci * c_s,
                        T_real,
                        fa_eff,
                        fa_base,
                        fa_rem,
                    )
                torch.npu.synchronize()

                # Verify zero NaNs everywhere
                self.assertEqual(torch.isnan(_dequant_mxfp8_rowwise(q_fp8, q_sc)).sum().item(), 0)
                self.assertEqual(torch.isnan(_dequant_mxfp8_rowwise(k_fp8, k_sc)).sum().item(), 0)

                # Verify V tail rows [T_real:T_pad] are strictly zero
                if T_real < T_pad:
                    self.assertEqual(v_fp8[:, T_real:].abs().max().item(), 0)

                # Verify FA post numerical parity on all rows [0:T_real]
                deq_fa = _dequant_mxfp8_rowwise(q_7168[:T_real], s_7168[:T_real])
                self.assertEqual(torch.isnan(deq_fa).sum().item(), 0)
                cos_fa = F.cosine_similarity(
                    deq_fa.flatten(), fa_in.float().flatten(), dim=0
                ).item()
                self.assertGreater(cos_fa, 0.998)

    def test_adaln_unpack_and_final_norm_v2(self):
        from sglang.multimodal_gen.runtime.models.dits.minimax_h3_npu_arch35_kernels import (
            compile_ascend_kernel,
            make_adaln_unpack_v2,
            make_final_norm_adaln_f32_v2,
        )

        k_ad = compile_ascend_kernel(make_adaln_unpack_v2(5376))
        raw = torch.randn(6, 6, 5376, device=self.dev, dtype=torch.bfloat16)
        w12 = torch.randn(2, 5376, device=self.dev, dtype=torch.float32)
        sg_out = torch.empty(4, 6, 5376, device=self.dev, dtype=torch.bfloat16)
        ws_out = torch.empty(2, 6, 5376, device=self.dev, dtype=torch.float32)
        k_ad(raw, w12, sg_out, ws_out, 6)
        torch.npu.synchronize()

        t_ref = raw.view(6, 2, 3, 5376).permute(2, 1, 0, 3).contiguous()
        ws_ref = (1.0 + t_ref[1].float()) * w12.unsqueeze(1)
        self.assertTrue(torch.equal(sg_out[0], t_ref[0, 0]))
        self.assertTrue(torch.equal(sg_out[1], t_ref[2, 0]))
        self.assertTrue(torch.equal(sg_out[2], t_ref[0, 1]))
        self.assertTrue(torch.equal(sg_out[3], t_ref[2, 1]))
        self.assertEqual((ws_out - ws_ref).abs().max().item(), 0.0)

        k_fn = compile_ascend_kernel(make_final_norm_adaln_f32_v2(5376, BR=2))
        M = 128
        x = torch.randn(M, 5376, device=self.dev, dtype=torch.bfloat16)
        sh = torch.randn(2, 5376, device=self.dev, dtype=torch.bfloat16) * 0.2
        sc = torch.randn(2, 5376, device=self.dev, dtype=torch.bfloat16) * 0.2
        wn = torch.randn(5376, device=self.dev, dtype=torch.bfloat16) * 0.2 + 1.0
        idx = torch.randint(0, 2, (M,), device=self.dev, dtype=torch.int32)
        out_f32 = torch.empty(M, 5376, device=self.dev, dtype=torch.float32)
        ws_fn = ((1.0 + sc.float()) * wn.float().unsqueeze(0)).contiguous()
        k_fn(x, sh, ws_fn, idx, out_f32, M, 1e-6)
        torch.npu.synchronize()

        xf = x.float()
        rstd = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        ref_fn = (
            (xf * rstd * wn.float() * (1.0 + sc[idx.long()].float()) + sh[idx.long()].float())
            .bfloat16()
            .float()
        )
        self.assertEqual(torch.isnan(out_f32).sum().item(), 0)
        cos_fn = F.cosine_similarity(out_f32.flatten(), ref_fn.flatten(), dim=0).item()
        self.assertGreater(cos_fn, 0.9999)

    def test_vae_video_and_audio_kernels_accuracy(self):
        from sglang.multimodal_gen.runtime.models.vaes.minimax_h3_vae_npu_arch35_kernels import (
            build_polyphase_weights,
            build_shift_tables_6,
            build_vae_cos_sin_64,
            build_vae_rope_shuf,
            compile_ascend_kernel,
            make_upsample1d_k12_s2,
            make_vae_qkv_qknorm_rope_bsnd,
            make_vae_rmsnorm_f32_to_f16,
            make_vae_scale_add_f32_f16,
            make_vae_scale_add_rmsnorm_f32_f16,
        )

        # 1) VideoVAE Set V1 on odd token count M = 2 * 1797
        B, S_len, H = 2, 1797, 2048
        M = B * S_len
        eps = 1e-5
        k_norm = compile_ascend_kernel(make_vae_rmsnorm_f32_to_f16(H))
        k_fused = compile_ascend_kernel(make_vae_scale_add_rmsnorm_f32_f16(H))
        k_add = compile_ascend_kernel(make_vae_scale_add_f32_f16(H))

        res = torch.randn(M, H, device=self.dev, dtype=torch.float32)
        upd = torch.randn(M, H, device=self.dev, dtype=torch.float16) * 0.5
        sc = torch.randn(H, device=self.dev, dtype=torch.float32) * 0.1
        nw = torch.randn(H, device=self.dev, dtype=torch.float32) + 1.0

        y_tl = torch.empty(M, H, device=self.dev, dtype=torch.float16)
        k_norm(res, nw, y_tl, M, eps)
        res_tl = res.clone()
        y2_tl = torch.empty(M, H, device=self.dev, dtype=torch.float16)
        k_fused(res_tl, upd, sc, nw, res_tl, y2_tl, M, eps)
        res3_tl = res.clone()
        k_add(res3_tl, upd, sc, res3_tl, M)
        torch.npu.synchronize()

        y_ref = F.rms_norm(res, (H,), nw, eps).to(torch.float16)
        res_ref = res + upd.float() * sc
        y2_ref = F.rms_norm(res_ref, (H,), nw, eps).to(torch.float16)
        self.assertLess((y_tl.float() - y_ref.float()).abs().max().item(), 5e-3)
        self.assertLess((res_tl - res_ref).abs().max().item(), 1e-5)
        self.assertLess((y2_tl.float() - y2_ref.float()).abs().max().item(), 5e-3)
        self.assertLess((res3_tl - res_ref).abs().max().item(), 1e-5)

        # 2) VideoVAE Set V2 (QKV -> QK-Norm + 48/64 NeoX RoPE -> BSND)
        k_qkv = compile_ascend_kernel(make_vae_qkv_qknorm_rope_bsnd(32, 64))
        qkv = torch.randn(B, S_len, 32, 192, device=self.dev, dtype=torch.float16)
        ang = torch.randn(1, S_len, 1, 24, device=self.dev, dtype=torch.float32)
        ang = torch.cat((ang, ang), dim=-1)
        cos = torch.cos(ang).expand(B, -1, -1, -1)
        sin = torch.sin(ang).expand(B, -1, -1, -1)
        shuf = build_vae_rope_shuf(self.dev)
        cos64, sin64 = build_vae_cos_sin_64(cos, sin)

        q_tl = torch.empty(B, S_len, 32, 64, device=self.dev, dtype=torch.float16)
        k_tl = torch.empty_like(q_tl)
        v_tl = torch.empty_like(q_tl)
        k_qkv(
            qkv.view(M, 32, 192),
            cos64,
            sin64,
            shuf,
            q_tl.view(M, 32, 64),
            k_tl.view(M, 32, 64),
            v_tl.view(M, 32, 64),
            M,
            S_len,
            eps,
        )
        torch.npu.synchronize()

        q_r, k_r, v_r = torch.chunk(qkv, 3, dim=-1)
        q_r = F.rms_norm(q_r.float(), (64,), None, eps).to(torch.float16)
        k_r = F.rms_norm(k_r.float(), (64,), None, eps).to(torch.float16)

        def _ref_rope(t):
            c, s = cos.to(t.dtype), sin.to(t.dtype)
            t_rot, t_pass = t[..., :48], t[..., 48:]
            x1, x2 = torch.chunk(t_rot, 2, dim=-1)
            return torch.cat((t_rot * c + torch.cat((-x2, x1), dim=-1) * s, t_pass), dim=-1)

        q_ref, k_ref = _ref_rope(q_r), _ref_rope(k_r)
        self.assertGreater(
            F.cosine_similarity(q_tl.float().flatten(), q_ref.float().flatten(), dim=0).item(),
            0.9999,
        )
        self.assertGreater(
            F.cosine_similarity(k_tl.float().flatten(), k_ref.float().flatten(), dim=0).item(),
            0.9999,
        )
        self.assertTrue(torch.equal(v_tl, v_r.contiguous()))

        # 3) AudioVAE Set V3 (UpSample1d k=12, s=2) vs exact CPU FP32 reference across edge lengths
        up_cpu = UpSample1d(ratio=2, kernel_size=12)
        k_up = compile_ascend_kernel(make_upsample1d_k12_s2(BT=512))
        sh_a, sh_b = build_shift_tables_6(self.dev)
        w_eo = build_polyphase_weights(up_cpu.filter, self.dev)

        for L in (1, 2, 3, 7, 511, 512, 513, 1035):
            x_cpu = torch.randn(2, 16, L, dtype=torch.float32)
            ref_cpu = up_cpu(x_cpu)
            x_npu = x_cpu.to(self.dev)
            N = 2 * 16
            l_blk = (L + 511) // 512
            l_pad = l_blk * 512
            pad_r = (l_pad - L) + 64
            xp = F.pad(x_npu.view(N, L), (3, pad_r), mode="replicate")
            y = torch.empty(N, 2 * l_pad, device=self.dev, dtype=torch.float32)
            k_up(xp, w_eo, sh_a, sh_b, y, N, l_blk)
            torch.npu.synchronize()
            out_cpu = y[:, : 2 * L].reshape(2, 16, 2 * L).cpu()
            max_abs = (out_cpu - ref_cpu).abs().max().item()
            self.assertLess(max_abs, 2e-5, f"UpSample1d mismatch at L={L}: {max_abs}")


if __name__ == "__main__":
    unittest.main()
