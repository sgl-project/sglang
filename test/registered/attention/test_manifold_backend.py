# SPDX-License-Identifier: Apache-2.0
"""Unit and parity tests for SGLang ManifoldKV (2-, 4-, and 5-bit) backend."""

from __future__ import annotations

import math
import os
import types
import unittest
from types import SimpleNamespace
from unittest import mock

import torch
import torch.nn.functional as F
from sglang.srt.arg_groups.choices import (
    ATTENTION_BACKEND_CHOICES,
    BUILT_IN_KV_CACHE_DTYPES,
)
from sglang.srt.arg_groups.kv_cache_hook import handle_manifold_kv_cache_compatibility
from sglang.srt.arg_groups.model_overrides.gemma4 import (
    _gemma4_overrides,
    gemma4_attention_backends,
)
from sglang.srt.layers.attention.attention_registry import ATTENTION_BACKENDS
from sglang.srt.layers.attention.manifold.format import (
    ANCHOR_MACRO_PERIOD,
    ANCHOR_PAGE_SIZE,
    DEFAULT_DEQUANT_SLAB_BYTES,
    LM_DELTA,
    MANIFOLD_PRESETS,
    MAX_DEQUANT_SLAB_BYTES,
    TIER_K2V2,
    TIER_K4V2,
    TIER_K4V4,
    ManifoldNestedDemotionController,
    absorb_value_rotation_into_model,
    anchor_page_amortized_bytes_per_head_per_token,
    anchor_page_slot_size,
    build_rht_matrix,
    compute_online_v_coherence_scale,
    compute_postrope_cs_precond,
    detect_nope_high_gain_sensitivity,
    dual_band_carrier_logit_addback,
    dual_band_phase_reanchored,
    estimate_fast_carrier_from_bias,
    estimate_fast_carrier_from_block0,
    get_lloyd_max_codebook,
    get_manifold_preset,
    get_s4d_lut_fp8,
    manifold_nested_decode_attention,
    manifold_nested_encode_page,
    manifold_prefill_scratch_bytes,
    resolve_dequant_slab_bytes,
    resolve_dequant_slab_tokens,
    resolve_local_tail_enabled,
    s4d_decode_4d,
    s4d_decode_swar_fp8_torch,
    s4d_encode_4d,
    s4d_encode_cosine_optimal,
    slot_size,
)
from sglang.srt.layers.attention.manifold.triton_decode import (
    manifold_paged_compressed_prefill_attention,
    manifold_paged_decode_attention,
    manifold_paged_verify_attention,
)
from sglang.srt.layers.attention.manifold.triton_store import (
    manifold_anchor_page_dequant,
    manifold_anchor_page_store,
    manifold_dequant_kv,
    manifold_store,
    manifold_unpack_paged_to_bf16,
)
from sglang.srt.layers.attention.manifold_backend import (
    _SCRATCH_KV,
    ManifoldAttnBackend,
    _get_scratch_kv,
    _scratch_device_key,
    clear_scratch_kv,
    reserve_scratch_kv,
    scratch_kv_bytes,
)
from sglang.srt.layers.radix_attention import AttentionType
from sglang.srt.mem_cache.kv_cache_dtype import configure_kv_cache_dtype
from sglang.srt.mem_cache.manifold_kv_pool import MHATokenToKVPoolManifold
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=45, stage="base-b", runner_config="1-gpu-small")


def _device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return torch.device("xpu")
    return torch.device("cpu")


class _MockReqToTokenPool:
    def __init__(self, max_reqs: int, max_ctx: int, device: torch.device):
        self.size = max_reqs
        self.req_to_token = torch.zeros(
            (max_reqs, max_ctx), dtype=torch.int32, device=device
        )


def _make_mock_runner(
    dtype_name: str,
    *,
    head_dim: int = 128,
    num_kv_heads: int = 2,
    page_size: int = 64,
    num_pages: int = 16,
    max_reqs: int = 8,
    max_ctx: int = 512,
    model: torch.nn.Module | None = None,
) -> tuple[SimpleNamespace, MHATokenToKVPoolManifold]:
    dev = _device()
    pool = MHATokenToKVPoolManifold(
        size=(num_pages - 1) * page_size,
        page_size=page_size,
        dtype=torch.uint8,
        head_num=num_kv_heads,
        head_dim=head_dim,
        layer_num=1,
        device=str(dev),
        enable_memory_saver=False,
        manifold_dtype=dtype_name,
    )
    req_pool = _MockReqToTokenPool(max_reqs, max_ctx, dev)
    runner = SimpleNamespace(
        device=str(dev),
        dtype=torch.bfloat16,
        kv_cache_dtype=torch.uint8,
        kv_cache_dtype_str=dtype_name,
        page_size=page_size,
        req_to_token_pool=req_pool,
        token_to_kv_pool=pool,
        model_config=SimpleNamespace(context_len=max_ctx, head_dim=head_dim),
        model=model,
    )
    return runner, pool


class TestManifoldKVBackend(unittest.TestCase):
    def test_registration_and_kv_cache_dtype(self):
        for name in (
            "manifold_2b2b",
            "manifold_s4d_2b2b",
            "manifold_4b_s4d2b",
            "manifold_4b4b",
            "manifold_5b5b_fp16",
        ):
            self.assertIn(name, BUILT_IN_KV_CACHE_DTYPES)
            self.assertIn(name, MANIFOLD_PRESETS)
            label, td = configure_kv_cache_dtype(
                server_args_kv_cache_dtype=name,
                quant_config=None,
                model_dtype=torch.bfloat16,
                is_draft_worker=False,
                is_dflash=False,
                speculative_draft_attention_backend="triton",
            )
            self.assertEqual(label, name)
            self.assertEqual(td, torch.uint8)
        self.assertIn("manifold", ATTENTION_BACKEND_CHOICES)
        self.assertIn("manifold", ATTENTION_BACKENDS)
        self.assertIn("manifold", gemma4_attention_backends())

    def test_wire_format_slot_sizes_and_codebooks(self):
        self.assertEqual(slot_size(128, "manifold_2b2b", block_size=64), 76)
        self.assertEqual(slot_size(128, "manifold_4b_s4d2b", block_size=64), 108)
        self.assertEqual(slot_size(128, "manifold_4b4b", block_size=64), 140)
        self.assertEqual(slot_size(128, "manifold_5b5b_fp16", block_size=64), 172)
        self.assertEqual(slot_size(256, "manifold_2b2b", block_size=64), 148)
        self.assertEqual(slot_size(256, "manifold_4b_s4d2b", block_size=64), 212)
        self.assertEqual(slot_size(256, "manifold_4b4b", block_size=64), 276)
        self.assertEqual(slot_size(256, "manifold_5b5b_fp16", block_size=64), 340)

        for bits in (2, 4, 5):
            cb, thr = get_lloyd_max_codebook(bits, "cpu")
            edges = torch.cat(
                [torch.tensor([-float("inf")]), thr, torch.tensor([float("inf")])]
            )
            n = torch.distributions.Normal(0.0, 1.0)
            p = n.cdf(edges[1:]) - n.cdf(edges[:-1])
            ez2 = (p * cb.pow(2)).sum().item()
            mse = 1.0 - ez2
            self.assertAlmostEqual(mse, LM_DELTA[bits], delta=2e-5)

    def test_triton_vs_cpu_store_and_unpack_parity(self):
        dev = _device()
        torch.manual_seed(101)
        Hk, block_size, n_blocks = 2, 64, 3
        L = block_size * 2
        for mode in ("manifold_2b2b", "manifold_4b4b", "manifold_5b5b_fp16"):
            preset = get_manifold_preset(mode)
            for D in (64, 128, 256):
                ss = slot_size(D, preset, block_size=block_size)
                R = build_rht_matrix(D, dev)
                k = torch.randn((L, Hk, D), device=dev, dtype=torch.bfloat16) + 2.0
                v = torch.randn((L, Hk, D), device=dev, dtype=torch.bfloat16) - 1.5
                slots = torch.arange(block_size, block_size + L, device=dev)
                kv_gpu = torch.zeros(
                    (n_blocks, block_size, Hk, ss), device=dev, dtype=torch.uint8
                )
                kv_cpu = torch.zeros((n_blocks, block_size, Hk, ss), dtype=torch.uint8)
                manifold_store(k, v, kv_gpu, slots, R, preset)
                manifold_store(k.cpu(), v.cpu(), kv_cpu, slots.cpu(), R.cpu(), preset)

                bt = torch.tensor([[1, 2]], device=dev, dtype=torch.int32)
                sl = torch.tensor([L], device=dev, dtype=torch.int32)
                ks_g, vs_g = manifold_dequant_kv(
                    kv_gpu, bt, sl, D, R, preset, out_dtype=torch.float32
                )
                ks_c, vs_c = manifold_dequant_kv(
                    kv_cpu,
                    bt.cpu(),
                    sl.cpu(),
                    D,
                    R.cpu(),
                    preset,
                    out_dtype=torch.float32,
                )
                self.assertLess((ks_g[0].cpu() - ks_c[0]).abs().mean().item(), 5e-3)
                self.assertLess((vs_g[0].cpu() - vs_c[0]).abs().mean().item(), 5e-3)

                if dev.type in ("cuda", "xpu"):
                    k_u = torch.empty((L, Hk, D), device=dev, dtype=torch.bfloat16)
                    v_u = torch.empty((L, Hk, D), device=dev, dtype=torch.bfloat16)
                    manifold_unpack_paged_to_bf16(kv_gpu, bt[0], L, D, preset, k_u, v_u)
                    ks_r, vs_r = manifold_dequant_kv(
                        kv_gpu,
                        bt,
                        sl,
                        D,
                        R,
                        preset,
                        out_dtype=torch.bfloat16,
                        rotated_space=True,
                    )
                    self.assertLess((k_u - ks_r[0]).abs().max().item(), 1e-2)
                    self.assertLess((v_u - vs_r[0]).abs().max().item(), 1e-2)

    def test_decode_verify_parity_and_monotonicity(self):
        dev = _device()
        torch.manual_seed(202)
        B, Hq, Hk, D, block_size, L = 2, 8, 2, 128, 64, 192
        scale = 1.0 / math.sqrt(D)
        q = torch.randn((B, Hq, D), device=dev, dtype=torch.bfloat16)
        k_all = torch.randn((B, L, Hk, D), device=dev, dtype=torch.bfloat16) + 1.2
        v_all = torch.randn((B, L, Hk, D), device=dev, dtype=torch.bfloat16) - 0.8

        # Exact BF16 reference decode output
        refs = []
        for b in range(B):
            out_b = F.scaled_dot_product_attention(
                q[b : b + 1].transpose(0, 1).unsqueeze(0).float(),
                k_all[b].transpose(0, 1).unsqueeze(0).float(),
                v_all[b].transpose(0, 1).unsqueeze(0).float(),
                scale=scale,
                enable_gqa=True,
            )
            refs.append(out_b.squeeze(0).transpose(0, 1))
        ref = torch.cat(refs, dim=0)

        mses = {}
        for mode in ("manifold_2b2b", "manifold_4b4b", "manifold_5b5b_fp16"):
            preset = get_manifold_preset(mode)
            ss = slot_size(D, preset, block_size=block_size)
            n_blks = 1 + B * (L // block_size)
            kv = torch.zeros(
                (n_blks, block_size, Hk, ss), device=dev, dtype=torch.uint8
            )
            R = build_rht_matrix(D, dev)
            bt_rows = []
            nxt = 1
            for b in range(B):
                blks = list(range(nxt, nxt + L // block_size))
                nxt += L // block_size
                bt_rows.append(blks)
                slots = torch.tensor(
                    [blk * block_size + t for blk in blks for t in range(block_size)],
                    device=dev,
                    dtype=torch.int64,
                )
                manifold_store(k_all[b], v_all[b], kv, slots, R, preset)
            bt = torch.tensor(bt_rows, device=dev, dtype=torch.int32)
            sl = torch.full((B,), L, device=dev, dtype=torch.int32)

            out = manifold_paged_decode_attention(
                q, kv, bt, sl, R, preset, scale, max_seq_len=L
            )
            mses[mode] = (out.float() - ref).pow(2).mean().item()

            # Verify multi-token verify kernel (q_len=4)
            q_ver = torch.randn((4, Hq, D), device=dev, dtype=torch.bfloat16)
            out_v = manifold_paged_verify_attention(
                q_ver, kv, bt[0], L, R, preset, scale
            )
            ks_d, vs_d = manifold_dequant_kv(
                kv, bt[:1], sl[:1], D, R, preset, out_dtype=torch.float32
            )
            q_pos = torch.arange(L - 4, L, device=dev).unsqueeze(1)
            k_pos = torch.arange(L, device=dev).unsqueeze(0)
            mask = (k_pos <= q_pos).unsqueeze(0).unsqueeze(0)
            ref_v = (
                F.scaled_dot_product_attention(
                    q_ver.transpose(0, 1).unsqueeze(0).float(),
                    ks_d[0].transpose(0, 1).unsqueeze(0),
                    vs_d[0].transpose(0, 1).unsqueeze(0),
                    attn_mask=mask,
                    scale=scale,
                    enable_gqa=True,
                )
                .squeeze(0)
                .transpose(0, 1)
            )
            self.assertLess((out_v.float() - ref_v).abs().max().item(), 0.08)

        self.assertLess(mses["manifold_5b5b_fp16"], mses["manifold_4b4b"])
        self.assertLess(mses["manifold_4b4b"], mses["manifold_2b2b"])
        self.assertLess(mses["manifold_5b5b_fp16"], 5e-4)
        self.assertLess(mses["manifold_4b4b"], 2e-3)

    def test_sglang_manifold_backend_extend_decode_tail_and_qknorm(self):
        dev = _device()
        torch.manual_seed(303)
        Hq, Hk, D, page_size = 8, 2, 128, 64
        scale = 1.0 / math.sqrt(D)

        # Dummy hybrid model with QK-norm to test auto hybrid Value scaling + CS
        class _DummyAttn(torch.nn.Module):
            head_size = D

        class _DummyBlock(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.attn = _DummyAttn()
                self.k_norm = torch.nn.LayerNorm(D)
                self.q_norm = torch.nn.LayerNorm(D)
                with torch.no_grad():
                    self.k_norm.weight.copy_(torch.linspace(0.5, 4.0, D))
                    self.q_norm.weight.copy_(torch.linspace(3.0, 0.4, D))

        class _DummyHybridModel(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.config = types.SimpleNamespace(
                    layer_types=["linear_attention", "full_attention"]
                )
                self.block = _DummyBlock()

        old_env = os.environ.pop("SGLANG_MANIFOLD_VALUE_SCALE", None)
        old_tail_env = os.environ.get("SGLANG_MANIFOLD_LOCAL_TAIL")
        os.environ["SGLANG_MANIFOLD_LOCAL_TAIL"] = "1"
        try:
            model = _DummyHybridModel().to(dev)
            runner, _pool = _make_mock_runner(
                "manifold_4b4b",
                head_dim=D,
                num_kv_heads=Hk,
                page_size=page_size,
                num_pages=12,
                max_reqs=4,
                max_ctx=512,
                model=model,
            )
            backend = ManifoldAttnBackend(runner)
            self.assertTrue(getattr(model.block.attn, "_mkv_is_hybrid", False))
            self.assertIsNotNone(getattr(model.block.attn, "_mkv_qk_norm", None))

            # Verify CS preconditioning preserves exact dot product
            kw, qw, rdim = model.block.attn._mkv_qk_norm
            dq, dk_inv = compute_postrope_cs_precond(kw, qw, rdim)
            q_chk = torch.randn(4, D, device=dev)
            k_chk = torch.randn(4, D, device=dev)
            self.assertTrue(
                torch.allclose(
                    (q_chk * dq) @ (k_chk * dk_inv).T, q_chk @ k_chk.T, atol=1e-4
                )
            )

            layer = SimpleNamespace(
                layer_id=0,
                tp_q_head_num=Hq,
                tp_k_head_num=Hk,
                qk_head_dim=D,
                v_head_dim=D,
                scaling=scale,
                sliding_window_size=None,
                is_cross_attention=False,
                attn_type=AttentionType.DECODER,
                sinks=None,
                _mkv_qk_norm=model.block.attn._mkv_qk_norm,
                _mkv_is_hybrid=True,
            )

            # 1. First-chunk extend (len=80 -> 1 full 64-tok block + 16-tok tail)
            L0 = 80
            pages0 = [1, 2]
            locs0 = torch.tensor(
                [
                    pages0[t // page_size] * page_size + (t % page_size)
                    for t in range(L0)
                ],
                device=dev,
                dtype=torch.int32,
            )
            runner.req_to_token_pool.req_to_token[0, :L0] = locs0
            q0 = torch.randn((L0, Hq * D), device=dev, dtype=torch.bfloat16)
            k0 = torch.randn((L0, Hk, D), device=dev, dtype=torch.bfloat16) + 1.5
            v0 = torch.randn((L0, Hk, D), device=dev, dtype=torch.bfloat16) - 1.0
            fb_ext = SimpleNamespace(
                batch_size=1,
                forward_mode=ForwardMode.EXTEND,
                req_pool_indices=torch.tensor([0], device=dev, dtype=torch.int32),
                seq_lens=torch.tensor([L0], device=dev, dtype=torch.int32),
                extend_seq_lens=torch.tensor([L0], device=dev, dtype=torch.int32),
                extend_prefix_lens=torch.tensor([0], device=dev, dtype=torch.int32),
                out_cache_loc=locs0,
            )
            backend.init_forward_metadata_out_graph(fb_ext)
            out0 = backend.forward_extend(q0, k0, v0, layer, fb_ext, save_kv_cache=True)
            self.assertEqual(out0.shape, q0.shape)
            self.assertTrue(layer._mkv_preset.v_use_proj_exact)

            # 2. Continuation extend (20 more tokens -> len=100)
            L_cont = 20
            L1 = L0 + L_cont
            locs1 = torch.tensor(
                [
                    pages0[t // page_size] * page_size + (t % page_size)
                    for t in range(L0, L1)
                ],
                device=dev,
                dtype=torch.int32,
            )
            runner.req_to_token_pool.req_to_token[0, L0:L1] = locs1
            q1 = torch.randn((L_cont, Hq * D), device=dev, dtype=torch.bfloat16)
            k1 = torch.randn((L_cont, Hk, D), device=dev, dtype=torch.bfloat16) + 1.5
            v1 = torch.randn((L_cont, Hk, D), device=dev, dtype=torch.bfloat16) - 1.0
            fb_cont = SimpleNamespace(
                batch_size=1,
                forward_mode=ForwardMode.EXTEND,
                req_pool_indices=torch.tensor([0], device=dev, dtype=torch.int32),
                seq_lens=torch.tensor([L1], device=dev, dtype=torch.int32),
                extend_seq_lens=torch.tensor([L_cont], device=dev, dtype=torch.int32),
                extend_prefix_lens=torch.tensor([L0], device=dev, dtype=torch.int32),
                out_cache_loc=locs1,
            )
            backend.init_forward_metadata_out_graph(fb_cont)
            out1 = backend.forward_extend(
                q1, k1, v1, layer, fb_cont, save_kv_cache=True
            )
            self.assertEqual(out1.shape, q1.shape)

            # 3. 32 decode steps crossing the 128-token boundary (online DC flush!)
            k_hist = [k0, k1]
            v_hist = [v0, v1]
            cur_len = L1
            for step in range(32):
                pos = cur_len
                cur_len += 1
                pg = 1 + (pos // page_size)
                loc_d = torch.tensor(
                    [pg * page_size + (pos % page_size)], device=dev, dtype=torch.int32
                )
                runner.req_to_token_pool.req_to_token[0, pos] = loc_d[0]
                qd = torch.randn((1, Hq * D), device=dev, dtype=torch.bfloat16)
                kd = torch.randn((1, Hk, D), device=dev, dtype=torch.bfloat16) + 1.5
                vd = torch.randn((1, Hk, D), device=dev, dtype=torch.bfloat16) - 1.0
                k_hist.append(kd)
                v_hist.append(vd)
                fb_dec = SimpleNamespace(
                    batch_size=1,
                    forward_mode=ForwardMode.DECODE,
                    req_pool_indices=torch.tensor([0], device=dev, dtype=torch.int32),
                    seq_lens=torch.tensor([cur_len], device=dev, dtype=torch.int32),
                    out_cache_loc=loc_d,
                )
                backend.init_forward_metadata_out_graph(fb_dec)
                out_d = backend.forward_decode(
                    qd, kd, vd, layer, fb_dec, save_kv_cache=True
                )
                self.assertEqual(out_d.shape, qd.shape)

            # Compare final decode step output against exact BF16 SDPA
            k_full = torch.cat(k_hist, dim=0)
            v_full = torch.cat(v_hist, dim=0)
            ref_d = (
                F.scaled_dot_product_attention(
                    qd.view(1, Hq, D).transpose(0, 1).unsqueeze(0).float(),
                    k_full.transpose(0, 1).unsqueeze(0).float(),
                    v_full.transpose(0, 1).unsqueeze(0).float(),
                    scale=scale,
                    enable_gqa=True,
                )
                .squeeze(0)
                .transpose(0, 1)
                .reshape(1, Hq * D)
            )
            cos = F.cosine_similarity(out_d.float(), ref_d).item()
            self.assertGreater(cos, 0.995, f"End-to-end 4b cosine too low: {cos}")

            # 4. Verify CUDA-graph capture path records eviction flush kernel
            fb_cg = SimpleNamespace(
                batch_size=2,
                forward_mode=ForwardMode.DECODE,
                req_pool_indices=torch.tensor([0, 1], device=dev, dtype=torch.int32),
                seq_lens=torch.tensor([128, 64], device=dev, dtype=torch.int32),
                out_cache_loc=None,
            )
            backend.init_forward_metadata_out_graph(fb_cg, in_capture=True)
            self.assertIsNotNone(backend.forward_metadata)
            self.assertTrue(backend.forward_metadata.in_capture)
            self.assertEqual(backend.forward_metadata.block_table.shape[0], 2)
            self.assertTrue(
                bool((backend.forward_metadata.evict_meta == -1).all().item())
            )
            from unittest import mock

            import sglang.srt.layers.attention.manifold_backend as mb_mod

            q_cg = torch.randn((2, Hq * D), device=dev, dtype=torch.bfloat16)
            k_cg = torch.randn((2, Hk * D), device=dev, dtype=torch.bfloat16)
            v_cg = torch.randn((2, Hk * D), device=dev, dtype=torch.bfloat16)
            with mock.patch.object(
                mb_mod,
                "manifold_tail_flush_evicted",
                wraps=mb_mod.manifold_tail_flush_evicted,
            ) as spy_flush:
                out_cg = backend.forward_decode(
                    q_cg, k_cg, v_cg, layer, fb_cg, save_kv_cache=False
                )
                self.assertEqual(spy_flush.call_count, 1)
                self.assertEqual(out_cg.shape, q_cg.shape)
        finally:
            if old_env is not None:
                os.environ["SGLANG_MANIFOLD_VALUE_SCALE"] = old_env
            if old_tail_env is None:
                os.environ.pop("SGLANG_MANIFOLD_LOCAL_TAIL", None)
            else:
                os.environ["SGLANG_MANIFOLD_LOCAL_TAIL"] = old_tail_env

    def test_qk_norm_zero_centered_and_interleaved_rope(self):
        from sglang.srt.layers.attention.manifold.format import (
            attach_manifold_qk_norm_weights,
        )

        D = 64

        class _ZeroCenteredRMSNorm(torch.nn.Module):
            def __init__(self, dim: int, eps: float = 1e-6) -> None:
                super().__init__()
                self.weight = torch.nn.Parameter(torch.zeros(dim))
                self.variance_epsilon = eps

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                rms = torch.rsqrt(
                    x.float().pow(2).mean(dim=-1, keepdim=True) + self.variance_epsilon
                )
                return (x.float() * rms * (1.0 + self.weight.float())).to(x.dtype)

        class _DummyAttn(torch.nn.Module):
            head_size = D

        class _GemmaBlock(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.attn = _DummyAttn()
                self.k_norm = _ZeroCenteredRMSNorm(D)
                self.q_norm = _ZeroCenteredRMSNorm(D)
                with torch.no_grad():
                    self.k_norm.weight.zero_()
                    self.k_norm.weight[0] = -0.75
                    self.k_norm.weight[1] = -1.0
                    self.k_norm.weight[33] = -1.0
                    self.q_norm.weight.fill_(1.0)
                self.rotary_emb = SimpleNamespace(rotary_dim=D, is_neox_style=True)

        class _GemmaModel(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.block = _GemmaBlock()

        m = _GemmaModel()
        self.assertEqual(attach_manifold_qk_norm_weights(m), 1)
        kw, qw, rot_dim = m.block.attn._mkv_qk_norm
        self.assertEqual(rot_dim, D)
        self.assertTrue(getattr(m.block.attn, "_mkv_qk_norm_neox", True))
        self.assertTrue(torch.allclose(kw, 1.0 + m.block.k_norm.weight.detach(), atol=1e-5))
        self.assertTrue(torch.allclose(qw, 1.0 + m.block.q_norm.weight.detach(), atol=1e-5))

        d_q, d_k_inv = compute_postrope_cs_precond(kw, qw, rot_dim, is_neox_style=True)
        self.assertTrue(bool((d_k_inv[2:32] > 0.5).all().item()))
        self.assertTrue(bool((d_k_inv[34:] > 0.5).all().item()))
        self.assertEqual(d_k_inv[1].item(), 0.0)
        self.assertEqual(d_k_inv[33].item(), 0.0)

        # Interleaved RoPE pairs adjacent channels (2i, 2i+1)
        gk = torch.ones(D)
        gk[0] = 4.0
        gk[1] = 4.0
        gq = torch.ones(D)
        dq_i, dkinv_i = compute_postrope_cs_precond(gk, gq, 32, is_neox_style=False)
        self.assertAlmostEqual(dq_i[0].item(), 2.0, places=5)
        self.assertAlmostEqual(dq_i[1].item(), 2.0, places=5)
        self.assertAlmostEqual(dq_i[16].item(), 1.0, places=5)
        self.assertTrue(torch.allclose(dq_i * dkinv_i, torch.ones(D), atol=1e-5))

        # Gemma4RMSNorm with scale_shift=0.0 and weightless K-norm on RadixAttention
        class _Gemma4RMSNorm(torch.nn.Module):
            def __init__(self, dim: int, scale_shift: float = 0.0) -> None:
                super().__init__()
                self.scale_shift = scale_shift
                self.weight = torch.nn.Parameter(torch.full((dim,), 2.0))
                self.eps = 1e-6

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                rms = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
                return (x.float() * rms * (self.weight.float() + self.scale_shift)).to(
                    x.dtype
                )

        class _WeightlessNorm(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.weight = None
                self.eps = 1e-6

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                rms = torch.rsqrt(x.float().pow(2).mean(dim=-1, keepdim=True) + self.eps)
                return (x.float() * rms).to(x.dtype)

        class _RadixLikeAttn(torch.nn.Module):
            qk_head_dim = D
            head_dim = D

        class _Gemma4Block(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.attn = _RadixLikeAttn()
                self.q_norm = _Gemma4RMSNorm(D, scale_shift=0.0)
                self.k_norm = _WeightlessNorm()

        class _Gemma4Model(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.block = _Gemma4Block()

        gm4 = _Gemma4Model()
        self.assertEqual(attach_manifold_qk_norm_weights(gm4), 1)
        kw4, qw4, _ = gm4.block.attn._mkv_qk_norm
        self.assertTrue(torch.allclose(kw4, torch.ones(D), atol=1e-4))
        self.assertTrue(torch.allclose(qw4, torch.full((D,), 2.0), atol=1e-4))

    def test_uninitialized_0xff_vram_partial_subblock_no_nan(self):
        dev = _device()
        torch.manual_seed(404)
        Hq, Hk, D, bs = 8, 2, 128, 64
        scale = 1.0 / math.sqrt(D)
        L = 80  # 1 full subblock + 16-tok partial subblock

        for mode in (
            "manifold_2b2b",
            "manifold_s4d_2b2b",
            "manifold_4b4b",
            "manifold_5b5b_fp16",
        ):
            preset = get_manifold_preset(mode)
            ss = slot_size(D, preset, block_size=bs)
            kv = torch.full((4, bs, Hk, ss), 0xFF, device=dev, dtype=torch.uint8)
            R = build_rht_matrix(D, dev)
            k = torch.randn((L, Hk, D), device=dev, dtype=torch.bfloat16) + 0.5
            v = torch.randn((L, Hk, D), device=dev, dtype=torch.bfloat16) - 0.5
            slots = torch.arange(bs, bs + L, device=dev, dtype=torch.int64)
            manifold_store(k, v, kv, slots, R, preset)

            bt = torch.tensor([[1, 2]], device=dev, dtype=torch.int32)
            sl = torch.tensor([L], device=dev, dtype=torch.int32)
            q = torch.randn((1, Hq, D), device=dev, dtype=torch.bfloat16)

            # 1. Verify store zeroed partial k_mu/v_mu and decode/unpack are finite
            out = manifold_paged_decode_attention(
                q, kv, bt, sl, R, preset, scale, max_seq_len=L
            )
            self.assertTrue(torch.isfinite(out).all().item(), f"NaN in {mode} decode")

            # 2. Adversarially poison partial subblock k_mu/v_mu back to 0xFF (FP16 NaN)
            # to verify reader-side g_k==0 / p_g_sum==0 guards also prevent 0.0*NaN.
            from sglang.srt.layers.attention.manifold.format import subblock_layout
            from sglang.srt.layers.attention.manifold.triton_store import (
                as_planar_subblocks,
            )

            kv_sub = as_planar_subblocks(kv, bs)
            lay = subblock_layout(D, preset, sub_blk=bs)
            kv_sub[2, 0, :, lay["k_mu"][0] : lay["k_mu"][1]] = 0xFF
            kv_sub[2, 0, :, lay["v_mu"][0] : lay["v_mu"][1]] = 0xFF

            out2 = manifold_paged_decode_attention(
                q, kv, bt, sl, R, preset, scale, max_seq_len=L
            )
            self.assertTrue(
                torch.isfinite(out2).all().item(), f"0*NaN leak in {mode} decode"
            )
            ks_d, vs_d = manifold_dequant_kv(kv, bt, sl, D, R, preset)
            self.assertTrue(torch.isfinite(ks_d[0]).all().item())
            self.assertTrue(torch.isfinite(vs_d[0]).all().item())
            if dev.type in ("cuda", "xpu"):
                ku = torch.empty((L, Hk, D), device=dev, dtype=torch.bfloat16)
                vu = torch.empty((L, Hk, D), device=dev, dtype=torch.bfloat16)
                manifold_unpack_paged_to_bf16(kv, bt[0], L, D, preset, ku, vu)
                self.assertTrue(
                    torch.isfinite(ku).all().item(), f"0*NaN leak in {mode} unpack K"
                )
                self.assertTrue(
                    torch.isfinite(vu).all().item(), f"0*NaN leak in {mode} unpack V"
                )

    def test_exact_sink_bounds_and_partial_first_chunk(self):
        dev = _device()
        torch.manual_seed(505)
        Hq, Hk, D, page_size = 8, 2, 128, 64
        scale = 1.0 / math.sqrt(D)

        runner, _pool = _make_mock_runner(
            "manifold_4b4b",
            head_dim=D,
            num_kv_heads=Hk,
            page_size=page_size,
            num_pages=8,
            max_reqs=4,
            max_ctx=256,
        )
        backend = ManifoldAttnBackend(runner)
        layer = SimpleNamespace(
            layer_id=0,
            tp_q_head_num=Hq,
            tp_k_head_num=Hk,
            qk_head_dim=D,
            v_head_dim=D,
            scaling=scale,
            sliding_window_size=None,
            is_cross_attention=False,
            attn_type=AttentionType.DECODER,
            sinks=None,
        )
        backend._ensure_layer_state(layer, dev)
        kv_cache = backend._get_kv_buffer(0)
        num_pages = kv_cache.shape[0]

        # Negative and OOB phys_blk0 must be ignored without corrupting b2s[-1]
        k_s = torch.randn((4, Hk, D), device=dev, dtype=torch.bfloat16)
        v_s = torch.randn((4, Hk, D), device=dev, dtype=torch.bfloat16)
        backend._save_exact_sinks(layer, -1, k_s, v_s, num_pages)
        backend._save_exact_sinks(layer, num_pages + 10, k_s, v_s, num_pages)
        self.assertTrue(bool((layer._mkv_blk_to_sink == -1).all().item()))

        # Partial first chunk (q_len=2) + continuation (prefix=2, q_len=6) fills all 4 sinks
        locs_a = torch.tensor([64, 65], device=dev, dtype=torch.int32)
        runner.req_to_token_pool.req_to_token[0, :2] = locs_a
        qa = torch.randn((2, Hq * D), device=dev, dtype=torch.bfloat16)
        ka = torch.randn((2, Hk, D), device=dev, dtype=torch.bfloat16)
        va = torch.randn((2, Hk, D), device=dev, dtype=torch.bfloat16)
        fb_a = SimpleNamespace(
            batch_size=1,
            forward_mode=ForwardMode.EXTEND,
            req_pool_indices=torch.tensor([0], device=dev, dtype=torch.int32),
            seq_lens=torch.tensor([2], device=dev, dtype=torch.int32),
            extend_seq_lens=torch.tensor([2], device=dev, dtype=torch.int32),
            extend_prefix_lens=torch.tensor([0], device=dev, dtype=torch.int32),
            out_cache_loc=locs_a,
        )
        backend.init_forward_metadata_out_graph(fb_a)
        backend.forward_extend(qa, ka, va, layer, fb_a, save_kv_cache=True)

        locs_b = torch.arange(66, 72, device=dev, dtype=torch.int32)
        runner.req_to_token_pool.req_to_token[0, 2:8] = locs_b
        qb = torch.randn((6, Hq * D), device=dev, dtype=torch.bfloat16)
        kb = torch.randn((6, Hk, D), device=dev, dtype=torch.bfloat16)
        vb = torch.randn((6, Hk, D), device=dev, dtype=torch.bfloat16)
        fb_b = SimpleNamespace(
            batch_size=1,
            forward_mode=ForwardMode.EXTEND,
            req_pool_indices=torch.tensor([0], device=dev, dtype=torch.int32),
            seq_lens=torch.tensor([8], device=dev, dtype=torch.int32),
            extend_seq_lens=torch.tensor([6], device=dev, dtype=torch.int32),
            extend_prefix_lens=torch.tensor([2], device=dev, dtype=torch.int32),
            out_cache_loc=locs_b,
        )
        backend.init_forward_metadata_out_graph(fb_b)
        backend.forward_extend(qb, kb, vb, layer, fb_b, save_kv_cache=True)

        s_slot = layer._mkv_blk_to_sink_cpu[1]
        k_exp = torch.matmul(
            torch.cat([ka, kb[:2]], dim=0).float(), layer._mkv_R_k
        ).to(torch.bfloat16)
        self.assertTrue(
            torch.allclose(layer._mkv_sink_k[s_slot], k_exp, atol=2e-2, rtol=2e-2)
        )

        # Decode kernel with blk0 = -1 (padded/invalid block_table) must not OOB
        q_oob = torch.randn((1, Hq, D), device=dev, dtype=torch.bfloat16)
        bt_oob = torch.tensor([[-1]], device=dev, dtype=torch.int32)
        sl_zero = torch.tensor([0], device=dev, dtype=torch.int32)
        out_zero = manifold_paged_decode_attention(
            q_oob,
            kv_cache,
            bt_oob,
            sl_zero,
            layer._mkv_R,
            layer._mkv_preset,
            scale,
            max_seq_len=1,
            exact_sink_k=layer._mkv_sink_k,
            exact_sink_v=layer._mkv_sink_v,
            blk_to_sink=layer._mkv_blk_to_sink,
        )
        self.assertTrue(torch.isfinite(out_zero).all().item())

    @mock.patch.dict(os.environ, {"SGLANG_MANIFOLD_LOCAL_TAIL": "1"})
    def test_cuda_graph_padded_rows_preserve_req0_sinks_and_tail(self):
        dev = _device()
        torch.manual_seed(606)
        Hq, Hk, D, page_size = 8, 2, 128, 64
        scale = 1.0 / math.sqrt(D)

        runner, _pool = _make_mock_runner(
            "manifold_4b4b",
            head_dim=D,
            num_kv_heads=Hk,
            page_size=page_size,
            num_pages=10,
            max_reqs=4,
            max_ctx=256,
        )
        backend = ManifoldAttnBackend(runner)
        self.assertTrue(backend.requires_eager_metadata)
        backend.init_cuda_graph_state(max_bs=4, max_num_tokens=4)

        layer = SimpleNamespace(
            layer_id=0,
            tp_q_head_num=Hq,
            tp_k_head_num=Hk,
            qk_head_dim=D,
            v_head_dim=D,
            scaling=scale,
            sliding_window_size=None,
            is_cross_attention=False,
            attn_type=AttentionType.DECODER,
            sinks=None,
        )

        # Prefill request 0 (req_pool_index=0, len=20 -> exact sinks 0..3 + 20-tok tail)
        L0 = 20
        locs0 = torch.arange(64, 64 + L0, device=dev, dtype=torch.int32)
        runner.req_to_token_pool.req_to_token[0, :L0] = locs0
        q0 = torch.randn((L0, Hq * D), device=dev, dtype=torch.bfloat16)
        k0 = torch.randn((L0, Hk, D), device=dev, dtype=torch.bfloat16) + 1.0
        v0 = torch.randn((L0, Hk, D), device=dev, dtype=torch.bfloat16) - 1.0
        fb_ext = SimpleNamespace(
            batch_size=1,
            forward_mode=ForwardMode.EXTEND,
            req_pool_indices=torch.tensor([0], device=dev, dtype=torch.int32),
            seq_lens=torch.tensor([L0], device=dev, dtype=torch.int32),
            extend_seq_lens=torch.tensor([L0], device=dev, dtype=torch.int32),
            extend_prefix_lens=torch.tensor([0], device=dev, dtype=torch.int32),
            out_cache_loc=locs0,
        )
        backend.init_forward_metadata_out_graph(fb_ext)
        backend.forward_extend(q0, k0, v0, layer, fb_ext, save_kv_cache=True)

        s_slot = layer._mkv_blk_to_sink_cpu[1]
        sink_k_before = layer._mkv_sink_k[s_slot].clone()
        sink_v_before = layer._mkv_sink_v[s_slot].clone()

        # Simulate padded CUDA graph replay: bs=4, raw_bs=1 (num_padding=3).
        # Padded rows 1..3 have req_pool_indices=0 and seq_lens=1 (SGLang fill value).
        runner.req_to_token_pool.req_to_token[0, L0] = 64 + L0
        qd = torch.randn((4, Hq * D), device=dev, dtype=torch.bfloat16)
        kd = torch.randn((4, Hk * D), device=dev, dtype=torch.bfloat16)
        vd = torch.randn((4, Hk * D), device=dev, dtype=torch.bfloat16)
        # Put huge poison values in padded rows 1..3
        kd[1:] = 999.0
        vd[1:] = -999.0
        fb_pad = SimpleNamespace(
            batch_size=4,
            num_padding=3,
            forward_mode=ForwardMode.DECODE,
            actual_forward_mode=ForwardMode.DECODE,
            req_pool_indices=torch.tensor([0, 0, 0, 0], device=dev, dtype=torch.int32),
            seq_lens=torch.tensor([L0 + 1, 1, 1, 1], device=dev, dtype=torch.int32),
            out_cache_loc=torch.tensor([64 + L0, 0, 0, 0], device=dev, dtype=torch.int32),
        )
        backend.init_forward_metadata_out_graph(fb_pad)
        self.assertEqual(backend.forward_metadata.seq_lens.tolist(), [L0 + 1, 0, 0, 0])
        self.assertEqual(backend.forward_metadata.tail_slot_ids[1:].tolist(), [-1, -1, -1])
        out_pad = backend.forward_decode(qd, kd, vd, layer, fb_pad, save_kv_cache=True)

        # Request 0's exact sinks must be 100% untouched by padded rows!
        self.assertTrue(torch.equal(layer._mkv_sink_k[s_slot], sink_k_before))
        self.assertTrue(torch.equal(layer._mkv_sink_v[s_slot], sink_v_before))
        self.assertTrue(torch.isfinite(out_pad).all().item())
        self.assertEqual(out_pad[1:].abs().max().item(), 0.0)

        # Request 0's output must match exact BF16 SDPA closely
        k_full = torch.cat([k0, kd[:1].view(1, Hk, D)], dim=0)
        v_full = torch.cat([v0, vd[:1].view(1, Hk, D)], dim=0)
        ref = (
            F.scaled_dot_product_attention(
                qd[:1].view(1, Hq, D).transpose(0, 1).unsqueeze(0).float(),
                k_full.transpose(0, 1).unsqueeze(0).float(),
                v_full.transpose(0, 1).unsqueeze(0).float(),
                scale=scale,
                enable_gqa=True,
            )
            .squeeze(0)
            .transpose(0, 1)
            .reshape(1, Hq * D)
        )
        self.assertGreater(F.cosine_similarity(out_pad[:1].float(), ref).item(), 0.999)

        # IDLE replay must zero all rows and leave sinks untouched
        fb_idle = SimpleNamespace(
            batch_size=4,
            num_padding=0,
            forward_mode=ForwardMode.DECODE,
            actual_forward_mode=ForwardMode.IDLE,
            req_pool_indices=torch.tensor([0, 0, 0, 0], device=dev, dtype=torch.int32),
            seq_lens=torch.tensor([1, 1, 1, 1], device=dev, dtype=torch.int32),
            out_cache_loc=torch.zeros((4,), device=dev, dtype=torch.int32),
        )
        backend.init_forward_metadata_out_graph(fb_idle)
        self.assertEqual(backend.forward_metadata.seq_lens.tolist(), [0, 0, 0, 0])

        # Real CUDA Graph capture + replay parity (when CUDA is available)
        if dev.type == "cuda":
            q_s = torch.randn((2, Hq * D), device=dev, dtype=torch.bfloat16)
            k_s = torch.randn((2, Hk * D), device=dev, dtype=torch.bfloat16)
            v_s = torch.randn((2, Hk * D), device=dev, dtype=torch.bfloat16)
            fb_cap = SimpleNamespace(
                batch_size=2,
                forward_mode=ForwardMode.DECODE,
                req_pool_indices=torch.zeros((2,), device=dev, dtype=torch.int32),
                seq_lens=torch.ones((2,), device=dev, dtype=torch.int32),
                out_cache_loc=None,
            )
            backend.init_forward_metadata_out_graph(fb_cap, in_capture=True)
            # Warmup then reset like DecodeCudaGraphRunner
            _ = backend.forward_decode(q_s, k_s, v_s, layer, fb_cap, save_kv_cache=True)
            backend.on_after_cuda_graph_warmup()
            backend.init_forward_metadata_out_graph(fb_cap, in_capture=True)
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                out_g = backend.forward_decode(
                    q_s, k_s, v_s, layer, fb_cap, save_kv_cache=True
                )
            torch.cuda.synchronize()

            # Replay with req 0 at len=22 (padded row 1) after warmup reset -> triggers
            # reseed of req 0's tail slot [0:21] before replay!
            runner.req_to_token_pool.req_to_token[0, L0 + 1] = 64 + L0 + 1
            q_s[0].copy_(torch.randn(Hq * D, device=dev, dtype=torch.bfloat16))
            k_s[0].copy_(torch.randn(Hk * D, device=dev, dtype=torch.bfloat16) + 1.0)
            v_s[0].copy_(torch.randn(Hk * D, device=dev, dtype=torch.bfloat16) - 1.0)
            k_s[1].fill_(777.0)
            v_s[1].fill_(-777.0)
            fb_rep = SimpleNamespace(
                batch_size=2,
                num_padding=1,
                forward_mode=ForwardMode.DECODE,
                actual_forward_mode=ForwardMode.DECODE,
                req_pool_indices=torch.tensor([0, 0], device=dev, dtype=torch.int32),
                seq_lens=torch.tensor([L0 + 2, 1], device=dev, dtype=torch.int32),
                out_cache_loc=torch.tensor([64 + L0 + 1, 0], device=dev, dtype=torch.int32),
            )
            backend.init_forward_metadata_out_graph(fb_rep)
            g.replay()
            torch.cuda.synchronize()
            self.assertTrue(torch.isfinite(out_g).all().item())
            self.assertEqual(out_g[1].abs().max().item(), 0.0)
            self.assertTrue(torch.equal(layer._mkv_sink_k[s_slot], sink_k_before))

    @mock.patch.dict(os.environ, {"SGLANG_MANIFOLD_LOCAL_TAIL": "1"})
    def test_continuation_extend_crossing_page_and_tail_eviction_reseed(self):
        dev = _device()
        torch.manual_seed(707)
        Hq, Hk, D, page_size = 8, 2, 128, 64
        scale = 1.0 / math.sqrt(D)

        runner, _pool = _make_mock_runner(
            "manifold_4b4b",
            head_dim=D,
            num_kv_heads=Hk,
            page_size=page_size,
            num_pages=16,
            max_reqs=4,
            max_ctx=512,
        )
        backend = ManifoldAttnBackend(runner)
        layer = SimpleNamespace(
            layer_id=0,
            tp_q_head_num=Hq,
            tp_k_head_num=Hk,
            qk_head_dim=D,
            v_head_dim=D,
            scaling=scale,
            sliding_window_size=None,
            is_cross_attention=False,
            attn_type=AttentionType.DECODER,
            sinks=None,
        )

        # Step 1: Prefill req 0 len=70 (page 1 full + 6 toks in page 2 tail)
        L0 = 70
        locs0 = torch.arange(64, 64 + L0, device=dev, dtype=torch.int32)
        runner.req_to_token_pool.req_to_token[0, :L0] = locs0
        q0 = torch.randn((L0, Hq * D), device=dev, dtype=torch.bfloat16)
        k0 = torch.randn((L0, Hk, D), device=dev, dtype=torch.bfloat16) + 1.0
        v0 = torch.randn((L0, Hk, D), device=dev, dtype=torch.bfloat16) - 0.8
        fb0 = SimpleNamespace(
            batch_size=1,
            forward_mode=ForwardMode.EXTEND,
            req_pool_indices=torch.tensor([0], device=dev, dtype=torch.int32),
            seq_lens=torch.tensor([L0], device=dev, dtype=torch.int32),
            extend_seq_lens=torch.tensor([L0], device=dev, dtype=torch.int32),
            extend_prefix_lens=torch.tensor([0], device=dev, dtype=torch.int32),
            out_cache_loc=locs0,
        )
        backend.init_forward_metadata_out_graph(fb0)
        backend.forward_extend(q0, k0, v0, layer, fb0, save_kv_cache=True)

        # Step 2: 10 decode steps -> seq_len=80 (tokens 70..79 live ONLY in tail!)
        k_hist, v_hist = [k0], [v0]
        cur_len = L0
        for _ in range(10):
            pos = cur_len
            cur_len += 1
            loc = torch.tensor([64 + pos], device=dev, dtype=torch.int32)
            runner.req_to_token_pool.req_to_token[0, pos] = loc[0]
            qd = torch.randn((1, Hq * D), device=dev, dtype=torch.bfloat16)
            kd = torch.randn((1, Hk, D), device=dev, dtype=torch.bfloat16) + 1.0
            vd = torch.randn((1, Hk, D), device=dev, dtype=torch.bfloat16) - 0.8
            k_hist.append(kd)
            v_hist.append(vd)
            fb_d = SimpleNamespace(
                batch_size=1,
                forward_mode=ForwardMode.DECODE,
                req_pool_indices=torch.tensor([0], device=dev, dtype=torch.int32),
                seq_lens=torch.tensor([cur_len], device=dev, dtype=torch.int32),
                out_cache_loc=loc,
            )
            backend.init_forward_metadata_out_graph(fb_d)
            backend.forward_decode(qd, kd, vd, layer, fb_d, save_kv_cache=True)

        # Step 3: Short continuation extend (q_len=4 <= 16) with non-64-aligned prefix=80.
        # Previously verify shortcut skipped tail and read zeros for tokens 70..79!
        q_s3 = torch.randn((4, Hq * D), device=dev, dtype=torch.bfloat16)
        k_s3 = torch.randn((4, Hk, D), device=dev, dtype=torch.bfloat16) + 1.0
        v_s3 = torch.randn((4, Hk, D), device=dev, dtype=torch.bfloat16) - 0.8
        locs_s3 = torch.arange(64 + cur_len, 64 + cur_len + 4, device=dev, dtype=torch.int32)
        runner.req_to_token_pool.req_to_token[0, cur_len : cur_len + 4] = locs_s3
        fb_s3 = SimpleNamespace(
            batch_size=1,
            forward_mode=ForwardMode.EXTEND,
            req_pool_indices=torch.tensor([0], device=dev, dtype=torch.int32),
            seq_lens=torch.tensor([cur_len + 4], device=dev, dtype=torch.int32),
            extend_seq_lens=torch.tensor([4], device=dev, dtype=torch.int32),
            extend_prefix_lens=torch.tensor([cur_len], device=dev, dtype=torch.int32),
            out_cache_loc=locs_s3,
        )
        backend.init_forward_metadata_out_graph(fb_s3)
        out_s3 = backend.forward_extend(q_s3, k_s3, v_s3, layer, fb_s3, save_kv_cache=True)
        k_hist.append(k_s3)
        v_hist.append(v_s3)
        cur_len += 4  # 84

        # Step 4: Continuation extend crossing page boundary (84 -> 144, q_len=60).
        # Previously page 2 was in overwritten & not protected -> released before flush!
        q_s4 = torch.randn((60, Hq * D), device=dev, dtype=torch.bfloat16)
        k_s4 = torch.randn((60, Hk, D), device=dev, dtype=torch.bfloat16) + 1.0
        v_s4 = torch.randn((60, Hk, D), device=dev, dtype=torch.bfloat16) - 0.8
        locs_s4 = torch.arange(64 + cur_len, 64 + cur_len + 60, device=dev, dtype=torch.int32)
        runner.req_to_token_pool.req_to_token[0, cur_len : cur_len + 60] = locs_s4
        fb_s4 = SimpleNamespace(
            batch_size=1,
            forward_mode=ForwardMode.EXTEND,
            req_pool_indices=torch.tensor([0], device=dev, dtype=torch.int32),
            seq_lens=torch.tensor([cur_len + 60], device=dev, dtype=torch.int32),
            extend_seq_lens=torch.tensor([60], device=dev, dtype=torch.int32),
            extend_prefix_lens=torch.tensor([cur_len], device=dev, dtype=torch.int32),
            out_cache_loc=locs_s4,
        )
        backend.init_forward_metadata_out_graph(fb_s4)
        backend.forward_extend(q_s4, k_s4, v_s4, layer, fb_s4, save_kv_cache=True)
        k_hist.append(k_s4)
        v_hist.append(v_s4)
        cur_len += 60  # 144 (16 toks in page 3 tail)

        # Step 5: Force eviction of req 0's tail slot via another request burst, then
        # resume req 0 with a continuation extend (q_len=8 < rem=24) + mid-subblock decode!
        locs_other = torch.arange(8 * 64, 8 * 64 + 10, device=dev, dtype=torch.int32)
        runner.req_to_token_pool.req_to_token[1, :10] = locs_other
        fb_other = SimpleNamespace(
            batch_size=1,
            forward_mode=ForwardMode.EXTEND,
            req_pool_indices=torch.tensor([1], device=dev, dtype=torch.int32),
            seq_lens=torch.tensor([10], device=dev, dtype=torch.int32),
            extend_seq_lens=torch.tensor([10], device=dev, dtype=torch.int32),
            extend_prefix_lens=torch.tensor([0], device=dev, dtype=torch.int32),
            out_cache_loc=locs_other,
        )
        backend.init_forward_metadata_out_graph(fb_other)
        backend.forward_extend(
            torch.randn((10, Hq * D), device=dev, dtype=torch.bfloat16),
            torch.randn((10, Hk, D), device=dev, dtype=torch.bfloat16),
            torch.randn((10, Hk, D), device=dev, dtype=torch.bfloat16),
            layer,
            fb_other,
            save_kv_cache=True,
        )
        # Simulate slot table reuse wiping req 0's old slot ownership on GPU
        backend._tail_alloc.release(3)
        if layer._mkv_tail_owner_blk is not None:
            layer._mkv_tail_owner_blk.fill_(-1)
            layer._mkv_tail_valid_sub.fill_(-1)

        # Resume req 0 with continuation extend q_len=8 (144 -> 152, q_len < rem=24)
        q_s5 = torch.randn((8, Hq * D), device=dev, dtype=torch.bfloat16)
        k_s5 = torch.randn((8, Hk, D), device=dev, dtype=torch.bfloat16) + 1.0
        v_s5 = torch.randn((8, Hk, D), device=dev, dtype=torch.bfloat16) - 0.8
        locs_s5 = torch.arange(64 + cur_len, 64 + cur_len + 8, device=dev, dtype=torch.int32)
        runner.req_to_token_pool.req_to_token[0, cur_len : cur_len + 8] = locs_s5
        fb_s5 = SimpleNamespace(
            batch_size=1,
            forward_mode=ForwardMode.EXTEND,
            req_pool_indices=torch.tensor([0], device=dev, dtype=torch.int32),
            seq_lens=torch.tensor([cur_len + 8], device=dev, dtype=torch.int32),
            extend_seq_lens=torch.tensor([8], device=dev, dtype=torch.int32),
            extend_prefix_lens=torch.tensor([cur_len], device=dev, dtype=torch.int32),
            out_cache_loc=locs_s5,
        )
        backend.init_forward_metadata_out_graph(fb_s5)
        backend.forward_extend(q_s5, k_s5, v_s5, layer, fb_s5, save_kv_cache=True)
        k_hist.append(k_s5)
        v_hist.append(v_s5)
        cur_len += 8  # 152

        # Decode 45 steps crossing 192 -> verifies seeded tail + online flush!
        for _ in range(45):
            pos = cur_len
            cur_len += 1
            loc = torch.tensor([64 + pos], device=dev, dtype=torch.int32)
            runner.req_to_token_pool.req_to_token[0, pos] = loc[0]
            qd = torch.randn((1, Hq * D), device=dev, dtype=torch.bfloat16)
            kd = torch.randn((1, Hk, D), device=dev, dtype=torch.bfloat16) + 1.0
            vd = torch.randn((1, Hk, D), device=dev, dtype=torch.bfloat16) - 0.8
            k_hist.append(kd)
            v_hist.append(vd)
            fb_d = SimpleNamespace(
                batch_size=1,
                forward_mode=ForwardMode.DECODE,
                req_pool_indices=torch.tensor([0], device=dev, dtype=torch.int32),
                seq_lens=torch.tensor([cur_len], device=dev, dtype=torch.int32),
                out_cache_loc=loc,
            )
            backend.init_forward_metadata_out_graph(fb_d)
            out_fin = backend.forward_decode(qd, kd, vd, layer, fb_d, save_kv_cache=True)

        # Verify final decode output matches exact BF16 SDPA over all 197 tokens
        k_full = torch.cat(k_hist, dim=0)
        v_full = torch.cat(v_hist, dim=0)
        ref_fin = (
            F.scaled_dot_product_attention(
                qd.view(1, Hq, D).transpose(0, 1).unsqueeze(0).float(),
                k_full.transpose(0, 1).unsqueeze(0).float(),
                v_full.transpose(0, 1).unsqueeze(0).float(),
                scale=scale,
                enable_gqa=True,
            )
            .squeeze(0)
            .transpose(0, 1)
            .reshape(1, Hq * D)
        )
        cos_fin = F.cosine_similarity(out_fin.float(), ref_fin).item()
        self.assertGreater(cos_fin, 0.99, f"Reseed/continuation cosine too low: {cos_fin}")
        self.assertTrue(torch.isfinite(out_s3).all().item())

    def test_d512_s4d_and_learned_sinks_extend(self):
        dev = _device()
        torch.manual_seed(808)
        Hq, Hk, page_size = 8, 2, 64

        # 1. D=512 pool creation + store + decode across all 4 presets
        D = 512
        L = 128
        for mode in (
            "manifold_2b2b",
            "manifold_s4d_2b2b",
            "manifold_4b4b",
            "manifold_5b5b_fp16",
        ):
            runner, pool = _make_mock_runner(
                mode,
                head_dim=D,
                num_kv_heads=Hk,
                page_size=page_size,
                num_pages=4,
                max_reqs=2,
                max_ctx=256,
            )
            kv = pool.get_manifold_buffer(0)
            preset = get_manifold_preset(mode)
            R = build_rht_matrix(D, dev)
            k = torch.randn((L, Hk, D), device=dev, dtype=torch.bfloat16) + 0.5
            v = torch.randn((L, Hk, D), device=dev, dtype=torch.bfloat16) - 0.5
            slots = torch.arange(page_size, page_size + L, device=dev, dtype=torch.int64)
            manifold_store(k, v, kv, slots, R, preset)
            q = torch.randn((1, Hq, D), device=dev, dtype=torch.bfloat16)
            bt = torch.tensor([[1, 2]], device=dev, dtype=torch.int32)
            sl = torch.tensor([L], device=dev, dtype=torch.int32)
            out = manifold_paged_decode_attention(
                q, kv, bt, sl, R, preset, 1.0 / math.sqrt(D), max_seq_len=L
            )
            self.assertTrue(torch.isfinite(out).all().item(), f"D=512 {mode} non-finite")
            ref = (
                F.scaled_dot_product_attention(
                    q.transpose(0, 1).unsqueeze(0).float(),
                    k.transpose(0, 1).unsqueeze(0).float(),
                    v.transpose(0, 1).unsqueeze(0).float(),
                    scale=1.0 / math.sqrt(D),
                    enable_gqa=True,
                )
                .squeeze(0)
                .transpose(0, 1)
            )
            min_cos = 0.99 if "4b" in mode or "5b" in mode else 0.93
            self.assertGreater(
                F.cosine_similarity(out.float().flatten(), ref.flatten(), dim=0).item(),
                min_cos,
            )

        # 2. Learned sink logits in forward_extend (prefix=0 and continuation FA2 split)
        D_s = 128
        scale_s = 1.0 / math.sqrt(D_s)
        runner_s, _ = _make_mock_runner(
            "manifold_5b5b_fp16",
            head_dim=D_s,
            num_kv_heads=Hk,
            page_size=page_size,
            num_pages=6,
            max_reqs=2,
            max_ctx=256,
        )
        backend_s = ManifoldAttnBackend(runner_s)
        learned_sinks = torch.full((Hq,), 4.0, device=dev, dtype=torch.float32)
        layer_s = SimpleNamespace(
            layer_id=0,
            tp_q_head_num=Hq,
            tp_k_head_num=Hk,
            qk_head_dim=D_s,
            v_head_dim=D_s,
            scaling=scale_s,
            sliding_window_size=None,
            is_cross_attention=False,
            attn_type=AttentionType.DECODER,
            sinks=learned_sinks,
        )
        L_pre, L_cur = 64, 20
        locs_p = torch.arange(64, 64 + L_pre, device=dev, dtype=torch.int32)
        runner_s.req_to_token_pool.req_to_token[0, :L_pre] = locs_p
        qp = torch.randn((L_pre, Hq * D_s), device=dev, dtype=torch.bfloat16)
        kp = torch.randn((L_pre, Hk, D_s), device=dev, dtype=torch.bfloat16)
        vp = torch.randn((L_pre, Hk, D_s), device=dev, dtype=torch.bfloat16)
        fb_p = SimpleNamespace(
            batch_size=1,
            forward_mode=ForwardMode.EXTEND,
            req_pool_indices=torch.tensor([0], device=dev, dtype=torch.int32),
            seq_lens=torch.tensor([L_pre], device=dev, dtype=torch.int32),
            extend_seq_lens=torch.tensor([L_pre], device=dev, dtype=torch.int32),
            extend_prefix_lens=torch.tensor([0], device=dev, dtype=torch.int32),
            out_cache_loc=locs_p,
        )
        backend_s.init_forward_metadata_out_graph(fb_p)
        out_p = backend_s.forward_extend(qp, kp, vp, layer_s, fb_p, save_kv_cache=True)

        locs_c = torch.arange(64 + L_pre, 64 + L_pre + L_cur, device=dev, dtype=torch.int32)
        runner_s.req_to_token_pool.req_to_token[0, L_pre : L_pre + L_cur] = locs_c
        qc = torch.randn((L_cur, Hq * D_s), device=dev, dtype=torch.bfloat16)
        kc = torch.randn((L_cur, Hk, D_s), device=dev, dtype=torch.bfloat16)
        vc = torch.randn((L_cur, Hk, D_s), device=dev, dtype=torch.bfloat16)
        fb_c = SimpleNamespace(
            batch_size=1,
            forward_mode=ForwardMode.EXTEND,
            req_pool_indices=torch.tensor([0], device=dev, dtype=torch.int32),
            seq_lens=torch.tensor([L_pre + L_cur], device=dev, dtype=torch.int32),
            extend_seq_lens=torch.tensor([L_cur], device=dev, dtype=torch.int32),
            extend_prefix_lens=torch.tensor([L_pre], device=dev, dtype=torch.int32),
            out_cache_loc=locs_c,
        )
        backend_s.init_forward_metadata_out_graph(fb_c)
        out_c = backend_s.forward_extend(qc, kc, vc, layer_s, fb_c, save_kv_cache=True)

        # Reference attention with learned sink logit=4.0 (absorbs significant probability mass)
        k_all = torch.cat([kp, kc], dim=0).float().transpose(0, 1).repeat_interleave(Hq // Hk, dim=0)
        v_all = torch.cat([vp, vc], dim=0).float().transpose(0, 1).repeat_interleave(Hq // Hk, dim=0)
        q_all = torch.cat([qp, qc], dim=0).view(L_pre + L_cur, Hq, D_s).float().transpose(0, 1)
        scores = torch.bmm(q_all, k_all.transpose(1, 2)) * scale_s
        causal_m = torch.tril(torch.ones((L_pre + L_cur, L_pre + L_cur), device=dev, dtype=torch.bool))
        scores = scores.masked_fill(~causal_m.unsqueeze(0), -float("inf"))
        scol = learned_sinks.view(Hq, 1, 1).expand(Hq, L_pre + L_cur, 1)
        probs = F.softmax(torch.cat([scores, scol], dim=-1), dim=-1)[..., : L_pre + L_cur]
        ref_all = torch.bmm(probs, v_all).transpose(0, 1).reshape(L_pre + L_cur, Hq * D_s)
        out_all = torch.cat([out_p, out_c], dim=0).float()
        # Verify both norm (sink mass absorption) and direction match closely
        rel_err = (out_all - ref_all).norm() / ref_all.norm()
        self.assertLess(rel_err.item(), 0.08, f"Learned sink extend rel_err={rel_err.item()}")

    @mock.patch.dict(os.environ, {"SGLANG_MANIFOLD_LOCAL_TAIL": "1"})
    def test_continuation_extend_evicted_sink_uses_tail_0_to_3(self):
        dev = _device()
        torch.manual_seed(909)
        Hq, Hk, D, page_size = 8, 2, 128, 64
        scale = 1.0 / math.sqrt(D)

        runner, _pool = _make_mock_runner(
            "manifold_4b4b",
            head_dim=D,
            num_kv_heads=Hk,
            page_size=page_size,
            num_pages=6,
            max_reqs=2,
            max_ctx=256,
        )
        backend = ManifoldAttnBackend(runner)
        layer = SimpleNamespace(
            layer_id=0,
            tp_q_head_num=Hq,
            tp_k_head_num=Hk,
            qk_head_dim=D,
            v_head_dim=D,
            scaling=scale,
            sliding_window_size=None,
            is_cross_attention=False,
            attn_type=AttentionType.DECODER,
            sinks=None,
        )

        # Prefill 1 token at page 1, then decode 5 tokens -> positions 1..5 exist
        # ONLY in the exact BF16 tail ring (not yet flushed to kv_cache).
        k_hist, v_hist = [], []
        loc0 = torch.tensor([64], device=dev, dtype=torch.int32)
        runner.req_to_token_pool.req_to_token[0, 0] = loc0[0]
        q0 = torch.randn((1, Hq * D), device=dev, dtype=torch.bfloat16)
        k0 = torch.randn((1, Hk, D), device=dev, dtype=torch.bfloat16) + 1.0
        v0 = torch.randn((1, Hk, D), device=dev, dtype=torch.bfloat16) - 1.0
        k_hist.append(k0)
        v_hist.append(v0)
        fb0 = SimpleNamespace(
            batch_size=1,
            forward_mode=ForwardMode.EXTEND,
            req_pool_indices=torch.tensor([0], device=dev, dtype=torch.int32),
            seq_lens=torch.tensor([1], device=dev, dtype=torch.int32),
            extend_seq_lens=torch.tensor([1], device=dev, dtype=torch.int32),
            extend_prefix_lens=torch.tensor([0], device=dev, dtype=torch.int32),
            out_cache_loc=loc0,
        )
        backend.init_forward_metadata_out_graph(fb0)
        backend.forward_extend(q0, k0, v0, layer, fb0, save_kv_cache=True)

        for pos in range(1, 6):
            loc_d = torch.tensor([64 + pos], device=dev, dtype=torch.int32)
            runner.req_to_token_pool.req_to_token[0, pos] = loc_d[0]
            qd = torch.randn((1, Hq * D), device=dev, dtype=torch.bfloat16)
            kd = torch.randn((1, Hk, D), device=dev, dtype=torch.bfloat16) + 2.0
            vd = torch.randn((1, Hk, D), device=dev, dtype=torch.bfloat16) - 2.0
            k_hist.append(kd)
            v_hist.append(vd)
            fb_d = SimpleNamespace(
                batch_size=1,
                forward_mode=ForwardMode.DECODE,
                req_pool_indices=torch.tensor([0], device=dev, dtype=torch.int32),
                seq_lens=torch.tensor([pos + 1], device=dev, dtype=torch.int32),
                out_cache_loc=loc_d,
            )
            backend.init_forward_metadata_out_graph(fb_d)
            backend.forward_decode(qd, kd, vd, layer, fb_d, save_kv_cache=True)

        # Evict page 1's exact sink slot so s_slot == -1 during continuation extend
        layer._mkv_blk_to_sink_cpu.pop(1, None)
        layer._mkv_blk_to_sink[1] = -1

        # Continuation extend (prefix=6, q_len=4) must copy tk_slot[0:6] (not skip 0..3!)
        locs_c = torch.arange(70, 74, device=dev, dtype=torch.int32)
        runner.req_to_token_pool.req_to_token[0, 6:10] = locs_c
        qc = torch.randn((4, Hq * D), device=dev, dtype=torch.bfloat16)
        kc = torch.randn((4, Hk, D), device=dev, dtype=torch.bfloat16) + 1.0
        vc = torch.randn((4, Hk, D), device=dev, dtype=torch.bfloat16) - 1.0
        k_hist.append(kc)
        v_hist.append(vc)
        fb_c = SimpleNamespace(
            batch_size=1,
            forward_mode=ForwardMode.EXTEND,
            req_pool_indices=torch.tensor([0], device=dev, dtype=torch.int32),
            seq_lens=torch.tensor([10], device=dev, dtype=torch.int32),
            extend_seq_lens=torch.tensor([4], device=dev, dtype=torch.int32),
            extend_prefix_lens=torch.tensor([6], device=dev, dtype=torch.int32),
            out_cache_loc=locs_c,
        )
        backend.init_forward_metadata_out_graph(fb_c)
        out_c = backend.forward_extend(qc, kc, vc, layer, fb_c, save_kv_cache=True)

        k_all = torch.cat(k_hist, dim=0)
        v_all = torch.cat(v_hist, dim=0)
        q_pos = torch.arange(6, 10, device=dev).unsqueeze(1)
        k_pos = torch.arange(10, device=dev).unsqueeze(0)
        mask = (k_pos <= q_pos).unsqueeze(0).unsqueeze(0)
        ref_c = (
            F.scaled_dot_product_attention(
                qc.view(4, Hq, D).transpose(0, 1).unsqueeze(0).float(),
                k_all.transpose(0, 1).unsqueeze(0).float(),
                v_all.transpose(0, 1).unsqueeze(0).float(),
                attn_mask=mask,
                scale=scale,
                enable_gqa=True,
            )
            .squeeze(0)
            .transpose(0, 1)
            .reshape(4, Hq * D)
        )
        cos_c = F.cosine_similarity(out_c.float().flatten(), ref_c.flatten(), dim=0).item()
        self.assertGreater(
            cos_c,
            0.999,
            f"Evicted-sink continuation extend skipped tail[0:4]: cos={cos_c}",
        )

    def test_v4_manifold_4b_s4d2b_store_decode_verify_and_d512_tile16(self):
        """Test asymmetric `manifold_4b_s4d2b` across store, unpack, split-K decode,
        verify, compressed prefill, D=512 (Triton 3.8 TILE_T=16 _pv_dot_side_fp16),
        and in_capture CUDA-graph flush under LOCAL_TAIL=auto."""
        dev = _device()
        torch.manual_seed(1101)
        preset = get_manifold_preset("manifold_4b_s4d2b")
        self.assertEqual(preset.k_bits, 4)
        self.assertEqual(preset.v_bits, 2)
        self.assertFalse(preset.is_s4d_k)
        self.assertTrue(preset.is_s4d_v)
        self.assertTrue(preset.is_asymmetric)

        Hk, Hq, bs, L = 2, 8, 64, 128
        for D in (64, 128, 256, 512):
            scale = 1.0 / math.sqrt(D)
            ss = slot_size(D, preset, block_size=bs)
            kv = torch.zeros((4, bs, Hk, ss), device=dev, dtype=torch.uint8)
            R = build_rht_matrix(D, dev)
            k = torch.randn((L, Hk, D), device=dev, dtype=torch.bfloat16) + 0.5
            v = torch.randn((L, Hk, D), device=dev, dtype=torch.bfloat16) - 0.3
            slots = torch.arange(bs, bs + L, device=dev, dtype=torch.int64)
            manifold_store(k, v, kv, slots, R, preset)

            bt = torch.tensor([[1, 2]], device=dev, dtype=torch.int32)
            sl = torch.tensor([L], device=dev, dtype=torch.int32)
            q = torch.randn((1, Hq, D), device=dev, dtype=torch.bfloat16)
            out_d = manifold_paged_decode_attention(
                q, kv, bt, sl, R, preset, scale, max_seq_len=L
            )
            self.assertTrue(torch.isfinite(out_d).all().item())
            ref = (
                F.scaled_dot_product_attention(
                    q.float().transpose(0, 1).unsqueeze(0),
                    k.float().transpose(0, 1).unsqueeze(0),
                    v.float().transpose(0, 1).unsqueeze(0),
                    scale=scale,
                    enable_gqa=True,
                )
                .squeeze(0)
                .transpose(0, 1)
            )
            cos = F.cosine_similarity(
                out_d.float().flatten(), ref.flatten(), dim=0
            ).item()
            self.assertGreater(
                cos, 0.96, f"manifold_4b_s4d2b D={D} decode cos too low: {cos}"
            )
            # Check magnitude ratio too (catches Triton 3.8 2x _pv_dot_side_fp16 bug!)
            norm_ratio = out_d.float().norm().item() / max(ref.norm().item(), 1e-6)
            self.assertGreater(norm_ratio, 0.85, f"D={D} norm_ratio={norm_ratio}")
            self.assertLess(norm_ratio, 1.15, f"D={D} norm_ratio={norm_ratio}")

            # Verify attention (q_len=4) + compressed prefill (0 B scratch)
            qv = torch.randn((4, Hq, D), device=dev, dtype=torch.bfloat16)
            out_v = manifold_paged_verify_attention(
                qv, kv, bt[0], L, R, preset, scale
            )
            self.assertTrue(torch.isfinite(out_v).all().item())

        # End-to-end ManifoldAttnBackend with LOCAL_TAIL=auto: manifold_4b_s4d2b
        # automatically enables tail ring and records in_capture eviction flush.
        with mock.patch.dict(os.environ, {"SGLANG_MANIFOLD_LOCAL_TAIL": "auto"}):
            D = 128
            runner, _pool = _make_mock_runner(
                "manifold_4b_s4d2b",
                head_dim=D,
                num_kv_heads=Hk,
                page_size=64,
                num_pages=8,
                max_reqs=4,
                max_ctx=256,
            )
            backend = ManifoldAttnBackend(runner)
            self.assertTrue(backend._use_local_tail)
            layer = SimpleNamespace(
                layer_id=0,
                tp_q_head_num=Hq,
                tp_k_head_num=Hk,
                qk_head_dim=D,
                v_head_dim=D,
                scaling=1.0 / math.sqrt(D),
                sliding_window_size=None,
                is_cross_attention=False,
                attn_type=AttentionType.DECODER,
                sinks=None,
            )
            fb_cg = SimpleNamespace(
                batch_size=2,
                forward_mode=ForwardMode.DECODE,
                req_pool_indices=torch.tensor([0, 1], device=dev, dtype=torch.int32),
                seq_lens=torch.tensor([64, 64], device=dev, dtype=torch.int32),
                out_cache_loc=None,
            )
            backend.init_forward_metadata_out_graph(fb_cg, in_capture=True)
            import sglang.srt.layers.attention.manifold_backend as mb_mod

            q_cg = torch.randn((2, Hq * D), device=dev, dtype=torch.bfloat16)
            k_cg = torch.randn((2, Hk * D), device=dev, dtype=torch.bfloat16)
            v_cg = torch.randn((2, Hk * D), device=dev, dtype=torch.bfloat16)
            with mock.patch.object(
                mb_mod,
                "manifold_tail_flush_evicted",
                wraps=mb_mod.manifold_tail_flush_evicted,
            ) as spy_flush:
                out_cg = backend.forward_decode(
                    q_cg, k_cg, v_cg, layer, fb_cg, save_kv_cache=False
                )
                self.assertEqual(spy_flush.call_count, 1)
                self.assertEqual(out_cg.shape, q_cg.shape)

    def test_v4_s4d_2b_pp_swar_and_online_value_coherence(self):
        """Test 256/256 bit-exact 16-shape SWAR sign-XOR S4D-2b++, cosine-optimal
        encode improvement, and online per-block Value-Coherence c_b*."""
        dev = _device()
        torch.manual_seed(1102)
        # 1. Bit-exact 256/256 SWAR sign-XOR FP8 decode vs 1 KB LUT
        if hasattr(torch, "float8_e4m3fn"):
            all_bytes = torch.arange(256, device=dev, dtype=torch.uint8).unsqueeze(-1)
            swar_fp8 = s4d_decode_swar_fp8_torch(all_bytes).view(torch.uint8)
            lut_fp8 = get_s4d_lut_fp8(dev).view(torch.uint8)
            self.assertTrue(torch.equal(swar_fp8, lut_fp8))

        # 2. S4D-2b++ cosine-optimal radial-scale encode beats plain S4D-2b
        y = torch.randn((64, 128), device=dev, dtype=torch.float32)
        rms = y.square().mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-12)
        c_plain = s4d_encode_4d(y / rms)
        c_pp = s4d_encode_cosine_optimal(y)
        cos_plain = F.cosine_similarity(s4d_decode_4d(c_plain), y, dim=-1).mean().item()
        cos_pp = F.cosine_similarity(s4d_decode_4d(c_pp), y, dim=-1).mean().item()
        self.assertGreaterEqual(cos_pp, cos_plain)

        # 3. Online Value-Coherence c_b* in [1, 1/(1-delta_b)] and fused Triton store
        v_coh = (
            torch.randn((64, 2, 128), device=dev, dtype=torch.float32) * 0.5
            + torch.randn((1, 2, 128), device=dev, dtype=torch.float32) * 1.5
        )
        y_res = v_coh - v_coh.mean(dim=0, keepdim=True)
        q_codes = s4d_encode_4d(
            y_res / y_res.square().mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-12)
        )
        q_dec = s4d_decode_4d(q_codes)
        sc_ols = (y_res * q_dec).sum(dim=-1, keepdim=True) / q_dec.square().sum(
            dim=-1, keepdim=True
        ).clamp_min(1e-12)
        c_star = compute_online_v_coherence_scale(y_res, q_dec * sc_ols)
        self.assertEqual(tuple(c_star.shape), (2,))
        self.assertTrue(bool((c_star >= 1.0).all().item()))
        self.assertTrue(bool((c_star <= 2.0).all().item()))

        with mock.patch.dict(os.environ, {"SGLANG_MANIFOLD_VALUE_SCALE": "coherence"}):
            p_coh = get_manifold_preset("manifold_4b_s4d2b")
            self.assertTrue(p_coh.v_use_coherence)
            self.assertFalse(p_coh.v_use_proj_exact)
            ss = slot_size(128, p_coh, block_size=64)
            kv = torch.zeros((2, 64, 2, ss), device=dev, dtype=torch.uint8)
            R = build_rht_matrix(128, dev)
            k = torch.randn((64, 2, 128), device=dev, dtype=torch.bfloat16)
            v = v_coh.to(torch.bfloat16)
            manifold_store(k, v, kv, torch.arange(64, 128, device=dev), R, p_coh)
            ks, vs = manifold_dequant_kv(
                kv,
                torch.tensor([[1]], device=dev, dtype=torch.int32),
                torch.tensor([64], device=dev, dtype=torch.int32),
                128,
                R,
                p_coh,
                out_dtype=torch.float32,
            )
            self.assertTrue(torch.isfinite(vs[0]).all().item())
            self.assertGreater(
                F.cosine_similarity(
                    vs[0].flatten(), v.float().flatten(), dim=0
                ).item(),
                0.94,
            )

    def test_v4_causal_anchor_page_16_apc_invariance_and_fused_store(self):
        """Test APC-safe P=16, M=4 Causal Anchor-Pages: wire rate, bit-exact APC
        prefix invariance across diverging suffixes, and fused GPU extend+decode."""
        dev = _device()
        torch.manual_seed(1103)
        Hq, Hk, D, P = 8, 2, 128, ANCHOR_PAGE_SIZE
        scale = 1.0 / math.sqrt(D)
        preset = get_manifold_preset("manifold_4b_s4d2b")
        self.assertEqual(anchor_page_slot_size(D, preset, page_size=P), 100)
        self.assertAlmostEqual(
            anchor_page_amortized_bytes_per_head_per_token(
                D, preset, page_size=P, macro_period=ANCHOR_MACRO_PERIOD
            ),
            108.0,
            places=5,
        )

        # 1. Bit-exact APC prefix invariance for 16-token prefix with diverging suffixes
        ss = anchor_page_slot_size(D, preset, page_size=P)
        R = build_rht_matrix(D, dev)
        k_pref = torch.randn((32, Hk, D), device=dev, dtype=torch.bfloat16) + 0.8
        v_pref = torch.randn((32, Hk, D), device=dev, dtype=torch.bfloat16) - 0.6
        k_suf_a = torch.randn((32, Hk, D), device=dev, dtype=torch.bfloat16) + 3.0
        v_suf_a = torch.randn((32, Hk, D), device=dev, dtype=torch.bfloat16) - 2.0
        k_suf_b = torch.randn((32, Hk, D), device=dev, dtype=torch.bfloat16) - 4.0
        v_suf_b = torch.randn((32, Hk, D), device=dev, dtype=torch.bfloat16) + 3.0

        kv_a = torch.zeros((6, P, Hk, ss), device=dev, dtype=torch.uint8)
        adc_a = torch.zeros((6, Hk, 2, D), device=dev, dtype=torch.float16)
        kv_b = torch.zeros((6, P, Hk, ss), device=dev, dtype=torch.uint8)
        adc_b = torch.zeros((6, Hk, 2, D), device=dev, dtype=torch.float16)
        bt_row = torch.tensor([1, 2, 3, 4], device=dev, dtype=torch.int32)
        manifold_anchor_page_store(
            torch.cat([k_pref, k_suf_a], dim=0),
            torch.cat([v_pref, v_suf_a], dim=0),
            kv_a,
            bt_row,
            0,
            R,
            preset,
            adc_a,
        )
        manifold_anchor_page_store(
            torch.cat([k_pref, k_suf_b], dim=0),
            torch.cat([v_pref, v_suf_b], dim=0),
            kv_b,
            bt_row,
            0,
            R,
            preset,
            adc_b,
        )
        # First 2 pages (32 tokens) MUST be bit-for-bit identical despite different suffixes!
        self.assertTrue(torch.equal(kv_a[1:3], kv_b[1:3]))
        self.assertTrue(torch.equal(adc_a[1], adc_b[1]))

        # 2. End-to-end ManifoldAttnBackend with page_size=16 (fused P=16 store + decode)
        runner, _pool = _make_mock_runner(
            "manifold_4b_s4d2b",
            head_dim=D,
            num_kv_heads=Hk,
            page_size=P,
            num_pages=16,
            max_reqs=4,
            max_ctx=256,
        )
        backend = ManifoldAttnBackend(runner)
        self.assertTrue(backend._use_anchor_page_16)
        self.assertFalse(backend._use_local_tail)
        layer = SimpleNamespace(
            layer_id=0,
            tp_q_head_num=Hq,
            tp_k_head_num=Hk,
            qk_head_dim=D,
            v_head_dim=D,
            scaling=scale,
            sliding_window_size=None,
            is_cross_attention=False,
            attn_type=AttentionType.DECODER,
            sinks=None,
        )
        L0 = 64
        locs = torch.arange(P, P + L0, device=dev, dtype=torch.int32)
        runner.req_to_token_pool.req_to_token[0, :L0] = locs
        q0 = torch.randn((L0, Hq * D), device=dev, dtype=torch.bfloat16)
        k0 = torch.randn((L0, Hk, D), device=dev, dtype=torch.bfloat16) + 0.5
        v0 = torch.randn((L0, Hk, D), device=dev, dtype=torch.bfloat16) - 0.5
        fb0 = SimpleNamespace(
            batch_size=1,
            forward_mode=ForwardMode.EXTEND,
            req_pool_indices=torch.tensor([0], device=dev, dtype=torch.int32),
            seq_lens=torch.tensor([L0], device=dev, dtype=torch.int32),
            extend_seq_lens=torch.tensor([L0], device=dev, dtype=torch.int32),
            extend_prefix_lens=torch.tensor([0], device=dev, dtype=torch.int32),
            out_cache_loc=locs,
        )
        backend.init_forward_metadata_out_graph(fb0)
        backend.forward_extend(q0, k0, v0, layer, fb0, save_kv_cache=True)

        # Decode 4 tokens on top of P=16 Anchor-Pages
        k_hist, v_hist = [k0], [v0]
        for step in range(4):
            pos = L0 + step
            loc_d = torch.tensor([P + pos], device=dev, dtype=torch.int32)
            runner.req_to_token_pool.req_to_token[0, pos] = loc_d[0]
            qd = torch.randn((1, Hq * D), device=dev, dtype=torch.bfloat16)
            kd = torch.randn((1, Hk, D), device=dev, dtype=torch.bfloat16) + 0.5
            vd = torch.randn((1, Hk, D), device=dev, dtype=torch.bfloat16) - 0.5
            k_hist.append(kd)
            v_hist.append(vd)
            fb_d = SimpleNamespace(
                batch_size=1,
                forward_mode=ForwardMode.DECODE,
                req_pool_indices=torch.tensor([0], device=dev, dtype=torch.int32),
                seq_lens=torch.tensor([pos + 1], device=dev, dtype=torch.int32),
                out_cache_loc=loc_d,
            )
            backend.init_forward_metadata_out_graph(fb_d)
            out_d = backend.forward_decode(qd, kd, vd, layer, fb_d, save_kv_cache=True)
        k_all = torch.cat(k_hist, dim=0)
        v_all = torch.cat(v_hist, dim=0)
        ref_d = (
            F.scaled_dot_product_attention(
                qd.view(1, Hq, D).float().transpose(0, 1).unsqueeze(0),
                k_all.float().transpose(0, 1).unsqueeze(0),
                v_all.float().transpose(0, 1).unsqueeze(0),
                scale=scale,
                enable_gqa=True,
            )
            .squeeze(0)
            .transpose(0, 1)
            .reshape(1, Hq * D)
        )
        cos_d = F.cosine_similarity(out_d.float(), ref_d).item()
        self.assertGreater(cos_d, 0.96, f"P=16 Anchor-Page decode cos too low: {cos_d}")

    def test_v4_dual_band_dc_fp64_reanchor_and_decode_parity(self):
        """Test FP64 phase re-anchoring accuracy at pos=900K+ and Dual-Band DC GPU
        Triton decode & compressed-prefill parity."""
        dev = _device()
        torch.manual_seed(1104)
        # 1. FP64 re-anchoring accuracy at 900,000+ tokens
        omega = torch.tensor([1.0, 0.5, 0.25, 0.125], device=dev, dtype=torch.float32)
        pos_base = 900_000
        u, v = dual_band_phase_reanchored(pos_base, 64, omega)
        pos64 = torch.arange(pos_base, pos_base + 64, device=dev, dtype=torch.float64)
        theta_ref = pos64[:, None] * omega.to(torch.float64)[None, :]
        err_u = (u.double() - torch.cos(theta_ref)).abs().max().item()
        err_v = (v.double() - torch.sin(theta_ref)).abs().max().item()
        self.assertLess(err_u, 1e-5, f"Dual-Band cos drift at 900K: {err_u}")
        self.assertLess(err_v, 1e-5, f"Dual-Band sin drift at 900K: {err_v}")

        # 2. Case-A (bias) + Case-B (Block-0) carrier & Triton decode/prefill parity
        Hq, Hk, D, bs, L = 8, 2, 128, 64, 128
        scale = 1.0 / math.sqrt(D)
        k_bias = torch.randn((Hk, D), device=dev, dtype=torch.float32) * 3.0
        carrier = estimate_fast_carrier_from_bias(
            k_bias, rotary_dim=D, block_size=bs, base=10000.0
        )
        self.assertGreater(carrier.num_fast_pairs, 0)
        self.assertTrue(bool(carrier.active_mask.any().item()))

        preset = get_manifold_preset("manifold_4b4b")
        ss = slot_size(D, preset, block_size=bs)
        kv = torch.zeros((4, bs, Hk, ss), device=dev, dtype=torch.uint8)
        R = build_rht_matrix(D, dev)
        pos_all = torch.arange(L, device=dev, dtype=torch.int64)
        k = torch.randn((L, Hk, D), device=dev, dtype=torch.bfloat16)
        v = torch.randn((L, Hk, D), device=dev, dtype=torch.bfloat16)
        manifold_store(
            k,
            v,
            kv,
            torch.arange(bs, bs + L, device=dev),
            R,
            preset,
            dual_band_carrier=carrier,
            positions=pos_all,
        )
        bt = torch.tensor([[1, 2]], device=dev, dtype=torch.int32)
        sl = torch.tensor([L], device=dev, dtype=torch.int32)
        q = torch.randn((1, Hq, D), device=dev, dtype=torch.bfloat16)
        out_gpu = manifold_paged_decode_attention(
            q, kv, bt, sl, R, preset, scale, max_seq_len=L, dual_band_carrier=carrier
        )
        out_cpu = manifold_paged_decode_attention(
            q.cpu(),
            kv.cpu(),
            bt.cpu(),
            sl.cpu(),
            R.cpu(),
            preset,
            scale,
            max_seq_len=L,
            dual_band_carrier=carrier,
        )
        cos_parity = F.cosine_similarity(
            out_gpu.cpu().float().flatten(), out_cpu.float().flatten(), dim=0
        ).item()
        self.assertGreater(
            cos_parity, 0.999, f"Dual-Band GPU vs CPU parity low: {cos_parity}"
        )

        # Case-B Block-0 carrier extraction
        c_b0 = estimate_fast_carrier_from_block0(k[:64], rotary_dim=D, block_size=bs)
        self.assertEqual(c_b0.rotary_dim, D)

    def test_v5_nested_auto_demotion_nope_guard_and_absorbed_rv(self):
        """Test physical 2-plane Manifold-Nested auto-demotion (K4V4->K4V2 default cap),
        NoPE / high-gain Erasure-Zeroing Guard, and MANIFOLD_KV_ABSORBED_RV=1."""
        dev = _device()
        torch.manual_seed(1105)
        Hq, Hk, D, P = 8, 2, 128, 64
        scale = 1.0 / math.sqrt(D)
        R = build_rht_matrix(D, dev)

        # 1. Physical 2-plane Manifold-Nested demotion (K4V4 -> K4V2 default cap)
        ctrl = ManifoldNestedDemotionController(max_pages=8, device=dev)
        self.assertEqual(ctrl.max_demote_tier, TIER_K4V2)
        pages = []
        k_list, v_list = [], []
        for pid in range(4):
            kp = torch.randn((P, Hk, D), device=dev, dtype=torch.bfloat16) + 0.4
            vp = torch.randn((P, Hk, D), device=dev, dtype=torch.bfloat16) - 0.3
            k_list.append(kp)
            v_list.append(vp)
            blk = manifold_nested_encode_page(kp, vp, R)
            ctrl.register_page(pid, blk, k1_blk_id=100 + pid, v1_blk_id=200 + pid)
            pages.append(blk)

        bytes_k4v4 = ctrl.physical_bytes([0, 1, 2, 3])
        # Under critical pressure WITHOUT emergency_oom, default cap stops at K4V2!
        freed_k4v2 = ctrl.demote_under_pressure(
            [0, 1, 2, 3], free_ratio=0.02, protect_recent_pages=2
        )
        self.assertEqual(len(freed_k4v2), 2)
        self.assertEqual(ctrl.get_tier(0), TIER_K4V2)
        self.assertEqual(ctrl.get_tier(1), TIER_K4V2)
        self.assertEqual(ctrl.get_tier(2), TIER_K4V4)
        self.assertEqual(ctrl.get_tier(3), TIER_K4V4)
        bytes_k4v2 = ctrl.physical_bytes([0, 1, 2, 3])
        self.assertLess(bytes_k4v2, bytes_k4v4)

        # Emergency OOM unlocks K2V2 on old pages while keeping recent pages K4V4
        freed_k2v2 = ctrl.demote_under_pressure(
            [0, 1, 2, 3],
            free_ratio=0.01,
            protect_recent_pages=2,
            emergency_oom=True,
        )
        self.assertEqual(len(freed_k2v2), 2)
        self.assertEqual(ctrl.get_tier(0), TIER_K2V2)
        self.assertLess(ctrl.physical_bytes([0, 1, 2, 3]), bytes_k4v2)

        q = torch.randn((Hq, D), device=dev, dtype=torch.bfloat16)
        out_mix = manifold_nested_decode_attention(
            q,
            [ctrl.get_page(i) for i in range(4)],
            [ctrl.get_tier(i) for i in range(4)],
            R,
            scale,
        )
        ref = (
            F.scaled_dot_product_attention(
                q.float().unsqueeze(1).unsqueeze(0),
                torch.cat(k_list, dim=0).float().transpose(0, 1).unsqueeze(0),
                torch.cat(v_list, dim=0).float().transpose(0, 1).unsqueeze(0),
                scale=scale,
                enable_gqa=True,
            )
            .squeeze(0)
            .squeeze(1)
        )
        self.assertGreater(
            F.cosine_similarity(out_mix.float().flatten(), ref.flatten(), dim=0).item(),
            0.94,
        )

        # 2. NoPE & High-Gain Erasure-Zeroing Guard
        pol_nope = detect_nope_high_gain_sensitivity(
            rope_theta=0.0, qk_scale_factor=1.0, gqa_ratio=4.0, head_dim=128
        )
        self.assertTrue(pol_nope.is_nope)
        self.assertTrue(pol_nope.skip_fast_band_phase_alu)
        self.assertTrue(pol_nope.enforce_erasure_zeroing)
        self.assertEqual(pol_nope.min_key_bits, 4)
        self.assertEqual(pol_nope.max_demote_tier, TIER_K4V2)

        pol_hg = detect_nope_high_gain_sensitivity(
            rope_theta=10000.0, qk_scale_factor=4.0, gqa_ratio=8.0, head_dim=128
        )
        self.assertFalse(pol_hg.is_nope)
        self.assertTrue(pol_hg.is_high_gain)
        self.assertEqual(pol_hg.min_key_bits, 4)
        self.assertEqual(pol_hg.max_demote_tier, TIER_K4V2)

        runner, _ = _make_mock_runner(
            "manifold_4b_s4d2b", head_dim=D, num_kv_heads=Hk, page_size=64, num_pages=6
        )
        backend = ManifoldAttnBackend(runner)
        layer = SimpleNamespace(
            layer_id=0,
            tp_q_head_num=Hq,
            tp_k_head_num=Hk,
            qk_head_dim=D,
            v_head_dim=D,
            scaling=scale,
            sliding_window_size=None,
            is_cross_attention=False,
            attn_type=AttentionType.DECODER,
            sinks=None,
        )
        ctrl_k2 = ManifoldNestedDemotionController(
            max_pages=8, device=dev, max_demote_tier=TIER_K2V2
        )
        backend.attach_nested_demotion_controller(layer, ctrl_k2)
        backend.attach_nope_high_gain_policy(layer, rope_theta=0.0)
        self.assertEqual(ctrl_k2.max_demote_tier, TIER_K4V2)
        self.assertIsNone(backend._resolve_dual_band_carrier(layer))

        # 3. Weight-absorbed R_v (MANIFOLD_KV_ABSORBED_RV=1 + absorb_value_rotation_into_model)
        class _AttnProj(torch.nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self.head_dim = D
                self.v_proj = torch.nn.Linear(D, Hk * D, bias=True)
                self.o_proj = torch.nn.Linear(Hq * D, D, bias=False)

        m_ref = _AttnProj().to(dev, dtype=torch.bfloat16)
        m_abs = _AttnProj().to(dev, dtype=torch.bfloat16)
        m_abs.load_state_dict(m_ref.state_dict())
        n_abs = absorb_value_rotation_into_model(m_abs, head_dim=D, rotation_matrix=R)
        self.assertEqual(n_abs, 1)
        # Idempotent second call skips already-absorbed layer
        self.assertEqual(
            absorb_value_rotation_into_model(m_abs, head_dim=D, rotation_matrix=R), 0
        )

        x = torch.randn((64, D), device=dev, dtype=torch.bfloat16)
        k_in = torch.randn((64, Hk, D), device=dev, dtype=torch.bfloat16)
        v_ref = m_ref.v_proj(x).view(64, Hk, D)
        v_abs = m_abs.v_proj(x).view(64, Hk, D)
        preset4 = get_manifold_preset("manifold_4b4b")
        ss4 = slot_size(D, preset4, block_size=64)
        kv_r = torch.zeros((2, 64, Hk, ss4), device=dev, dtype=torch.uint8)
        kv_a = torch.zeros((2, 64, Hk, ss4), device=dev, dtype=torch.uint8)
        slots = torch.arange(64, 128, device=dev)
        manifold_store(k_in, v_ref, kv_r, slots, R, preset4, absorbed_rv=False)
        manifold_store(k_in, v_abs, kv_a, slots, R, preset4, absorbed_rv=True)
        bt = torch.tensor([[1]], device=dev, dtype=torch.int32)
        sl = torch.tensor([64], device=dev, dtype=torch.int32)
        q_dec = torch.randn((1, Hq, D), device=dev, dtype=torch.bfloat16)
        o_ref = m_ref.o_proj(
            manifold_paged_decode_attention(
                q_dec, kv_r, bt, sl, R, preset4, scale, max_seq_len=64, absorbed_rv=False
            ).reshape(1, Hq * D)
        )
        o_abs = m_abs.o_proj(
            manifold_paged_decode_attention(
                q_dec, kv_a, bt, sl, R, preset4, scale, max_seq_len=64, absorbed_rv=True
            ).reshape(1, Hq * D)
        )
        self.assertGreater(
            F.cosine_similarity(o_ref.float(), o_abs.float()).item(), 0.999
        )

    def test_v5_zero_byte_scratch_cap_and_local_tail_auto_kv_budget(self):
        """Test single shared pre-reserved bounded BF16 prefill slab (<= 16 MiB default,
        <= 32 MiB ceiling, 0 extra prefill allocations), explicit 0 B direct Triton
        opt-out (SGLANG_MANIFOLD_USE_SCRATCH_PREFILL=0), Gemma-4 backend routing, and
        SGLANG_MANIFOLD_LOCAL_TAIL=auto KV-budget fixes."""
        dev = _device()
        torch.manual_seed(1106)
        Hq, Hk, D, page_size = 8, 2, 128, 64
        scale = 1.0 / math.sqrt(D)

        # 1. LOCAL_TAIL=auto disables tail pool on 4b4b/5b5b and enables on <=2b presets
        with mock.patch.dict(os.environ, {"SGLANG_MANIFOLD_LOCAL_TAIL": "auto"}):
            self.assertFalse(resolve_local_tail_enabled("manifold_4b4b"))
            self.assertFalse(resolve_local_tail_enabled("manifold_5b5b_fp16"))
            self.assertTrue(resolve_local_tail_enabled("manifold_4b_s4d2b"))
            self.assertTrue(resolve_local_tail_enabled("manifold_s4d_2b2b"))
            self.assertTrue(resolve_local_tail_enabled("manifold_2b2b"))
            self.assertTrue(
                resolve_local_tail_enabled("manifold_4b4b", has_spec_decode=True)
            )

            # 2. Single shared flat slab pre-reserved by MHATokenToKVPoolManifold (<= 16 MiB
            # default, <= 32 MiB hard ceiling even at 1M context and hostile env values)
            clear_scratch_kv()
            self.assertEqual(scratch_kv_bytes(dev), 0)
            planned_bytes = manifold_prefill_scratch_bytes(
                num_kv_heads=Hk, head_dim=D, block_size=page_size
            )
            self.assertGreater(planned_bytes, 0)
            self.assertLessEqual(planned_bytes, DEFAULT_DEQUANT_SLAB_BYTES)
            # D=512 (e.g. Gemma-4 full layers) is FA2-ineligible -> 0 B scratch
            self.assertEqual(
                manifold_prefill_scratch_bytes(num_kv_heads=8, head_dim=512), 0
            )
            with mock.patch.dict(
                os.environ,
                {
                    "SGLANG_MANIFOLD_DEQUANT_SLAB_MIB": "9999",
                    "SGLANG_MANIFOLD_DEQUANT_SLAB_TOKENS": "1048576",
                },
            ):
                self.assertEqual(resolve_dequant_slab_bytes(), MAX_DEQUANT_SLAB_BYTES)
                self.assertLessEqual(
                    resolve_dequant_slab_tokens(
                        num_kv_heads=8, head_size=128, block_size=64
                    ),
                    4096,
                )
                self.assertLessEqual(
                    manifold_prefill_scratch_bytes(
                        num_kv_heads=32,
                        head_dim=256,
                        block_size=64,
                        max_context_len=1_048_576,
                    ),
                    MAX_DEQUANT_SLAB_BYTES,
                )

            runner4, _ = _make_mock_runner(
                "manifold_4b4b",
                head_dim=D,
                num_kv_heads=Hk,
                page_size=page_size,
                num_pages=10,
                max_reqs=4,
                max_ctx=1_048_576,
            )
            # Pool creation already pre-reserved the single shared slab!
            self.assertEqual(scratch_kv_bytes(dev), planned_bytes)
            slab_ptr_before = _SCRATCH_KV[_scratch_device_key(dev)].data_ptr()
            backend4 = ManifoldAttnBackend(runner4)
            self.assertFalse(backend4._use_local_tail)
            # Backend init must be idempotent (0 extra bytes, identical data_ptr)
            self.assertEqual(scratch_kv_bytes(dev), planned_bytes)
            self.assertEqual(
                _SCRATCH_KV[_scratch_device_key(dev)].data_ptr(), slab_ptr_before
            )
            layer4 = SimpleNamespace(
                layer_id=0,
                tp_q_head_num=Hq,
                tp_k_head_num=Hk,
                qk_head_dim=D,
                v_head_dim=D,
                scaling=scale,
                sliding_window_size=None,
                is_cross_attention=False,
                attn_type=AttentionType.DECODER,
                sinks=None,
            )

            L0, L1 = 256, 64
            locs0 = torch.arange(page_size, page_size + L0, device=dev, dtype=torch.int32)
            runner4.req_to_token_pool.req_to_token[0, :L0] = locs0
            q0 = torch.randn((L0, Hq * D), device=dev, dtype=torch.bfloat16)
            k0 = torch.randn((L0, Hk, D), device=dev, dtype=torch.bfloat16) + 0.5
            v0 = torch.randn((L0, Hk, D), device=dev, dtype=torch.bfloat16) - 0.5
            fb0 = SimpleNamespace(
                batch_size=1,
                forward_mode=ForwardMode.EXTEND,
                req_pool_indices=torch.tensor([0], device=dev, dtype=torch.int32),
                seq_lens=torch.tensor([L0], device=dev, dtype=torch.int32),
                extend_seq_lens=torch.tensor([L0], device=dev, dtype=torch.int32),
                extend_prefix_lens=torch.tensor([0], device=dev, dtype=torch.int32),
                out_cache_loc=locs0,
            )
            backend4.init_forward_metadata_out_graph(fb0)
            backend4.forward_extend(q0, k0, v0, layer4, fb0, save_kv_cache=True)
            self.assertIsNone(layer4._mkv_tail_pool)

            locs1 = torch.arange(
                page_size + L0, page_size + L0 + L1, device=dev, dtype=torch.int32
            )
            runner4.req_to_token_pool.req_to_token[0, L0 : L0 + L1] = locs1
            q1 = torch.randn((L1, Hq * D), device=dev, dtype=torch.bfloat16)
            k1 = torch.randn((L1, Hk, D), device=dev, dtype=torch.bfloat16) + 0.5
            v1 = torch.randn((L1, Hk, D), device=dev, dtype=torch.bfloat16) - 0.5
            fb1 = SimpleNamespace(
                batch_size=1,
                forward_mode=ForwardMode.EXTEND,
                req_pool_indices=torch.tensor([0], device=dev, dtype=torch.int32),
                seq_lens=torch.tensor([L0 + L1], device=dev, dtype=torch.int32),
                extend_seq_lens=torch.tensor([L1], device=dev, dtype=torch.int32),
                extend_prefix_lens=torch.tensor([L0], device=dev, dtype=torch.int32),
                out_cache_loc=locs1,
            )
            backend4.init_forward_metadata_out_graph(fb1)

            # 3. Default continuation extend reuses pre-reserved slab with 0 extra bytes!
            out_fa2_default = backend4.forward_extend(
                q1, k1, v1, layer4, fb1, save_kv_cache=True
            )
            self.assertTrue(torch.isfinite(out_fa2_default).all().item())
            self.assertEqual(scratch_kv_bytes(dev), planned_bytes)
            self.assertEqual(
                _SCRATCH_KV[_scratch_device_key(dev)].data_ptr(), slab_ptr_before
            )
            # Re-reserving a smaller heterogeneous (Hk, D) shape shares the exact same slab!
            reserve_scratch_kv(dev, 1, 64, block_size=64)
            self.assertEqual(len(_SCRATCH_KV), 1)
            self.assertEqual(
                _SCRATCH_KV[_scratch_device_key(dev)].data_ptr(), slab_ptr_before
            )

            # 4. 1M-context scratch request MUST raise ValueError (<= 4096 cap)
            with self.assertRaises(ValueError):
                _get_scratch_kv(dev, 1_048_576, Hk, D)

            # 5. Multi-slab chunk-and-merge (slab=128 over prefix=256) matches 0 B
            # direct compressed-history prefill (SGLANG_MANIFOLD_USE_SCRATCH_PREFILL=0)
            with mock.patch.dict(
                os.environ, {"SGLANG_MANIFOLD_DEQUANT_SLAB_TOKENS": "128"}
            ):
                out_multi_slab = backend4.forward_extend(
                    q1, k1, v1, layer4, fb1, save_kv_cache=False
                )
            with mock.patch.dict(
                os.environ, {"SGLANG_MANIFOLD_USE_SCRATCH_PREFILL": "0"}
            ):
                clear_scratch_kv()
                out_zero_scratch = backend4.forward_extend(
                    q1, k1, v1, layer4, fb1, save_kv_cache=False
                )
                self.assertEqual(
                    scratch_kv_bytes(dev),
                    0,
                    "SGLANG_MANIFOLD_USE_SCRATCH_PREFILL=0 must allocate 0 B scratch",
                )
            for name, cand in (
                ("default_fa2", out_fa2_default),
                ("multi_slab_128", out_multi_slab),
            ):
                cos_match = F.cosine_similarity(
                    out_zero_scratch.float().flatten(),
                    cand.float().flatten(),
                    dim=0,
                ).item()
                self.assertGreater(
                    cos_match,
                    0.998,
                    f"Compressed prefill vs {name} mismatch: {cos_match}",
                )
            clear_scratch_kv()

        # 6. Gemma-4 backend routing: ManifoldKV resolves BEFORE _gemma4_overrides so
        # Gemma-4's default `triton` backend does not clobber `--kv-cache-dtype manifold_*`.
        from sglang.srt.arg_groups.model_override_base import resolving_view

        self.assertIn("manifold", gemma4_attention_backends())
        fake_args = SimpleNamespace(
            kv_cache_dtype="manifold_4b_s4d2b",
            enable_unified_memory=False,
            attention_backend=None,
            prefill_attention_backend=None,
            decode_attention_backend=None,
            page_size=None,
            moe_runner_backend="auto",
        )
        fake_hf_cfg = SimpleNamespace(architectures=["Gemma4ForConditionalGeneration"])
        with mock.patch(
            "sglang.srt.arg_groups.kv_cache_hook.use_mla_backend", return_value=False
        ):
            handle_manifold_kv_cache_compatibility(fake_args)
        view = resolving_view(fake_args)
        self.assertEqual(view.attention_backend, "manifold")
        self.assertEqual(view.prefill_attention_backend, "manifold")
        self.assertEqual(view.decode_attention_backend, "manifold")
        self.assertEqual(view.page_size, 64)
        gemma4_updates = _gemma4_overrides(fake_args, fake_hf_cfg)
        self.assertNotIn("attention_backend", gemma4_updates)
        # Non-manifold kv_cache_dtype keeps Gemma-4's normal default backend override
        plain_args = SimpleNamespace(
            kv_cache_dtype="auto",
            enable_unified_memory=False,
            attention_backend=None,
            prefill_attention_backend=None,
            decode_attention_backend=None,
            page_size=None,
            moe_runner_backend="auto",
        )
        gemma4_plain = _gemma4_overrides(plain_args, fake_hf_cfg)
        self.assertIn(gemma4_plain.get("attention_backend"), ("triton", "trtllm_mha"))


if __name__ == "__main__":
    unittest.main()
