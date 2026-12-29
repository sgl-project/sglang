# SPDX-License-Identifier: Apache-2.0
"""Unit and parity tests for SGLang ManifoldKV (2-, 4-, and 5-bit) backend."""

from __future__ import annotations

import math
import os
import types
import unittest
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from sglang.srt.arg_groups.choices import (
    ATTENTION_BACKEND_CHOICES,
    BUILT_IN_KV_CACHE_DTYPES,
)
from sglang.srt.layers.attention.attention_registry import ATTENTION_BACKENDS
from sglang.srt.layers.attention.manifold.format import (
    LM_DELTA,
    MANIFOLD_PRESETS,
    build_rht_matrix,
    compute_postrope_cs_precond,
    get_lloyd_max_codebook,
    get_manifold_preset,
    slot_size,
)
from sglang.srt.layers.attention.manifold.triton_decode import (
    manifold_paged_decode_attention,
    manifold_paged_verify_attention,
)
from sglang.srt.layers.attention.manifold.triton_store import (
    manifold_dequant_kv,
    manifold_store,
    manifold_unpack_paged_to_bf16,
)
from sglang.srt.layers.attention.manifold_backend import ManifoldAttnBackend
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
        for name in ("manifold_2b2b", "manifold_4b4b", "manifold_5b5b_fp16"):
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

    def test_wire_format_slot_sizes_and_codebooks(self):
        self.assertEqual(slot_size(128, "manifold_2b2b", block_size=64), 76)
        self.assertEqual(slot_size(128, "manifold_4b4b", block_size=64), 140)
        self.assertEqual(slot_size(128, "manifold_5b5b_fp16", block_size=64), 172)
        self.assertEqual(slot_size(256, "manifold_2b2b", block_size=64), 148)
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


if __name__ == "__main__":
    unittest.main()
