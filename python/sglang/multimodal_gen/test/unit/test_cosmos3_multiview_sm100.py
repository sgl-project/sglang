# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Blackwell SM100 two-stream Cosmos3 multiview attention."""

from __future__ import annotations

import math
import unittest
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from sglang.multimodal_gen.runtime.layers.layernorm import RMSNorm
from sglang.multimodal_gen.runtime.managers.forward_context import set_forward_context
from sglang.multimodal_gen.runtime.models.dits.cosmos3_simulation.multiview_attention import (
    _pack_padded_bshd,
    build_multiview_block_sparsity,
    build_multiview_flex_metadata,
    get_multiview_attention_plan,
    padded_multiview_flex_attention,
)
from sglang.multimodal_gen.runtime.models.dits.cosmos3_simulation.multiview_layout import (
    MaskItem,
    MultiviewAttentionContext,
    MultiviewLayout,
)
from sglang.multimodal_gen.runtime.models.dits.cosmos3_simulation.multiview_sm100_attn import (
    _build_twostream_plan,
    _get_twostream_plan,
    _is_sm100_device,
    can_use_multiview_sm100_attention,
    can_use_multiview_sm100_fast_path,
    multiview_sm100_fused_qknorm_rope_attention,
    multiview_sm100_qknorm_rope_pack_qkv,
    padded_multiview_sm100_attention,
)
from sglang.multimodal_gen.runtime.models.dits.cosmos3video import (
    _apply_qwen3_qk_norm_rope,
)


def _has_sm100_cuda() -> bool:
    return torch.cuda.is_available() and _is_sm100_device(torch.device("cuda:0"))


def _make_batch(quality: str) -> SimpleNamespace:
    return SimpleNamespace(sampling_params=SimpleNamespace(quality=quality))


def _make_layout(
    *,
    num_views: int,
    frames_per_view: int,
    patch_h: int,
    patch_w: int,
    caption_len: int,
    backend: str = "fa4",
) -> MultiviewLayout:
    items = (
        MaskItem(
            token_shape=(num_views * frames_per_view, patch_h, patch_w),
            num_views=num_views,
            is_control=True,
            seconds_per_frame=4.0 / 30.0,
        ),
        MaskItem(
            token_shape=(num_views * frames_per_view, patch_h, patch_w),
            num_views=num_views,
            is_control=False,
            seconds_per_frame=4.0 / 30.0,
        ),
    )
    caps = tuple([caption_len] * num_views)
    return MultiviewLayout(
        items=items,
        num_views=num_views,
        latent_frames=num_views * frames_per_view,
        patch_height=patch_h,
        patch_width=patch_w,
        max_und_tokens=sum(caps),
        caption_lengths=caps,
        backend=backend,
    )


def _dense_truth_table(sp) -> torch.Tensor:
    qwb = sp.q_word_base
    kg = sp.k_group_ids
    aw = sp.allowed_words
    q_ok = qwb >= 0
    k_ok = kg >= 0
    words = aw[
        torch.where(q_ok, qwb, 0)[:, None] + (torch.where(k_ok, kg, 0)[None, :] >> 5)
    ]
    bits = (words >> (torch.where(k_ok, kg, 0)[None, :] & 31)) & 1
    return q_ok[:, None] & k_ok[None, :] & (bits != 0)


def _reconstruct_twostream_mask(sp, plan) -> tuple[torch.Tensor, int]:
    """Reconstruct dense boolean mask from Stream 1 + Stream 2 and count overlaps."""
    s_q = sp.q_word_base.shape[0]
    s_k = sp.k_group_ids.shape[0]
    counts = torch.zeros((s_q, s_k), device=sp.q_word_base.device, dtype=torch.int32)
    qb, kb = plan.q_block_size, plan.kv_block_size
    bm, bn = plan.bm, plan.bn

    # Stream 1 coarse FULL tiles
    for cq in range(plan.full_counts.shape[0]):
        cnt = int(plan.full_counts[cq].item())
        for j in range(cnt):
            ck = int(plan.full_indices[cq, j].item())
            counts[cq * qb : (cq + 1) * qb, ck * kb : (ck + 1) * kb] += 1

    # Stream 2 unified refined FULL (u_qm == -1) + PARTIAL (u_qm >= 0) tiles
    truth = _dense_truth_table(sp)
    rm = torch.arange(bm, device=sp.q_word_base.device)[:, None]
    rn = torch.arange(bn, device=sp.q_word_base.device)[None, :]
    for sq_t in plan.active_sq.tolist():
        uo = int(plan.u_off[sq_t].item())
        uc = int(plan.u_cnt[sq_t].item())
        for j in range(uc):
            sk_t = int(plan.u_idx[uo + j].item())
            qm = int(plan.u_qm[uo + j].item())
            if qm < 0:
                counts[sq_t * bm : (sq_t + 1) * bm, sk_t * bn : (sk_t + 1) * bn] += 1
            elif plan.use_quad_mask:
                q_sp = qm >> 12
                k_sp = (qm >> 4) & 255
                b00 = bool(qm & 1)
                b01 = bool(qm & 2)
                b10 = bool(qm & 4)
                b11 = bool(qm & 8)
                sub = torch.where(
                    rm < q_sp,
                    torch.where(rn < k_sp, b00, b01),
                    torch.where(rn < k_sp, b10, b11),
                )
                counts[sq_t * bm : (sq_t + 1) * bm, sk_t * bn : (sk_t + 1) * bn] += (
                    sub.to(torch.int32)
                )
            else:
                sub = truth[sq_t * bm : (sq_t + 1) * bm, sk_t * bn : (sk_t + 1) * bn]
                counts[sq_t * bm : (sq_t + 1) * bm, sk_t * bn : (sk_t + 1) * bn] += (
                    sub.to(torch.int32)
                )

    overlaps = int((counts > 1).sum().item())
    return counts > 0, overlaps


def _fp64_qknorm_rope(
    x: torch.Tensor,
    w: torch.Tensor,
    eps: float,
    cs: torch.Tensor,
    pos: torch.Tensor,
) -> torch.Tensor:
    b, s, _, d = x.shape
    half = d // 2
    xf = x.double()
    wf = w.double()
    ms = (xf * xf).mean(dim=-1, keepdim=True)
    xn = xf * torch.rsqrt(ms + eps) * wf
    cs_sel = cs[pos].double().view(b, s, 1, d)
    cos = cs_sel[..., :half]
    sin = cs_sel[..., half:]
    x1, x2 = xn[..., :half], xn[..., half:]
    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)


def _fp64_dense_attention(
    q: torch.Tensor,
    k_all: torch.Tensor,
    v_all: torch.Tensor,
    sp,
    real_q: int,
) -> torch.Tensor:
    head_dim = q.shape[-1]
    gqa = q.shape[2] // k_all.shape[2]
    mask = _dense_truth_table(sp)[:real_q]
    qf = q[:, :real_q].double().transpose(1, 2)
    kf = k_all.double().transpose(1, 2).repeat_interleave(gqa, dim=1)
    vf = v_all.double().transpose(1, 2).repeat_interleave(gqa, dim=1)
    scores = torch.matmul(qf, kf.transpose(-1, -2)) / math.sqrt(head_dim)
    scores = scores.masked_fill(~mask[None, None], float("-inf"))
    probs = torch.nan_to_num(torch.softmax(scores, dim=-1), 0.0)
    return torch.matmul(probs, vf).transpose(1, 2)


class TestMultiviewSm100EligibilityAndPlan(unittest.TestCase):
    def test_eligibility_guards(self) -> None:
        lay_fa4 = _make_layout(
            num_views=2,
            frames_per_view=2,
            patch_h=4,
            patch_w=4,
            caption_len=16,
            backend="fa4",
        )
        lay_triton = _make_layout(
            num_views=2,
            frames_per_view=2,
            patch_h=4,
            patch_w=4,
            caption_len=16,
            backend="triton",
        )
        ctx_fa4 = MultiviewAttentionContext(lay_fa4, {}, {})
        ctx_triton = MultiviewAttentionContext(lay_triton, {}, {})
        q = torch.zeros((1, 16, 8, 128), dtype=torch.bfloat16)
        k = torch.zeros((1, 16, 2, 128), dtype=torch.bfloat16)
        v = torch.zeros((1, 16, 2, 128), dtype=torch.bfloat16)
        ku = torch.zeros((1, 8, 2, 128), dtype=torch.bfloat16)
        vu = torch.zeros((1, 8, 2, 128), dtype=torch.bfloat16)
        norm_q = RMSNorm(128, eps=1e-6)
        norm_k = RMSNorm(128, eps=1e-6)
        cs = torch.zeros((16, 128), dtype=torch.bfloat16)
        hidden = torch.zeros((1, 16, 1024), dtype=torch.bfloat16)

        with mock.patch(
            "sglang.multimodal_gen.runtime.models.dits.cosmos3_simulation.multiview_sm100_attn._is_sm100_device",
            return_value=True,
        ):
            with set_forward_context(
                current_timestep=0,
                attn_metadata=None,
                forward_batch=_make_batch("lossless"),
            ):
                self.assertTrue(
                    can_use_multiview_sm100_attention(q, k, v, ku, vu, ctx_fa4)
                )
                self.assertFalse(
                    can_use_multiview_sm100_attention(q, k, v, ku, vu, ctx_triton)
                )
                self.assertFalse(
                    can_use_multiview_sm100_attention(
                        q.float(),
                        k.float(),
                        v.float(),
                        ku.float(),
                        vu.float(),
                        ctx_fa4,
                    )
                )
                self.assertTrue(
                    can_use_multiview_sm100_fast_path(
                        hidden_states=hidden,
                        k_und=ku,
                        v_und=vu,
                        norm_q=norm_q,
                        norm_k=norm_k,
                        cos_sin_cache=cs,
                        head_dim=128,
                        num_heads=8,
                        num_kv_heads=2,
                        context=ctx_fa4,
                    )
                )
            with set_forward_context(
                current_timestep=0,
                attn_metadata=None,
                forward_batch=_make_batch("exact"),
            ):
                self.assertFalse(
                    can_use_multiview_sm100_attention(q, k, v, ku, vu, ctx_fa4)
                )
                self.assertFalse(
                    can_use_multiview_sm100_fast_path(
                        hidden_states=hidden,
                        k_und=ku,
                        v_und=vu,
                        norm_q=norm_q,
                        norm_k=norm_k,
                        cos_sin_cache=cs,
                        head_dim=128,
                        num_heads=8,
                        num_kv_heads=2,
                        context=ctx_fa4,
                    )
                )

    def _build_cpu_sparsity(self, lay: MultiviewLayout) -> object:
        dev = torch.device("cpu")
        real_und = sum(lay.caption_lengths)
        padded_und = ((lay.max_und_tokens + 127) // 128) * 128
        padded_q = ((lay.gen_tokens + 255) // 256) * 256
        offsets = [padded_und]
        for item in lay.items:
            offsets.append(offsets[-1] + item.num_tokens)
        meta = build_multiview_flex_metadata(
            seq_len=padded_und + padded_q,
            full_q_offsets=tuple(offsets),
            items_per_sample=lay.items,
            device=dev,
            num_und=real_und,
            attention_scope=lay.attention_scope,
            decomposed_temporal_window_seconds=lay.decomposed_temporal_window_seconds,
            control_attends_sensor=lay.control_attends_sensor,
            caption_lengths=lay.caption_lengths,
            lidar_attends_captions=lay.lidar_attends_captions,
        )
        return build_multiview_block_sparsity(meta, q_block_size=256, kv_block_size=128)

    def test_twostream_plan_exact_mask_partition_quad_and_bittable(self) -> None:
        # Long semantic runs (>= 128) -> quad_mask exact partition
        lay_long = _make_layout(
            num_views=3,
            frames_per_view=2,
            patch_h=10,
            patch_w=16,
            caption_len=150,
            backend="fa4",
        )
        sp_long = self._build_cpu_sparsity(lay_long)
        plan_long = _build_twostream_plan(sp_long)
        self.assertTrue(plan_long.use_quad_mask)
        self.assertTrue(plan_long.has_full)
        self.assertTrue(plan_long.has_partial)
        recon_long, overlaps_long = _reconstruct_twostream_mask(sp_long, plan_long)
        self.assertEqual(overlaps_long, 0)
        self.assertTrue(torch.equal(recon_long, _dense_truth_table(sp_long)))

        # Verify LPT descending work ordering
        work = plan_long.u_cnt[plan_long.active_sq]
        self.assertTrue(bool((work[:-1] >= work[1:]).all().item()))

        # Short runs (< 64) -> automatic bit-table fallback, still exact partition
        lay_short = _make_layout(
            num_views=3,
            frames_per_view=3,
            patch_h=4,
            patch_w=6,
            caption_len=30,
            backend="fa4",
        )
        sp_short = self._build_cpu_sparsity(lay_short)
        plan_short = _build_twostream_plan(sp_short)
        self.assertFalse(plan_short.use_quad_mask)
        recon_short, overlaps_short = _reconstruct_twostream_mask(sp_short, plan_short)
        self.assertEqual(overlaps_short, 0)
        self.assertTrue(torch.equal(recon_short, _dense_truth_table(sp_short)))


@pytest.mark.skipif(not _has_sm100_cuda(), reason="Requires SM100/SM103 CUDA GPU")
class TestMultiviewSm100Kernels(unittest.TestCase):
    def test_fused_qknorm_rope_pack_matches_fp64_oracle(self) -> None:
        torch.manual_seed(7)
        dev = torch.device("cuda:0")
        for batch_size, s_gen, s_und, h_q, h_kv in [
            (1, 513, 197, 32, 8),
            (2, 129, 300, 12, 4),  # S_und > S_gen and non-power-of-2 H_q
        ]:
            d = 128
            padded_q = ((s_gen + 255) // 256) * 256
            padded_und = ((s_und + 127) // 128) * 128
            qkv = (
                torch.randn(
                    batch_size,
                    s_gen,
                    h_q + 2 * h_kv,
                    d,
                    device=dev,
                    dtype=torch.bfloat16,
                )
                * 0.5
            )
            ku = torch.randn(
                batch_size, s_und, h_kv, d, device=dev, dtype=torch.bfloat16
            )
            vu = torch.randn(
                batch_size, s_und, h_kv, d, device=dev, dtype=torch.bfloat16
            )
            norm_q = RMSNorm(d, eps=1e-6).to(dev, torch.bfloat16)
            norm_k = RMSNorm(d, eps=1e-6).to(dev, torch.bfloat16)
            norm_q.weight.data.uniform_(0.5, 1.5)
            norm_k.weight.data.uniform_(0.5, 1.5)
            n_pos = batch_size * s_gen + 17
            ang = torch.randn(n_pos, d // 2, device=dev, dtype=torch.float32)
            cs = (
                torch.cat([ang.cos(), ang.sin()], dim=-1)
                .to(torch.bfloat16)
                .contiguous()
            )
            pos = torch.randperm(n_pos, device=dev, dtype=torch.int64)[
                : batch_size * s_gen
            ]

            qkv_ref = qkv.clone()
            qb = qkv_ref[:, :, :h_q]
            kb = qkv_ref[:, :, h_q : h_q + h_kv]
            vb = qkv_ref[:, :, h_q + h_kv :]
            qb, kb = _apply_qwen3_qk_norm_rope(
                qb, kb, norm_q, norm_k, d, cs, pos, round_norm_before_rope=False
            )
            buf_ref: dict = {}
            qp_ref = _pack_padded_bshd((qb, padded_q), buffer_cache=buf_ref, slot="q")
            kp_ref = _pack_padded_bshd(
                (ku, padded_und), (kb, padded_q), buffer_cache=buf_ref, slot="k"
            )
            vp_ref = _pack_padded_bshd(
                (vu, padded_und), (vb, padded_q), buffer_cache=buf_ref, slot="v"
            )

            buf_new: dict = {}
            qp_new, kp_new, vp_new = multiview_sm100_qknorm_rope_pack_qkv(
                qkv=qkv,
                k_und=ku,
                v_und=vu,
                norm_q_weight=norm_q.weight,
                norm_k_weight=norm_k.weight,
                eps=1e-6,
                cos_sin_cache=cs,
                rope_cache_positions=pos,
                num_heads=h_q,
                num_kv_heads=h_kv,
                padded_q_len=padded_q,
                padded_und_len=padded_und,
                buffer_cache=buf_new,
            )

            self.assertTrue(torch.equal(vp_ref, vp_new))
            self.assertTrue(torch.equal(kp_ref[:, :s_und], kp_new[:, :s_und]))

            q64 = _fp64_qknorm_rope(qkv[:, :, :h_q], norm_q.weight, 1e-6, cs, pos)
            k64 = _fp64_qknorm_rope(
                qkv[:, :, h_q : h_q + h_kv], norm_k.weight, 1e-6, cs, pos
            )
            q_ref_rms = (qp_ref[:, :s_gen].double() - q64).pow(2).mean().sqrt().item()
            q_new_rms = (qp_new[:, :s_gen].double() - q64).pow(2).mean().sqrt().item()
            k_ref_rms = (
                (kp_ref[:, padded_und : padded_und + s_gen].double() - k64)
                .pow(2)
                .mean()
                .sqrt()
                .item()
            )
            k_new_rms = (
                (kp_new[:, padded_und : padded_und + s_gen].double() - k64)
                .pow(2)
                .mean()
                .sqrt()
                .item()
            )
            self.assertLessEqual(q_new_rms, q_ref_rms + 1e-5)
            self.assertLessEqual(k_new_rms, k_ref_rms + 1e-5)

    def test_twostream_attention_quad_and_bittable_match_fp64_and_fa4(self) -> None:
        torch.manual_seed(11)
        dev = torch.device("cuda:0")
        cases = [
            # (nv, fpv, ph, pw, cap_len, batch, h_q, h_kv, expect_quad, expect_full)
            (3, 3, 10, 16, 150, 1, 32, 8, True, True),
            (3, 3, 10, 16, 150, 2, 16, 4, True, True),  # Ulysses head-sharded + B=2
            (
                3,
                3,
                4,
                6,
                30,
                2,
                16,
                4,
                False,
                False,
            ),  # Bit-table fallback + has_full=False
        ]
        for nv, fpv, ph, pw, cap_len, b, h_q, h_kv, exp_quad, exp_full in cases:
            lay = _make_layout(
                num_views=nv,
                frames_per_view=fpv,
                patch_h=ph,
                patch_w=pw,
                caption_len=cap_len,
                backend="fa4",
            )
            s_gen = lay.gen_tokens
            s_und = sum(lay.caption_lengths)
            ctx_b = MultiviewAttentionContext(lay, {}, {})
            ctx_n = MultiviewAttentionContext(lay, {}, {})

            q = torch.randn(b, s_gen, h_q, 128, device=dev, dtype=torch.bfloat16) * 0.25
            k = (
                torch.randn(b, s_gen, h_kv, 128, device=dev, dtype=torch.bfloat16)
                * 0.25
            )
            v = (
                torch.randn(b, s_gen, h_kv, 128, device=dev, dtype=torch.bfloat16)
                * 0.25
            )
            ku = (
                torch.randn(b, s_und, h_kv, 128, device=dev, dtype=torch.bfloat16)
                * 0.25
            )
            vu = (
                torch.randn(b, s_und, h_kv, 128, device=dev, dtype=torch.bfloat16)
                * 0.25
            )

            out_b = padded_multiview_flex_attention(q, k, v, ku, vu, ctx_b)
            out_n = padded_multiview_sm100_attention(q, k, v, ku, vu, ctx_n)

            sp, geom = get_multiview_attention_plan(
                ctx_n, real_und_len=s_und, real_q_len=s_gen, device=dev
            )
            ts = _get_twostream_plan(
                ctx_n, sp, real_und_len=s_und, real_q_len=s_gen, device=dev
            )
            self.assertEqual(ts.use_quad_mask, exp_quad)
            self.assertEqual(ts.has_full, exp_full)

            qp_ref = _pack_padded_bshd(
                (q, geom.padded_q_len), buffer_cache=None, slot="q"
            )
            kp_ref = _pack_padded_bshd(
                (ku, geom.padded_und_len),
                (k, geom.padded_q_len),
                buffer_cache=None,
                slot="k",
            )
            vp_ref = _pack_padded_bshd(
                (vu, geom.padded_und_len),
                (v, geom.padded_q_len),
                buffer_cache=None,
                slot="v",
            )
            out64 = _fp64_dense_attention(qp_ref, kp_ref, vp_ref, sp, s_gen)

            max_diff_fa4 = (out_b.float() - out_n.float()).abs().max().item()
            rms_n = (out_n.double() - out64).pow(2).mean().sqrt().item()
            self.assertLess(max_diff_fa4, 1.5e-3)
            self.assertLess(rms_n, 2e-4)

    def test_fused_qknorm_rope_attention_e2e_matches_baseline(self) -> None:
        torch.manual_seed(19)
        dev = torch.device("cuda:0")
        lay = _make_layout(
            num_views=3,
            frames_per_view=2,
            patch_h=10,
            patch_w=16,
            caption_len=150,
            backend="fa4",
        )
        b, s_gen, s_und, h_q, h_kv, d = (
            1,
            lay.gen_tokens,
            sum(lay.caption_lengths),
            16,
            4,
            128,
        )
        qkv = (
            torch.randn(b, s_gen, h_q + 2 * h_kv, d, device=dev, dtype=torch.bfloat16)
            * 0.3
        )
        ku = torch.randn(b, s_und, h_kv, d, device=dev, dtype=torch.bfloat16) * 0.3
        vu = torch.randn(b, s_und, h_kv, d, device=dev, dtype=torch.bfloat16) * 0.3
        norm_q = RMSNorm(d, eps=1e-6).to(dev, torch.bfloat16)
        norm_k = RMSNorm(d, eps=1e-6).to(dev, torch.bfloat16)
        ang = torch.randn(b * s_gen, d // 2, device=dev, dtype=torch.float32)
        cs = torch.cat([ang.cos(), ang.sin()], dim=-1).to(torch.bfloat16).contiguous()
        pos = torch.arange(b * s_gen, device=dev, dtype=torch.int64)

        qkv_ref = qkv.clone()
        qb, kb = _apply_qwen3_qk_norm_rope(
            qkv_ref[:, :, :h_q],
            qkv_ref[:, :, h_q : h_q + h_kv],
            norm_q,
            norm_k,
            d,
            cs,
            pos,
            round_norm_before_rope=False,
        )
        vb = qkv_ref[:, :, h_q + h_kv :]
        out_b = padded_multiview_flex_attention(
            qb, kb, vb, ku, vu, MultiviewAttentionContext(lay, {}, {})
        )

        out_n = multiview_sm100_fused_qknorm_rope_attention(
            qkv=qkv,
            k_und=ku,
            v_und=vu,
            norm_q_weight=norm_q.weight,
            norm_k_weight=norm_k.weight,
            eps=1e-6,
            cos_sin_cache=cs,
            rope_cache_positions=pos,
            num_heads=h_q,
            num_kv_heads=h_kv,
            context=MultiviewAttentionContext(lay, {}, {}),
        )
        self.assertLess((out_b.float() - out_n.float()).abs().max().item(), 2e-3)


if __name__ == "__main__":
    unittest.main()
