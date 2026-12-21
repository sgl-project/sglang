"""Unit tests for Inkling Ascend NPU adaptation (ShortConv, Attention, MoE, Config, Multimodal)."""

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from sglang.srt.utils import is_npu
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=60, suite="extra-b-test-1-npu-a3")

pytestmark = pytest.mark.skipif(not is_npu(), reason="Requires Ascend NPU")


def _ref_causal_conv1d(
    x, weight, cache_init, has_state, qsl, use_residual=True, silu=False
):
    T, D = x.shape
    W = weight.shape[1]
    out = torch.empty_like(x)
    new_cache = cache_init.clone()
    B = len(qsl) - 1
    for b in range(B):
        s, e = int(qsl[b]), int(qsl[b + 1])
        seg = x[s:e]
        qlen = e - s
        if qlen <= 0:
            continue
        pref = (
            cache_init[b]
            if bool(has_state[b])
            else torch.zeros(W - 1, D, dtype=x.dtype, device=x.device)
        )
        cat = torch.cat([pref, seg], dim=0).float()
        w_f = weight.float()
        acc = torch.zeros(qlen, D, dtype=torch.float32, device=x.device)
        for iw in range(W):
            acc += cat[iw : iw + qlen] * w_f[:, iw].unsqueeze(0)
        if silu:
            acc = F.silu(acc)
        if use_residual:
            acc = acc + seg.float()
        out[s:e] = acc.to(x.dtype)
        new_cache[b] = cat[-W + 1 :].to(x.dtype)
    return out, new_cache


def test_sconv_extend_decode_and_prefix_cache_parity():
    import torch_npu  # noqa: F401

    from sglang.kernels.ops.mamba.inkling_sconv_triton import (
        _update_sconv_cache_torch,
        causal_conv1d,
        fused_causal_conv1d_update_decode,
        fused_extend_sconv_metadata,
        precompute_helion_extend_metadata,
        update_sconv_cache,
    )

    device = torch.device("npu:0")
    torch.manual_seed(42)

    # Test both small multi-sequence extend (with mixed has_state + PAD slot)
    # and large T=1025 extend (verifies safe clamped masked loads against SMMU fault).
    for lengths, has_state_list in [
        ([5, 2, 7], [False, True, True]),
        ([1025], [False]),
    ]:
        B = len(lengths)
        T = sum(lengths)
        D, W = 768, 4
        x = torch.randn(T, D, dtype=torch.bfloat16, device=device)
        w = torch.randn(D, W, dtype=torch.bfloat16, device=device) * 0.1
        pool = torch.randn(16, W - 1, D, dtype=torch.bfloat16, device=device)
        slot0_before = pool[0].clone()
        cache_indices = torch.tensor(
            list(range(1, B + 1)), dtype=torch.int64, device=device
        )
        has_state = torch.tensor(has_state_list, dtype=torch.bool, device=device)
        qsl = torch.tensor(
            [0] + list(np.cumsum(lengths)), dtype=torch.int32, device=device
        )

        # On NPU fused_extend_sconv_metadata must safely return None (fallback).
        assert (
            fused_extend_sconv_metadata(
                B=B,
                T=T,
                cache_indices=cache_indices,
                his_mode=0,
                extend_seq_lens=qsl[1:] - qsl[:-1],
                his_src=has_state,
            )
            is None
        )

        meta = precompute_helion_extend_metadata(B, T, W, cache_indices, has_state, qsl)
        y = causal_conv1d(
            x,
            w,
            pool,
            meta["cache_mask"],
            meta["safe_idx"],
            meta["cu"],
            meta["si"],
            activation=None,
            use_residual=True,
            is_decode=False,
        )

        init_slices = torch.stack([pool[int(ci)] for ci in cache_indices], dim=0)
        y_ref, cache_ref = _ref_causal_conv1d(x, w, init_slices, has_state, qsl)
        assert (y - y_ref).abs().max().item() < 2e-2

        # Verify NPU Triton update_sconv_cache and pure-PyTorch fallback match reference.
        pool_triton = pool.clone()
        pool_torch = pool.clone()
        update_sconv_cache(x, pool_triton, cache_indices, has_state, qsl)
        _update_sconv_cache_torch(x, pool_torch, cache_indices, has_state, qsl)
        for b, ci in enumerate(cache_indices.tolist()):
            assert torch.equal(pool_triton[ci], cache_ref[b])
            assert torch.equal(pool_torch[ci], cache_ref[b])
        assert torch.equal(pool_triton[0], slot0_before)

    # Decode with PAD_SLOT_ID=-1 + track_mask
    from sglang.kernels.ops.mamba.inkling_sconv_triton import (
        fused_decode_sconv_metadata,
    )

    B_dec, D, W = 4, 768, 4
    pool_dec = torch.randn(16, W - 1, D, dtype=torch.bfloat16, device=device)
    slot0_dec = pool_dec[0].clone()
    x_dec = torch.randn(B_dec, D, dtype=torch.bfloat16, device=device)
    w_dec = torch.randn(D, W, dtype=torch.bfloat16, device=device) * 0.1
    ci_dec = torch.tensor([2, -1, 5, 8], dtype=torch.int64, device=device)
    _, _, pre_d = fused_decode_sconv_metadata(B=B_dec, cache_indices=ci_dec)
    track_mask = torch.tensor(
        [True, False, True, False], dtype=torch.bool, device=device
    )
    track_idx = torch.tensor([10, 0, 11, 0], dtype=torch.int64, device=device)
    y_dec = fused_causal_conv1d_update_decode(
        x_dec,
        w_dec,
        pool_dec,
        ci_dec,
        pre_d["cache_mask"],
        activation=None,
        use_residual=True,
        track_mask=track_mask,
        track_indices=track_idx,
    )
    assert y_dec.shape == (B_dec, D)
    assert torch.equal(pool_dec[0], slot0_dec), "PAD_SLOT_ID=-1 must not touch slot 0"
    assert torch.equal(pool_dec[10], pool_dec[2]), (
        "track_indices[0] must mirror updated slot 2"
    )
    assert torch.equal(pool_dec[11], pool_dec[5]), (
        "track_indices[2] must mirror updated slot 5"
    )


def test_sconv_mtp_tracking_kernels():
    import torch_npu  # noqa: F401

    from sglang.kernels.ops.mamba.inkling_sconv_triton import (
        fused_decode_sconv_metadata,
        save_intermediate_conv_windows,
    )
    from sglang.kernels.ops.mamba.mamba_state_indices_triton import (
        fused_replay_state_indices,
    )
    from sglang.srt.models.inkling_common.sconv import (
        fused_draft_extend_sconv_cache,
        fused_gather_scatter_to_sconv_cache,
    )

    device = torch.device("npu:0")
    torch.manual_seed(7)
    D, W = 256, 4

    # fused_decode_sconv_metadata
    ci = torch.tensor([3, -1, 5], dtype=torch.int64, device=device)
    qsl, his, dmeta = fused_decode_sconv_metadata(B=3, cache_indices=ci)
    assert qsl.tolist() == [0, 1, 2, 3]
    assert his.tolist() == [True, True, True]
    assert dmeta["cache_mask"].view(-1).tolist() == [True, False, True]
    assert dmeta["safe_idx"].tolist() == [3, 0, 5]

    # save_intermediate_conv_windows (B=2, draft_token_num=3)
    pool = torch.randn(12, W - 1, D, dtype=torch.bfloat16, device=device)
    x = torch.randn(2, 3, D, dtype=torch.bfloat16, device=device)
    ci_e = torch.tensor([1, 2], dtype=torch.int64, device=device)
    inter_out = torch.zeros(4, 3, W - 1, D, dtype=torch.bfloat16, device=device)
    save_intermediate_conv_windows(
        pool, x, ci_e, inter_out, batch_size=2, draft_token_num=3
    )
    assert torch.equal(inter_out[0, 2], x[0])
    assert torch.equal(inter_out[1, 2], x[1])

    # fused_replay_state_indices (ACLGraph decode mamba index mapping)
    mapping = torch.tensor([10, 20, 30, 40], dtype=torch.int64, device=device)
    req_idx = torch.tensor([2, 0], dtype=torch.int32, device=device)
    out_idx = torch.full((4,), -1, dtype=torch.int32, device=device)
    fused_replay_state_indices(
        req_pool_indices=req_idx,
        mamba_index_mapping=mapping,
        out_state_indices=out_idx,
        valid_bs=2,
        total_bs=4,
    )
    assert out_idx[:2].tolist() == [30, 10]
    assert out_idx[2:].tolist() == [-1, -1]

    # fused_gather_scatter_to_sconv_cache
    h_flat = torch.randn(10, D, dtype=torch.bfloat16, device=device)
    track_conv_idx = torch.tensor(
        [[1, 2, 3], [5, 6, 7]], dtype=torch.int32, device=device
    )
    mask = torch.tensor([True, False], dtype=torch.bool, device=device)
    dst_gs = torch.tensor([6, 7], dtype=torch.int64, device=device)
    slot7_before = pool[7].clone()
    fused_gather_scatter_to_sconv_cache(h_flat, pool, track_conv_idx, mask, dst_gs)
    assert torch.equal(pool[6], h_flat[1:4])
    assert torch.equal(pool[7], slot7_before)

    # fused_draft_extend_sconv_cache
    fused_draft_extend_sconv_cache(
        x,
        pool,
        torch.tensor([1, 2], dtype=torch.int32, device=device),
        torch.tensor([2, 3], dtype=torch.int32, device=device),
        draft_token_num=3,
    )
    assert torch.equal(pool[2], x[1])
    assert torch.isfinite(pool[1]).all()


def test_gate_topk_and_inkling_gate_parity():
    import torch_npu  # noqa: F401

    from sglang.kernels.ops.moe.gate_topk import gate_topk
    from sglang.srt.models.inkling_common.moe import InklingGate

    device = torch.device("npu:0")
    torch.manual_seed(123)

    scores = torch.randn(16, 256, dtype=torch.float32, device=device)
    vals, idx = gate_topk(scores, 6, return_values=True)
    ref_vals, ref_idx = torch.topk(scores, 6, dim=-1, largest=True, sorted=True)
    assert idx.dtype == torch.int32
    assert torch.equal(idx.long(), ref_idx)
    assert torch.allclose(vals, ref_vals)

    H, E_r, E_s, K = 768, 256, 2, 6
    gate = InklingGate(
        d_model=H,
        n_routed_experts=E_r,
        n_shared_experts=E_s,
        experts_per_token=K,
        route_scale=8.0,
        layer_id=0,
        norm_after_topk=True,
        use_global_scale=True,
        use_gate_bias=True,
        gate_activation="sigmoid",
        shared_expert_sink=True,
    ).to(device=device, dtype=torch.bfloat16)
    gate.emit_packed_topk = False
    w = torch.randn(E_r + E_s, H, dtype=torch.bfloat16, device=device) * 0.05
    gate.weight.weight_loader(gate.weight, w)
    gate.bias.data.copy_(torch.randn(E_r, dtype=torch.float32, device=device) * 0.1)
    gate.global_scale.data.fill_(0.85)

    x = torch.randn(8, H, dtype=torch.bfloat16, device=device)
    rw, tids, sgam, packed = gate(x)
    assert packed is None and tids.dtype == torch.int32

    logits_ref = torch.mm(x.float(), w.float().T)
    _, ref_tids = torch.topk(
        logits_ref.sigmoid()[:, :-E_s] + gate.bias.float(), K, dim=-1
    )
    sel = torch.cat(
        [logits_ref[:, :-E_s].gather(-1, ref_tids), logits_ref[:, -E_s:]], dim=-1
    )
    lp = F.logsigmoid(sel)
    w_ref = torch.exp(lp - torch.logsumexp(lp, dim=-1, keepdim=True)) * 8.0 * 0.85
    assert torch.equal(tids.long(), ref_tids)
    assert (rw.float() - w_ref[:, :K]).abs().max().item() < 5e-3
    assert (sgam.float() - w_ref[:, K:]).abs().max().item() < 5e-3


def test_silu_and_mul_and_deinterleaved_moe_parity():
    import torch_npu

    from sglang.kernels.ops.moe.inkling_moe import silu_and_mul_triton
    from sglang.srt.models.inkling_common.util import deinterleave_gate_up

    device = torch.device("npu:0")
    torch.manual_seed(99)
    M, H, F_inter = 8, 768, 384

    gu = torch.randn(M, 2 * F_inter, dtype=torch.bfloat16, device=device)
    out = silu_and_mul_triton(gu)
    ref = (F.silu(gu[:, 0::2].float()) * gu[:, 1::2].float()).to(torch.bfloat16)
    assert (out - ref).abs().max().item() < 2e-2

    w13_inter = (
        torch.randn(2, 2 * F_inter, H, dtype=torch.bfloat16, device=device) * 0.05
    )
    w2 = torch.randn(2, H, F_inter, dtype=torch.bfloat16, device=device) * 0.05
    w13_contig = deinterleave_gate_up(w13_inter, dim=1)
    x = torch.randn(M, H, dtype=torch.bfloat16, device=device)
    for e in range(2):
        y_inter = torch.mm(silu_and_mul_triton(torch.mm(x, w13_inter[e].T)), w2[e].T)
        y_contig = torch.mm(
            torch_npu.npu_swiglu(torch.mm(x, w13_contig[e].T), dim=-1), w2[e].T
        )
        assert (y_inter - y_contig).abs().max().item() < 2e-2


def test_triton_attention_rel_bias_full_and_swa():
    import torch_npu  # noqa: F401

    from sglang.kernels.ops.attention.extend_attention import extend_attention_fwd
    from sglang.kernels.ops.attention.score_mod import relative_bias_score_mod
    from sglang.srt.models.inkling_common.attn import (
        RelLogitsProj,
        compute_log_scaling_tau,
    )

    device = torch.device("npu:0")
    torch.manual_seed(17)

    # RelLogitsProj + log_scaling_tau
    rel_proj = RelLogitsProj(d_rel=16, rel_extent=1024).to(
        device=device, dtype=torch.bfloat16
    )
    rel_proj.proj.data.copy_(
        torch.randn(16, 1024, dtype=torch.bfloat16, device=device) * 0.05
    )
    r = torch.randn(8, 8, 16, dtype=torch.bfloat16, device=device)
    pos = torch.tensor([0, 10, 500, 200000] * 2, dtype=torch.int64, device=device)
    tau = compute_log_scaling_tau(pos, n_floor=128000, alpha=0.1)
    rel_out = rel_proj(r, log_scaling_tau=tau)
    rel_ref = torch.einsum(
        "thd,de->the",
        (r.float() * tau.view(-1, 1, 1)).to(torch.bfloat16).float(),
        rel_proj.proj.float(),
    ).to(torch.bfloat16)
    assert (rel_out - rel_ref).abs().max().item() < 2e-2

    # Triton extend_attention_fwd with relative_bias_score_mod (Full & SWA=15)
    Hq, Hkv, D, rel_ext = 8, 2, 128, 32
    pref_len, ext_len = 20, 16
    total_len = pref_len + ext_len
    sm_scale = 1.0 / D

    q = torch.randn(ext_len, Hq, D, dtype=torch.bfloat16, device=device) * 0.5
    k_buf = (
        torch.randn(total_len + 8, Hkv, D, dtype=torch.bfloat16, device=device) * 0.5
    )
    v_buf = (
        torch.randn(total_len + 8, Hkv, D, dtype=torch.bfloat16, device=device) * 0.5
    )
    k_ext = k_buf[pref_len:total_len]
    v_ext = v_buf[pref_len:total_len]
    rel_bias = (
        torch.randn(ext_len, Hq, rel_ext, dtype=torch.bfloat16, device=device) * 0.2
    )

    kv_indptr = torch.tensor([0, pref_len], dtype=torch.int32, device=device)
    kv_indices = torch.arange(pref_len, dtype=torch.int32, device=device)
    qo_indptr = torch.tensor([0, ext_len], dtype=torch.int32, device=device)

    for swa in (-1, 15):
        o = torch.empty_like(q)
        extend_attention_fwd(
            q,
            k_ext,
            v_ext,
            o,
            k_buf,
            v_buf,
            qo_indptr,
            kv_indptr,
            kv_indices,
            None,
            True,
            None,
            ext_len,
            1.0,
            1.0,
            sm_scale=sm_scale,
            logit_cap=0.0,
            sliding_window_size=swa,
            score_mod=relative_bias_score_mod,
            aux_tensors=[rel_bias],
        )
        # Pure PyTorch FP32 reference
        k_full = k_buf[:total_len].repeat_interleave(Hq // Hkv, dim=1).float()
        v_full = v_buf[:total_len].repeat_interleave(Hq // Hkv, dim=1).float()
        scores = torch.einsum("qhd,khd->hqk", q.float(), k_full) * sm_scale
        q_pos = torch.arange(pref_len, total_len, device=device)[:, None]
        k_pos = torch.arange(total_len, device=device)[None, :]
        dist = q_pos - k_pos
        valid = dist >= 0
        if swa > 0:
            valid = valid & (dist <= swa)
        in_rel = valid & (dist < rel_ext)
        rel_idx = dist.clamp(0, rel_ext - 1)
        rb = rel_bias.permute(1, 0, 2).float()
        bias = torch.gather(rb, 2, rel_idx.unsqueeze(0).expand(Hq, -1, -1))
        scores = scores + torch.where(in_rel.unsqueeze(0), bias, 0.0)
        scores = scores.masked_fill(~valid.unsqueeze(0), float("-inf"))
        probs = torch.softmax(scores, dim=-1)
        o_ref = torch.einsum("hqk,khd->qhd", probs, v_full).to(torch.bfloat16)
        assert (o - o_ref).abs().max().item() < 2e-2, f"Mismatch for swa={swa}"

    # Regression test for Ascend 910C Mix-Core (AIC+AIV) deadlock when SLIDING_WINDOW_SIZE > 0
    # and prefix_len >= sliding_window_size with multi-block extend (grid=(1, 1, 3)).
    q_swa = torch.randn(94, 1, D, dtype=torch.bfloat16, device=device) * 0.25
    k_swa_buf = torch.randn(640, 1, D, dtype=torch.bfloat16, device=device) * 0.25
    v_swa_buf = torch.randn(640, 1, D, dtype=torch.bfloat16, device=device) * 0.25
    k_swa_ext = torch.randn(94, 1, D, dtype=torch.bfloat16, device=device) * 0.25
    v_swa_ext = torch.randn(94, 1, D, dtype=torch.bfloat16, device=device) * 0.25
    o_swa = torch.empty_like(q_swa)
    rb_swa = torch.randn(94, 1, 512, dtype=torch.bfloat16, device=device) * 0.1
    extend_attention_fwd(
        q_swa,
        k_swa_ext,
        v_swa_ext,
        o_swa,
        k_swa_buf,
        v_swa_buf,
        torch.tensor([0, 94], dtype=torch.int32, device=device),
        torch.tensor([0, 511], dtype=torch.int32, device=device),
        torch.arange(511, dtype=torch.int64, device=device),
        None,
        True,
        None,
        94,
        1.0,
        1.0,
        sm_scale=sm_scale,
        logit_cap=0.0,
        sliding_window_size=511,
        page_size=128,
        score_mod=relative_bias_score_mod,
        aux_tensors=[rb_swa],
    )
    torch.npu.synchronize()
    assert torch.isfinite(o_swa).all()


def test_inkling_image_processor_numpy_fallback():
    from sglang.srt.multimodal.inkling.image_processing import (
        IMAGE_MEAN,
        IMAGE_STD,
        PAD_NORM,
        _fill_patches_numba,
    )

    rng = np.random.default_rng(42)
    h, w, ps = 53, 81, 40
    arr = rng.integers(0, 256, size=(h, w, 3), dtype=np.uint8)
    nph = (h + ps - 1) // ps
    npw = w // ps + 1
    patches = np.empty((nph * npw, ps, ps, 3), dtype=np.float32)
    _fill_patches_numba(arr, ps, patches, IMAGE_MEAN, IMAGE_STD, PAD_NORM)

    ref = np.empty_like(patches)
    inv255 = np.float32(1.0 / 255.0)
    for k in range(nph * npw):
        i, j = divmod(k, npw)
        for y in range(ps):
            iy = i * ps + y
            for x in range(ps):
                ix = j * ps + x
                if iy < h and ix < w:
                    ref[k, y, x] = (
                        arr[iy, ix].astype(np.float32) * inv255 - IMAGE_MEAN
                    ) / IMAGE_STD
                else:
                    ref[k, y, x] = PAD_NORM
    np.testing.assert_allclose(patches, ref, rtol=1e-6, atol=1e-6)


def test_inkling_npu_config_overrides():
    from sglang.srt.arg_groups.model_overrides.inkling import _inkling_overrides
    from sglang.srt.layers.attention.triton_backend import TritonAttnBackend

    assert TritonAttnBackend.needs_cpu_seq_lens is False

    fake_cfg = SimpleNamespace(
        device="npu",
        swa_full_tokens_ratio=None,
        mamba_full_memory_ratio=None,
        mamba_radix_cache_strategy="auto",
        disable_radix_cache=False,
        attention_backend="ascend",
        prefill_attention_backend="ascend",
        decode_attention_backend="ascend",
    )
    fake_hf = SimpleNamespace(architectures=["InklingForConditionalGeneration"])
    with patch(
        "sglang.srt.arg_groups.model_overrides.inkling.resolving_view",
        return_value=fake_cfg,
    ):
        ov = _inkling_overrides(None, fake_hf)
    assert ov["attention_backend"] == "triton"
    assert ov["prefill_attention_backend"] == "triton"
    assert ov["decode_attention_backend"] == "triton"
    assert ov["mamba_radix_cache_strategy"] == "extra_buffer"
    assert ov["uses_mamba_radix_cache"] is True

    # Ensure only Inkling skips _init_npu_conv_state; KDA shapes (which also set
    # disable_conv_window_dedup=True) must stay on _init_npu_conv_state so NPU
    # speculative draft-token conv window extension is preserved.
    from sglang.srt.configs.inkling import InklingConvStateShape
    from sglang.srt.configs.mamba_utils import KimiLinearStateShape

    inkling_shape = InklingConvStateShape(
        conv=[(3, 768)] * 6,
        temporal=(0, 0, 0),
    )
    kda_shape = KimiLinearStateShape.create(
        tp_world_size=1,
        num_heads=4,
        head_dim=64,
        conv_kernel_size=4,
    )
    assert inkling_shape.disable_conv_window_dedup is True
    assert getattr(inkling_shape, "skip_npu_conv_state_init", False) is True
    assert kda_shape.disable_conv_window_dedup is True
    assert getattr(kda_shape, "skip_npu_conv_state_init", False) is False
