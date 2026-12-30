"""Correctness tests for sliding-window bounds in Triton extend_attention.

Covers causal and non-causal SWA across both the 2-stage ``extend_attention_fwd``
kernel (prefix + extend stages) and the 1-stage ``extend_attention_fwd_unified``
kernel, including tile-boundary windows, ragged multi-request batches,
prefix > window, extend > window (blocks with zero visible prefix keys),
custom masks combined with SWA, sinks, LSE output, and paged KV buffers.
"""

from __future__ import annotations

import math

import pytest
import torch

from sglang.kernels.ops.attention.extend_attention import (
    extend_attention_fwd,
    extend_attention_fwd_unified,
)
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=12, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=20, suite="base-b-test-1-gpu-small-amd")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(),
    reason="Triton extend_attention requires a GPU",
)


def _ref_swa_extend(
    q_ext: torch.Tensor,
    k_ext: torch.Tensor,
    v_ext: torch.Tensor,
    k_buf: torch.Tensor,
    v_buf: torch.Tensor,
    prefix_lens: list[int],
    extend_lens: list[int],
    kv_indices: torch.Tensor,
    *,
    sliding_window_size: int,
    is_causal: bool,
    sm_scale: float,
    logit_cap: float = 0.0,
    sinks: torch.Tensor | None = None,
    custom_mask_list: list[torch.Tensor] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact fp32 reference for ragged sliding-window extend attention."""
    hq = q_ext.shape[1]
    hkv = k_ext.shape[1]
    group = hq // hkv
    out_chunks = []
    lse_chunks = []
    q_off = 0
    kv_off = 0
    for idx, (pfx, ext) in enumerate(zip(prefix_lens, extend_lens)):
        q_i = q_ext[q_off : q_off + ext].float()
        ke_i = k_ext[q_off : q_off + ext].float()
        ve_i = v_ext[q_off : q_off + ext].float()
        if pfx > 0:
            locs = kv_indices[kv_off : kv_off + pfx].long()
            kp_i = k_buf[locs].float()
            vp_i = v_buf[locs].float()
            k_all = torch.cat([kp_i, ke_i], dim=0)
            v_all = torch.cat([vp_i, ve_i], dim=0)
        else:
            k_all = ke_i
            v_all = ve_i

        k_rep = k_all.repeat_interleave(group, dim=1)
        v_rep = v_all.repeat_interleave(group, dim=1)

        scores = torch.einsum("qhd,khd->hqk", q_i, k_rep) * sm_scale
        if logit_cap > 0.0:
            scores = logit_cap * torch.tanh(scores / logit_cap)

        q_pos = pfx + torch.arange(ext, device=q_ext.device)[:, None]
        k_pos = torch.arange(pfx + ext, device=q_ext.device)[None, :]
        mask = torch.ones((ext, pfx + ext), dtype=torch.bool, device=q_ext.device)
        if custom_mask_list is not None:
            mask &= custom_mask_list[idx].bool()
        elif is_causal:
            mask &= q_pos >= k_pos
        if sliding_window_size > 0:
            mask &= q_pos <= k_pos + sliding_window_size
            if not is_causal:
                mask &= k_pos <= q_pos + sliding_window_size

        scores = scores.masked_fill(~mask[None, :, :], float("-inf"))
        if sinks is not None:
            sink_col = sinks.float()[:, None, None].expand(hq, ext, 1)
            scores_with_sink = torch.cat([scores, sink_col], dim=-1)
            lse_i = torch.logsumexp(scores_with_sink, dim=-1)
            probs = torch.softmax(scores_with_sink, dim=-1)[..., :-1]
        else:
            lse_i = torch.logsumexp(scores, dim=-1)
            probs = torch.softmax(scores, dim=-1)
            probs = torch.nan_to_num(probs, nan=0.0)

        o_i = torch.einsum("hqk,khd->qhd", probs, v_rep).to(q_ext.dtype)
        out_chunks.append(o_i)
        lse_chunks.append(lse_i.transpose(0, 1))
        q_off += ext
        kv_off += pfx

    return torch.cat(out_chunks, dim=0), torch.cat(lse_chunks, dim=0)


@pytest.mark.parametrize("is_causal", [True, False])
@pytest.mark.parametrize(
    "prefix_lens,extend_lens,window",
    [
        # Prefix == window, extend > window (blocks past W skip entire prefix)
        ([64, 128], [256, 193], 64),
        # Non-tile-aligned window & prefix > window (partial prefix tiles skipped)
        ([130, 300, 17], [200, 95, 140], 72),
        # Exact tile-boundary windows (63/64/65 and 127/128/129 for BLOCK_M=64/128)
        ([128, 65], [130, 129], 63),
        ([128, 64], [192, 64], 64),
        ([129, 65], [195, 131], 65),
        ([260, 129], [300, 257], 127),
        ([256, 128], [384, 256], 128),
        ([257, 129], [385, 258], 129),
        # Tiny window W=1 with prefix and multi-tile extend
        ([37, 128], [135, 70], 1),
        # Zero prefix (extend-only non-causal right bound & causal path)
        ([0, 0], [320, 197], 50),
        # Long prefix >> window
        ([512], [140], 48),
    ],
)
def test_extend_attention_swa_ragged(prefix_lens, extend_lens, window, is_causal):
    torch.manual_seed(0)
    hq, hkv, d = 8, 4, 128
    dtype = torch.bfloat16
    total_ext = sum(extend_lens)
    total_pfx = sum(prefix_lens)
    pool_size = max(total_pfx + 32, 16)

    q = torch.randn(total_ext, hq, d, dtype=dtype, device="cuda") * 0.2
    k = torch.randn(total_ext, hkv, d, dtype=dtype, device="cuda") * 0.2
    v = torch.randn(total_ext, hkv, d, dtype=dtype, device="cuda") * 0.2
    k_buf = torch.randn(pool_size, hkv, d, dtype=dtype, device="cuda") * 0.2
    v_buf = torch.randn(pool_size, hkv, d, dtype=dtype, device="cuda") * 0.2

    qo_indptr = torch.tensor(
        [0] + list(torch.tensor(extend_lens).cumsum(0).tolist()),
        dtype=torch.int32,
        device="cuda",
    )
    kv_indptr = torch.tensor(
        [0] + list(torch.tensor(prefix_lens).cumsum(0).tolist()),
        dtype=torch.int32,
        device="cuda",
    )
    kv_indices = torch.randperm(pool_size, dtype=torch.int32, device="cuda")[:total_pfx]
    sm_scale = 1.0 / math.sqrt(d)

    out = torch.empty_like(q)
    lse = torch.empty((total_ext, hq), dtype=torch.float32, device="cuda")
    extend_attention_fwd(
        q,
        k,
        v,
        out,
        k_buf,
        v_buf,
        qo_indptr,
        kv_indptr,
        kv_indices,
        None,
        is_causal,
        None,
        max(extend_lens),
        1.0,
        1.0,
        sm_scale=sm_scale,
        logit_cap=0.0,
        sliding_window_size=window,
        lse_extend=lse,
    )

    ref_out, ref_lse = _ref_swa_extend(
        q,
        k,
        v,
        k_buf,
        v_buf,
        prefix_lens,
        extend_lens,
        kv_indices,
        sliding_window_size=window,
        is_causal=is_causal,
        sm_scale=sm_scale,
    )
    torch.testing.assert_close(out, ref_out, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(lse, ref_lse, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("is_causal", [True, False])
@pytest.mark.parametrize(
    "prefix_lens,extend_lens,window,window_starts",
    [
        ([64, 128], [256, 193], 64, [0, 32]),
        ([130, 300], [200, 95], 72, [100, 0]),
        ([0, 0], [320, 197], 50, [0, 0]),
        ([37, 128], [135, 70], 1, [10, 200]),
    ],
)
def test_extend_attention_unified_swa(
    prefix_lens, extend_lens, window, window_starts, is_causal
):
    torch.manual_seed(1)
    hq, hkv, d = 8, 4, 128
    dtype = torch.bfloat16
    total_ext = sum(extend_lens)
    total_kv = sum(p + e for p, e in zip(prefix_lens, extend_lens))
    pool_size = total_kv + 32

    q = torch.randn(total_ext, hq, d, dtype=dtype, device="cuda") * 0.2
    k_buf = torch.randn(pool_size, hkv, d, dtype=dtype, device="cuda") * 0.2
    v_buf = torch.randn(pool_size, hkv, d, dtype=dtype, device="cuda") * 0.2
    kv_indices = torch.randperm(pool_size, dtype=torch.int32, device="cuda")[:total_kv]

    qo_indptr = torch.tensor(
        [0] + list(torch.tensor(extend_lens).cumsum(0).tolist()),
        dtype=torch.int32,
        device="cuda",
    )
    kv_lens = [p + e for p, e in zip(prefix_lens, extend_lens)]
    kv_indptr = torch.tensor(
        [0] + list(torch.tensor(kv_lens).cumsum(0).tolist()),
        dtype=torch.int32,
        device="cuda",
    )
    prefix_lens_t = torch.tensor(prefix_lens, dtype=torch.int32, device="cuda")
    window_start_t = torch.tensor(window_starts, dtype=torch.int32, device="cuda")
    sm_scale = 1.0 / math.sqrt(d)

    out = torch.empty_like(q)
    lse = torch.empty((total_ext, hq), dtype=torch.float32, device="cuda")
    extend_attention_fwd_unified(
        q,
        out,
        k_buf,
        v_buf,
        1.0,
        1.0,
        qo_indptr,
        kv_indptr,
        kv_indices,
        prefix_lens_t,
        max(extend_lens),
        sm_scale=sm_scale,
        is_causal=is_causal,
        sliding_window_size=window,
        window_start_pos=window_start_t,
        lse=lse,
    )

    # Gather k_ext, v_ext, prefix kv_indices for reference
    k_ext_list, v_ext_list, pfx_idx_list = [], [], []
    off = 0
    for p, e in zip(prefix_lens, extend_lens):
        pfx_idx_list.append(kv_indices[off : off + p])
        ext_locs = kv_indices[off + p : off + p + e].long()
        k_ext_list.append(k_buf[ext_locs])
        v_ext_list.append(v_buf[ext_locs])
        off += p + e
    ref_out, ref_lse = _ref_swa_extend(
        q,
        torch.cat(k_ext_list, dim=0),
        torch.cat(v_ext_list, dim=0),
        k_buf,
        v_buf,
        prefix_lens,
        extend_lens,
        torch.cat(pfx_idx_list, dim=0),
        sliding_window_size=window,
        is_causal=is_causal,
        sm_scale=sm_scale,
    )
    torch.testing.assert_close(out, ref_out, atol=2e-2, rtol=2e-2)
    torch.testing.assert_close(lse, ref_lse, atol=2e-2, rtol=2e-2)


def test_extend_attention_swa_with_custom_mask_and_sink():
    """SWA prefix bounds remain exact when combined with custom_mask, sinks, and logit_cap."""
    torch.manual_seed(2)
    hq, hkv, d = 8, 4, 128
    dtype = torch.bfloat16
    prefix_lens = [140, 80]
    extend_lens = [132, 96]
    window = 64
    total_ext = sum(extend_lens)
    total_pfx = sum(prefix_lens)
    pool_size = total_pfx + 16

    q = torch.randn(total_ext, hq, d, dtype=dtype, device="cuda") * 0.2
    k = torch.randn(total_ext, hkv, d, dtype=dtype, device="cuda") * 0.2
    v = torch.randn(total_ext, hkv, d, dtype=dtype, device="cuda") * 0.2
    k_buf = torch.randn(pool_size, hkv, d, dtype=dtype, device="cuda") * 0.2
    v_buf = torch.randn(pool_size, hkv, d, dtype=dtype, device="cuda") * 0.2
    sinks = torch.randn(hq, dtype=torch.float32, device="cuda") * 0.5

    qo_indptr = torch.tensor([0, 132, total_ext], dtype=torch.int32, device="cuda")
    kv_indptr = torch.tensor([0, 140, total_pfx], dtype=torch.int32, device="cuda")
    kv_indices = torch.arange(total_pfx, dtype=torch.int32, device="cuda")
    window_kv_offsets = torch.zeros(2, dtype=torch.int32, device="cuda")

    # Build sparse tree-like custom mask (every row sees itself + random past keys)
    masks = []
    flat_masks = []
    mask_indptr = [0]
    for p, e in zip(prefix_lens, extend_lens):
        q_pos = p + torch.arange(e, device="cuda")[:, None]
        k_pos = torch.arange(p + e, device="cuda")[None, :]
        m = (q_pos >= k_pos) & (
            (torch.rand((e, p + e), device="cuda") > 0.4) | (q_pos == k_pos)
        )
        masks.append(m)
        flat_masks.append(m.reshape(-1))
        mask_indptr.append(mask_indptr[-1] + m.numel())
    custom_mask = torch.cat(flat_masks).to(torch.bool)
    mask_indptr_t = torch.tensor(mask_indptr, dtype=torch.int32, device="cuda")
    sm_scale = 1.0 / math.sqrt(d)

    out = torch.empty_like(q)
    extend_attention_fwd(
        q,
        k,
        v,
        out,
        k_buf,
        v_buf,
        qo_indptr,
        kv_indptr,
        kv_indices,
        custom_mask,
        True,
        mask_indptr_t,
        max(extend_lens),
        1.0,
        1.0,
        sm_scale=sm_scale,
        logit_cap=30.0,
        skip_prefix_custom_mask=False,
        sliding_window_size=window,
        sinks=sinks,
        window_kv_offsets=window_kv_offsets,
    )
    ref_out, _ = _ref_swa_extend(
        q,
        k,
        v,
        k_buf,
        v_buf,
        prefix_lens,
        extend_lens,
        kv_indices,
        sliding_window_size=window,
        is_causal=True,
        sm_scale=sm_scale,
        logit_cap=30.0,
        sinks=sinks,
        custom_mask_list=masks,
    )
    torch.testing.assert_close(out, ref_out, atol=2e-2, rtol=2e-2)


@pytest.mark.parametrize("skip_prefix_custom_mask", [True, False])
def test_extend_attention_swa_paged_and_window_offsets(skip_prefix_custom_mask):
    """Covers page_size=16, non-zero window_kv_offsets, and skip_prefix_custom_mask."""
    torch.manual_seed(3)
    hq, hkv, d = 8, 4, 128
    dtype = torch.bfloat16
    page_size = 16
    prefix_lens = [128, 64]
    extend_lens = [192, 96]
    window = 64
    total_ext = sum(extend_lens)
    total_pfx = sum(prefix_lens)
    pool_size = ((total_pfx + 64) // page_size) * page_size

    q = torch.randn(total_ext, hq, d, dtype=dtype, device="cuda") * 0.2
    k = torch.randn(total_ext, hkv, d, dtype=dtype, device="cuda") * 0.2
    v = torch.randn(total_ext, hkv, d, dtype=dtype, device="cuda") * 0.2
    k_buf = torch.randn(pool_size, hkv, d, dtype=dtype, device="cuda") * 0.2
    v_buf = torch.randn(pool_size, hkv, d, dtype=dtype, device="cuda") * 0.2

    qo_indptr = torch.tensor([0, 192, total_ext], dtype=torch.int32, device="cuda")
    kv_indptr = torch.tensor([0, 128, total_pfx], dtype=torch.int32, device="cuda")
    kv_indices = torch.randperm(pool_size, dtype=torch.int32, device="cuda")[:total_pfx]
    # Non-zero window_kv_offsets simulate prefixes trimmed to the window rail
    window_kv_offsets = torch.tensor([32, 16], dtype=torch.int32, device="cuda")
    offsets_list = [32, 16]

    masks_visible = []
    flat_masks = []
    mask_indptr = [0]
    for p, e, w_off in zip(prefix_lens, extend_lens, offsets_list):
        full_kv = w_off + p + e
        q_pos = w_off + p + torch.arange(e, device="cuda")[:, None]
        k_pos = torch.arange(full_kv, device="cuda")[None, :]
        # Prefix part is all-True when skip_prefix_custom_mask=True; extend part is causal
        if skip_prefix_custom_mask:
            m_full = q_pos >= k_pos
        else:
            m_full = (q_pos >= k_pos) & (
                (torch.rand((e, full_kv), device="cuda") > 0.35) | (q_pos == k_pos)
            )
        masks_visible.append(m_full[:, w_off:])
        flat_masks.append(m_full.reshape(-1))
        mask_indptr.append(mask_indptr[-1] + m_full.numel())
    custom_mask = torch.cat(flat_masks).to(torch.bool)
    mask_indptr_t = torch.tensor(mask_indptr, dtype=torch.int32, device="cuda")
    sm_scale = 1.0 / math.sqrt(d)

    out = torch.empty_like(q)
    extend_attention_fwd(
        q,
        k,
        v,
        out,
        k_buf,
        v_buf,
        qo_indptr,
        kv_indptr,
        kv_indices,
        custom_mask,
        True,
        mask_indptr_t,
        max(extend_lens),
        1.0,
        1.0,
        sm_scale=sm_scale,
        logit_cap=0.0,
        skip_prefix_custom_mask=skip_prefix_custom_mask,
        sliding_window_size=window,
        window_kv_offsets=window_kv_offsets,
        page_size=page_size,
    )
    ref_out, _ = _ref_swa_extend(
        q,
        k,
        v,
        k_buf,
        v_buf,
        prefix_lens,
        extend_lens,
        kv_indices,
        sliding_window_size=window,
        is_causal=True,
        sm_scale=sm_scale,
        custom_mask_list=masks_visible,
    )
    torch.testing.assert_close(out, ref_out, atol=2e-2, rtol=2e-2)


def test_extend_attention_swa_skip_flags_and_short_unified_kv():
    """Covers skip_prefix/skip_extend flags and unified SWA when min_k >= cur_seq_kv_len."""
    torch.manual_seed(4)
    hq, hkv, d = 8, 4, 128
    dtype = torch.bfloat16
    pfx, ext, window = 128, 192, 64
    q = torch.randn(ext, hq, d, dtype=dtype, device="cuda") * 0.2
    k = torch.randn(ext, hkv, d, dtype=dtype, device="cuda") * 0.2
    v = torch.randn(ext, hkv, d, dtype=dtype, device="cuda") * 0.2
    k_buf = torch.randn(pfx, hkv, d, dtype=dtype, device="cuda") * 0.2
    v_buf = torch.randn(pfx, hkv, d, dtype=dtype, device="cuda") * 0.2
    qo = torch.tensor([0, ext], dtype=torch.int32, device="cuda")
    kp = torch.tensor([0, pfx], dtype=torch.int32, device="cuda")
    ids = torch.arange(pfx, dtype=torch.int32, device="cuda")
    sm_scale = 1.0 / math.sqrt(d)

    # skip_extend=True: blocks with q0 >= window see zero prefix keys -> out=0, lse=-inf
    out_pfx = torch.empty_like(q)
    lse_pfx = torch.empty((ext, hq), dtype=torch.float32, device="cuda")
    extend_attention_fwd(
        q,
        k,
        v,
        out_pfx,
        k_buf,
        v_buf,
        qo,
        kp,
        ids,
        None,
        True,
        None,
        ext,
        1.0,
        1.0,
        sm_scale=sm_scale,
        sliding_window_size=window,
        lse_extend=lse_pfx,
        skip_extend=True,
    )
    assert torch.equal(out_pfx[window:], torch.zeros_like(out_pfx[window:]))
    assert torch.isneginf(lse_pfx[window:]).all()

    # Unified kernel degenerate short kv_len (prefix=0, kv_len=16 < q_len=192, W=32):
    # blocks with first_query >= 48 have min_k >= kv_len and must take 0 iterations cleanly.
    out_u = torch.empty_like(q)
    lse_u = torch.empty((ext, hq), dtype=torch.float32, device="cuda")
    extend_attention_fwd_unified(
        q,
        out_u,
        k_buf,
        v_buf,
        1.0,
        1.0,
        qo,
        torch.tensor([0, 16], dtype=torch.int32, device="cuda"),
        torch.arange(16, dtype=torch.int32, device="cuda"),
        torch.tensor([0], dtype=torch.int32, device="cuda"),
        ext,
        sm_scale=sm_scale,
        is_causal=True,
        sliding_window_size=32,
        window_start_pos=torch.tensor([0], dtype=torch.int32, device="cuda"),
        lse=lse_u,
    )
    assert torch.isneginf(lse_u[48:]).all()
    assert torch.isfinite(out_u[:16]).all()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
