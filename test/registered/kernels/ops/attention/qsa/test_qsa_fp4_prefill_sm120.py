"""Tests for SM120 in-place FP4-pool QSA sparse prefill attention."""

from __future__ import annotations

import sys

import pytest
import torch

from sglang.kernels.ops.attention.qsa_fp4_prefill_sm120 import (
    QsaFp4PrefillSM120Scratch,
    can_use_qsa_fp4_prefill_sm120,
    is_qsa_fp4_prefill_sm120_available,
    qsa_fp4_prefill_sm120,
)
from sglang.kernels.ops.quantization.fp4_compressed_kv import (
    dequantize_compressed_kv_fp4,
    store_compressed_kv_fp4_pair,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(
    est_time=60,
    stage="base-b-kernel-unit",
    runner_config="1-gpu-small",
)

pytestmark = pytest.mark.skipif(
    not is_qsa_fp4_prefill_sm120_available(),
    reason="Requires SM120/SM121 CUDA GPU",
)

SCALE = 256**-0.5
TOPK = 2051


def _make_fp4_pool(num_slots: int, seed: int = 0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    kp = (
        torch.randn(num_slots, 2, 256, dtype=torch.bfloat16, device="cuda", generator=g)
        * 0.7
    )
    vp = (
        torch.randn(num_slots, 2, 256, dtype=torch.bfloat16, device="cuda", generator=g)
        * 0.7
    )
    kc = torch.zeros(num_slots, 2, 128, dtype=torch.uint8, device="cuda")
    vc = torch.zeros_like(kc)
    ks = torch.zeros(num_slots, 2, 16, dtype=torch.uint8, device="cuda")
    vs = torch.zeros_like(ks)
    store_compressed_kv_fp4_pair(
        kp, vp, torch.arange(num_slots, device="cuda"), kc, ks, vc, vs
    )
    kdq = dequantize_compressed_kv_fp4(kc, ks, torch.bfloat16).contiguous()
    vdq = dequantize_compressed_kv_fp4(vc, vs, torch.bfloat16).contiguous()
    return kc, ks, vc, vs, kdq, vdq


def _fp32_reference(q, kdq, vdq, idx, cu_q, kv_lens, r2t, req_idx, scale):
    out = torch.zeros_like(q, dtype=torch.float32)
    for b in range(kv_lens.shape[0]):
        q0, q1 = int(cu_q[b]), int(cu_q[b + 1])
        q_len = q1 - q0
        kv_len = int(kv_lens[b])
        r2t_row = r2t[int(req_idx[b])]
        for j in range(q_len):
            row = q0 + j
            pos_max = kv_len - q_len + j
            sel = idx[row]
            sel = sel[(sel >= 0) & (sel <= pos_max)]
            if sel.numel() == 0:
                continue
            sl = r2t_row[sel.long()].long()
            for h in range(2):
                qh = q[row, 8 * h : 8 * h + 8].float()
                kk = kdq[sl, h].float()
                vv = vdq[sl, h].float()
                out[row, 8 * h : 8 * h + 8] = (
                    torch.softmax(scale * (qh @ kk.T), dim=-1) @ vv
                )
    return out


@pytest.mark.parametrize(
    "q_lens,kv_lens_list,mode,nsplit,zero_row",
    [
        ([1, 2, 3, 5], [1, 2, 3, 5], "local", 1, False),
        ([1, 7, 9, 17, 65], [3, 13, 257, 1029, 2500], "local", 1, True),
        ([7, 19, 33], [1029, 2055, 4101], "local", 2, False),
        ([16, 24], [4096, 4099], "local", 8, False),
        ([9], [100], "local", 16, False),
        ([9], [4096], "local", 16, False),
        ([1, 5, 16], [1, 17, 255], "local", None, False),
        ([32, 32], [4096, 4096], "random", 1, False),
        ([32], [4096], "random", 4, False),
    ],
)
@pytest.mark.parametrize("use_fp8_pv", [False, True])
def test_qsa_fp4_prefill_sm120_parity(
    q_lens, kv_lens_list, mode, nsplit, zero_row, use_fp8_pv
):
    torch.manual_seed(42)
    B = len(q_lens)
    T = sum(q_lens)
    max_k = max(kv_lens_list)
    S = sum(kv_lens_list) + 64
    kc, ks, vc, vs, kdq, vdq = _make_fp4_pool(S, seed=100 + T)
    q = torch.randn(T, 16, 256, dtype=torch.bfloat16, device="cuda") * 0.7
    cu_q = torch.tensor(
        [0] + list(torch.tensor(q_lens).cumsum(0).tolist()),
        dtype=torch.int32,
        device="cuda",
    )
    kv_lens = torch.tensor(kv_lens_list, dtype=torch.int32, device="cuda")
    r2t = torch.zeros(B + 2, max_k + 8, dtype=torch.int32, device="cuda")
    perm = torch.randperm(S, device="cuda", dtype=torch.int32)
    off = 0
    for b, kl in enumerate(kv_lens_list):
        r2t[b + 1, :kl] = perm[off : off + kl]
        off += kl
    req_idx = torch.arange(1, B + 1, dtype=torch.int32, device="cuda")
    idx = torch.full((T, TOPK), -1, dtype=torch.int32, device="cuda")
    for b in range(B):
        q0, ql, kl = int(cu_q[b]), q_lens[b], kv_lens_list[b]
        for j in range(ql):
            row = q0 + j
            if zero_row and (j == 0 or j == ql - 1):
                continue
            vis = kl - ql + j + 1
            if mode == "local":
                n_blks = min(vis // 4, 512)
                if n_blks > 0:
                    start_b = max(0, (vis // 4) - n_blks)
                    blks = torch.arange(
                        start_b, start_b + n_blks, device="cuda", dtype=torch.int32
                    )
                    toks = (
                        blks[:, None] * 4
                        + torch.arange(4, device="cuda", dtype=torch.int32)[None, :]
                    ).reshape(-1)
                    idx[row, : toks.numel()] = toks
                tail_start = (vis // 4) * 4
                for t in range(vis - tail_start):
                    if n_blks * 4 + t < TOPK:
                        idx[row, n_blks * 4 + t] = tail_start + t
            else:
                k_take = min(vis, 256)
                idx[row, :k_take] = torch.randperm(
                    vis, device="cuda", dtype=torch.int32
                )[:k_take]

    assert can_use_qsa_fp4_prefill_sm120(
        q, kc, ks, vc, vs, idx, r2t, q_lens, kv_lens_list
    )
    scratch = QsaFp4PrefillSM120Scratch(torch.device("cuda"))
    out = qsa_fp4_prefill_sm120(
        q=q,
        k_codes=kc,
        k_scales=ks,
        v_codes=vc,
        v_scales=vs,
        topk_indices=idx,
        cu_seqlens_q=cu_q,
        kv_lens=kv_lens,
        req_to_token=r2t,
        req_indices=req_idx,
        q_lens=q_lens,
        kv_lens_cpu=kv_lens_list,
        scale=SCALE,
        scratch=scratch,
        use_fp8_pv=use_fp8_pv,
        nsplit=nsplit,
    )
    torch.cuda.synchronize()
    assert torch.isfinite(out).all()
    assert (scratch.bitmap == 0).all()

    ref = _fp32_reference(q, kdq, vdq, idx, cu_q, kv_lens, r2t, req_idx, SCALE)
    rel = (out.float() - ref).norm().item() / max(ref.norm().item(), 1e-6)
    tol = 0.045 if (use_fp8_pv and mode != "random") else 0.008
    assert rel < tol, f"rel={rel:.4f} >= {tol}"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
