"""FP8 sparse MLA decode with trtllm-gen's FP8 P quantization.

The attention output must stay at trtllm-gen's error level against an FP64
softmax (it is not bitwise equal: accumulation order); the bulk KV gather must
be bitwise equal to the cp.async gather; the per-row merge + W_UV must be
bitwise equal to the cluster form, which must match torch.bmm on the merged
bf16 latent to within one bf16 ulp of the output's largest magnitude.
"""

from __future__ import annotations

import math
import sys

import pytest
import torch

from sglang.kernels.ops.attention.dsa.fp8_sparse_mla_decode import (
    fp8_sparse_mla_decode_splits,
    fp8_sparse_mla_merge,
    fp8_sparse_mla_merge_w_uv,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=90, stage="base-b-kernel-unit", runner_config="4-gpu-b200")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] != 10,
    reason="requires CUDA SM100 or SM103",
)

FP8 = torch.float8_e4m3fn
# SLOTS fill 64-token pages; COLS = top-k 2048 padded to the trtllm-gen tile.
D, V, SLOTS, COLS = 512, 256, 299_968, 2052
BMM1 = 0.0625
LOG2E = 1.0 / math.log(2.0)


def _tokens(rows: int, heads: int) -> int:
    return 256 if rows >= (4 if heads == 8 else 10) else 128


def _inputs(
    rows: int, heads: int, *, valid: int = COLS - 1, holes: bool = False, seed: int = 1
):
    g = torch.Generator(device="cpu").manual_seed(seed)
    kv = (torch.randn(SLOTS, D, generator=g) * 0.5).clamp(-448, 448).to(FP8).cuda()
    q = (torch.randn(rows, heads, D, generator=g) * 0.5).clamp(-448, 448).to(FP8).cuda()
    base = torch.randperm(SLOTS, generator=g)[: 2 * COLS]
    tab = torch.stack(
        [
            base[torch.randperm(2 * COLS, generator=g)[:COLS]].sort().values
            for _ in range(rows)
        ]
    ).to(torch.int32)
    tab[:, valid:] = -1
    if holes:
        tab[0, 7] = -1
        tab[0, 900:910] = -1
        if rows > 2:
            tab[2, :] = -1
    lens = torch.full((rows,), valid, dtype=torch.int32)
    return q, kv, tab.cuda().contiguous(), lens.cuda()


def _splits(q, kv, tab, lens, *, bulk: bool):
    rows, heads = q.shape[0], q.shape[1]
    tokens = _tokens(rows, heads)
    splits = -(-COLS // tokens)
    partial = torch.empty(rows * splits * heads * D, dtype=torch.float32, device="cuda")
    stats = torch.empty(rows * splits * heads * 2, dtype=torch.float32, device="cuda")
    fp8_sparse_mla_decode_splits(
        q.view(torch.uint8).view(rows, heads * D),
        kv.view(torch.uint8).view(-1),
        tab,
        lens,
        partial,
        stats,
        scale_log2=BMM1 * LOG2E,
        tokens_per_split=tokens,
        bulk_kv_gather=bulk,
    )
    return partial, stats, splits


def _latent(q, kv, tab, lens, *, bulk: bool = False) -> torch.Tensor:
    rows, heads = q.shape[0], q.shape[1]
    partial, stats, splits = _splits(q, kv, tab, lens, bulk=bulk)
    out = torch.empty(rows, heads * D, dtype=torch.bfloat16, device="cuda")
    fp8_sparse_mla_merge(partial, stats, out, splits=splits, scale_log2=BMM1 * LOG2E)
    return out.view(rows, heads, D)


def _trtllm_gen(q, kv, tab, lens) -> torch.Tensor:
    import flashinfer.decode

    rows, heads = q.shape[0], q.shape[1]
    out = flashinfer.decode.trtllm_batch_decode_with_kv_cache_mla(
        query=q.view(rows, 1, heads, D),
        kv_cache=kv.view(-1, 1, 64, D),
        workspace_buffer=torch.zeros(256 << 20, dtype=torch.uint8, device="cuda"),
        qk_nope_head_dim=256,
        kv_lora_rank=D,
        qk_rope_head_dim=0,
        block_tables=tab.unsqueeze(1),
        seq_lens=torch.full((rows,), SLOTS, dtype=torch.int32, device="cuda"),
        max_seq_len=SLOTS,
        sparse_mla_top_k=COLS,
        bmm1_scale=BMM1,
        backend="trtllm-gen",
        sparse_mla_top_k_lens=lens,
        multi_ctas_kv_counter_buffer=torch.zeros(
            1 << 20, dtype=torch.uint8, device="cuda"
        ),
    )
    return out.view(rows, heads, D)


def _fp64(q, kv, tab, lens) -> torch.Tensor:
    out = torch.zeros(q.shape, dtype=torch.float64, device="cuda")
    for r in range(q.shape[0]):
        idx = tab[r, : int(lens[r])].long()
        k = kv[idx].double()
        out[r] = torch.softmax(q[r].double() @ k.T * BMM1, dim=-1) @ k
    return out


@pytest.mark.parametrize("heads", [8, 16])
@pytest.mark.parametrize("rows", [1, 6, 12, 30])
def test_error_level_matches_trtllm_gen(rows: int, heads: int):
    q, kv, tab, lens = _inputs(rows, heads)
    ref = _fp64(q, kv, tab, lens)
    err_trt = (_trtllm_gen(q, kv, tab, lens).double() - ref).abs()
    err = (_latent(q, kv, tab, lens).double() - ref).abs()
    assert err.mean() <= 1.1 * err_trt.mean(), (
        err.mean().item(),
        err_trt.mean().item(),
    )
    assert err.max() <= 2.0 * err_trt.max(), (err.max().item(), err_trt.max().item())


@pytest.mark.parametrize("heads", [8, 16])
@pytest.mark.parametrize("rows", [1, 6, 12])
def test_bulk_kv_gather_is_bitwise(rows: int, heads: int):
    q, kv, tab, lens = _inputs(rows, heads, valid=COLS - 2, holes=True)
    p0, s0, _ = _splits(q, kv, tab, lens, bulk=False)
    p1, s1, _ = _splits(q, kv, tab, lens, bulk=True)
    assert torch.equal(p0.view(torch.int32), p1.view(torch.int32))
    assert torch.equal(s0.view(torch.int32), s1.view(torch.int32))


@pytest.mark.parametrize("d_contiguous", [False, True])
@pytest.mark.parametrize("heads", [8, 16])
@pytest.mark.parametrize("rows", [1, 6, 16, 30])
def test_merge_w_uv(rows: int, heads: int, d_contiguous: bool):
    q, kv, tab, lens = _inputs(rows, heads, holes=True)
    g = torch.Generator(device="cuda").manual_seed(77)
    w = (torch.randn(heads, D, V, device="cuda", generator=g) * 0.03).to(torch.bfloat16)
    if d_contiguous:
        w = w.transpose(1, 2).contiguous().transpose(1, 2)
    partial, stats, splits = _splits(q, kv, tab, lens, bulk=False)
    outs = []
    for per_row in (False, True):
        out = torch.empty(rows, heads * V, dtype=torch.bfloat16, device="cuda")
        fp8_sparse_mla_merge_w_uv(
            partial,
            stats,
            w,
            out,
            splits=splits,
            scale_log2=BMM1 * LOG2E,
            per_row=per_row,
        )
        outs.append(out)
    assert torch.equal(outs[0], outs[1])
    ref = (
        torch.bmm(_latent(q, kv, tab, lens).transpose(0, 1), w)
        .transpose(0, 1)
        .reshape(rows, -1)
    )
    # The fused W_UV product sums in another order than torch.bmm, so an output whose
    # sum cancels (small next to its terms) can be off by more than an ulp of its own
    # size. Bound the error by the output's scale instead: the Q2 bar the kernel was
    # accepted on, max |diff| <= 2^-7 (one bf16 ulp) of max |ref|.
    err = (outs[0].float() - ref.float()).abs().max() / ref.float().abs().max()
    assert err.item() <= 2**-7, err.item()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
