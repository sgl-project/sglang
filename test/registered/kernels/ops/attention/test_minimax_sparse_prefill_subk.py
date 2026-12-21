"""The gfx942 / gfx950 SUB_K-tiled sparse prefill must attend exactly as the untiled kernel does."""

import sys

import pytest
import torch
from triton.runtime.autotuner import Autotuner

from sglang.kernels.ops.attention.minimax_sparse.prefill import topk_sparse
from sglang.srt.utils import is_gfx942_supported, is_gfx95_supported
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=30, suite="base-b-test-1-gpu-small-amd")

DEVICE = "cuda"
BLOCK = 128
TOPK = 8

pytestmark = pytest.mark.skipif(
    not (is_gfx942_supported() or is_gfx95_supported()),
    reason="SUB_K tiling is gfx942 / gfx950 only",
)


def _fp8_kv_dtype():
    return torch.float8_e4m3fnuz if is_gfx942_supported() else torch.float8_e4m3fn


def _inputs(seq_lens=(513, 1300), prefix_lens=(0, 257), num_q_heads=16, head_dim=128):
    q_lens = [s - p for s, p in zip(seq_lens, prefix_lens)]
    max_kv = max(seq_lens)
    batch = len(seq_lens)
    q = torch.randn(
        sum(q_lens), num_q_heads, head_dim, dtype=torch.bfloat16, device=DEVICE
    )
    k = torch.randn(batch * max_kv, 1, head_dim, dtype=torch.bfloat16, device=DEVICE)
    v = torch.randn(batch * max_kv, 1, head_dim, dtype=torch.bfloat16, device=DEVICE)
    r2t = torch.stack(
        [torch.randperm(max_kv, device=DEVICE) + i * max_kv for i in range(batch)]
    ).to(torch.int32)
    cu = torch.zeros(batch + 1, dtype=torch.int32, device=DEVICE)
    cu[1:] = torch.tensor(q_lens, device=DEVICE).cumsum(0)
    tidx = torch.full((1, sum(q_lens), TOPK), -1, dtype=torch.int32, device=DEVICE)
    row = 0
    for p, ql in zip(prefix_lens, q_lens):
        for j in range(ql):
            nb = (p + j) // BLOCK + 1
            sel = torch.randperm(nb, device=DEVICE)[: min(TOPK, nb)].sort().values
            tidx[0, row, : sel.numel()] = sel.to(torch.int32)
            row += 1
    meta = dict(
        req_to_token=r2t,
        slot_ids=torch.arange(batch, dtype=torch.int64, device=DEVICE),
        topk_idx=tidx,
        block_size_q=1,
        block_size_k=BLOCK,
        cu_seqlens=cu,
        seq_lens=torch.tensor(seq_lens, dtype=torch.int32, device=DEVICE),
        prefix_lens=torch.tensor(prefix_lens, dtype=torch.int32, device=DEVICE),
        max_seqlen_q=max(q_lens),
    )
    return q, k, v, meta


def _reference(q, k, v, meta):
    """fp32 softmax over each query's selected, causally visible tokens."""
    out = torch.empty(q.shape, dtype=torch.float32, device=DEVICE)
    r2t, tidx = meta["req_to_token"], meta["topk_idx"][0]
    cu = meta["cu_seqlens"].tolist()
    for b, prefix in enumerate(meta["prefix_lens"].tolist()):
        for j in range(cu[b + 1] - cu[b]):
            row = cu[b] + j
            blocks = tidx[row][tidx[row] >= 0].long()
            toks = (
                blocks[:, None] * BLOCK + torch.arange(BLOCK, device=DEVICE)
            ).flatten()
            slots = r2t[b, toks[toks <= prefix + j]].long()
            kk, vv = k[slots, 0].float(), v[slots, 0].float()
            scores = q[row].float() @ kk.T * q.shape[-1] ** -0.5
            out[row] = torch.softmax(scores, dim=-1) @ vv
    return out


def _run(q, k, v, meta):
    return topk_sparse.flash_prefill_with_gqa_share_sparse(
        q=q, k_cache=k, v_cache=v, sink=None, **meta
    )


@pytest.mark.parametrize("fp8_kv", [False, True])
def test_subk_tiled_prefill_matches_untiled(monkeypatch, fp8_kv):
    assert topk_sparse._sparse_subk(BLOCK) == 64
    torch.manual_seed(0)
    q, k, v, meta = _inputs()
    if fp8_kv:
        k, v = k.to(_fp8_kv_dtype()), v.to(_fp8_kv_dtype())
    tiled = _run(q, k, v, meta)
    monkeypatch.setattr(topk_sparse, "_sparse_subk", lambda block_size_k: 0)
    untiled = _run(q, k, v, meta)
    torch.testing.assert_close(tiled.float(), untiled.float(), atol=2e-2, rtol=2e-2)
    # SUB_K is not in the autotune key, so both runs share one config; check it too.
    ref = _reference(q, k, v, meta)
    torch.testing.assert_close(tiled.float(), ref, atol=2e-2, rtol=2e-2)


def _autotuner():
    fn = topk_sparse._gqa_share_sparse_fwd_kernel
    while not isinstance(fn, Autotuner):
        fn = fn.fn
    return fn


_MFMA_CONFIGS = [c for c in _autotuner().configs if "matrix_instr_nonkdim" in c.kwargs]


def test_mfma_configs_are_enabled():
    assert {c.num_warps for c in _MFMA_CONFIGS} == {1, 2}


@pytest.mark.parametrize("fp8_kv", [False, True])
@pytest.mark.parametrize(
    "config", _MFMA_CONFIGS, ids=lambda c: f"mfma16-kpack2-w{c.num_warps}"
)
def test_each_mfma_config_matches_reference(monkeypatch, config, fp8_kv):
    # A single-config list makes the autotuner launch it without benchmarking, so
    # every MFMA config is checked whichever one would win the tuning.
    tuner = _autotuner()
    monkeypatch.setattr(tuner, "configs", [config])
    monkeypatch.setattr(tuner, "cache", {})
    torch.manual_seed(0)
    q, k, v, meta = _inputs()
    if fp8_kv:
        k, v = k.to(_fp8_kv_dtype()), v.to(_fp8_kv_dtype())
    out = _run(q, k, v, meta)
    torch.testing.assert_close(
        out.float(), _reference(q, k, v, meta), atol=2e-2, rtol=2e-2
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
