# SPDX-License-Identifier: Apache-2.0
"""GLM LoopLM sparse MLA decode Triton kernel must match an FP32 reference."""

import sys

import pytest
import torch

from sglang.kernels.ops.attention.glm_loop_sparse_decode import (
    SparseDecodeWorkspace,
    sparse_mla_decode,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=45, stage="base-b-kernel-unit", runner_config="1-gpu-small")

DEVICE = "cuda"
D_V = 512
D_TAIL = 64
WIDTH = D_V + D_TAIL
NUM_SLOTS = 64
SM_SCALE = WIDTH**-0.5


def _reference_sparse_mla(
    q_full: torch.Tensor,
    kv_a: torch.Tensor,
    idx_a: torch.Tensor,
    kv_b: torch.Tensor | None,
    idx_b: torch.Tensor | None,
    sm_scale: float,
) -> torch.Tensor:
    q = q_full.float()

    def bank(kv: torch.Tensor, idx: torch.Tensor):
        valid = idx >= 0
        safe = idx.clamp_min(0).long()
        if kv.dim() == 3:
            kv = kv.reshape(kv.shape[0], -1)
        keys = kv[safe].float()
        scores = torch.einsum("rhd,rkd->rhk", q, keys) * sm_scale
        scores = scores.masked_fill(~valid[:, None, :], float("-inf"))
        return scores, keys[..., :D_V]

    scores_a, values_a = bank(kv_a, idx_a)
    if idx_b is not None:
        scores_b, values_b = bank(kv_a if kv_b is None else kv_b, idx_b)
        scores = torch.cat((scores_a, scores_b), dim=-1)
        values = torch.cat((values_a, values_b), dim=1)
    else:
        scores, values = scores_a, values_a

    row_max = scores.max(dim=-1, keepdim=True).values
    row_max = torch.where(torch.isfinite(row_max), row_max, torch.zeros_like(row_max))
    weights = torch.exp(scores - row_max)
    denom = weights.sum(dim=-1, keepdim=True)
    out = torch.einsum("rhk,rkv->rhv", weights, values)
    out = out / torch.where(denom > 0, denom, torch.ones_like(denom))
    return torch.where(denom > 0, out, torch.zeros_like(out))


def _make_inputs(
    *,
    rows: int,
    heads: int,
    topk_a: int,
    topk_b: int,
    reuse_kv: bool = False,
    kv_3d: bool = False,
    explicit_q_rope: bool = False,
    seed: int = 0,
) -> dict:
    g = torch.Generator(device=DEVICE).manual_seed(seed)
    q_full = torch.randn(
        rows, heads, WIDTH, dtype=torch.bfloat16, device=DEVICE, generator=g
    )
    if explicit_q_rope:
        q = q_full[..., :D_V]
        q_rope = q_full[..., D_V:]
    else:
        q = q_full
        q_rope = None

    kv_a = torch.randn(
        NUM_SLOTS, WIDTH, dtype=torch.bfloat16, device=DEVICE, generator=g
    )
    if kv_3d:
        kv_a = kv_a.unsqueeze(1)
    if topk_b:
        if reuse_kv:
            kv_b = None
        else:
            kv_b = torch.randn(
                NUM_SLOTS, WIDTH, dtype=torch.bfloat16, device=DEVICE, generator=g
            )
            if kv_3d:
                kv_b = kv_b.unsqueeze(1)
        idx_b = torch.randint(
            0, NUM_SLOTS, (rows, topk_b), dtype=torch.int32, device=DEVICE, generator=g
        )
        idx_b[:, ::3] = -1
        if rows > 1:
            idx_b[0] = -1
    else:
        kv_b = None
        idx_b = None

    idx_a = torch.randint(
        0, NUM_SLOTS, (rows, topk_a), dtype=torch.int32, device=DEVICE, generator=g
    )
    idx_a[:, ::7] = -1
    if rows > 1:
        idx_a[-1] = -1

    return {
        "q": q,
        "q_rope": q_rope,
        "q_full": q_full,
        "kv_a": kv_a,
        "idx_a": idx_a,
        "kv_b": kv_b,
        "idx_b": idx_b,
    }


def _run_and_compare(
    inputs: dict,
    *,
    heads: int,
    workspace: SparseDecodeWorkspace | None = None,
    valid_rows: torch.Tensor | None = None,
):
    out = sparse_mla_decode(
        q=inputs["q"],
        q_rope=inputs["q_rope"],
        num_heads=heads,
        kv_a=inputs["kv_a"],
        idx_a=inputs["idx_a"],
        kv_b=inputs["kv_b"],
        idx_b=inputs["idx_b"],
        sm_scale=SM_SCALE,
        d_v=D_V,
        workspace=workspace if workspace is not None else SparseDecodeWorkspace(),
        valid_rows=valid_rows,
    )
    ref = _reference_sparse_mla(
        inputs["q_full"],
        inputs["kv_a"],
        inputs["idx_a"],
        inputs["kv_b"],
        inputs["idx_b"],
        SM_SCALE,
    )
    if valid_rows is not None:
        keep = valid_rows.to(torch.bool)
        ref = torch.where(keep[:, None, None], ref, torch.zeros_like(ref))
        assert torch.equal(out[~keep], torch.zeros_like(out[~keep]))
    torch.testing.assert_close(out.float(), ref, atol=2e-2, rtol=2e-2)
    return out, ref


@pytest.mark.parametrize(
    "rows,heads,topk_a,topk_b,reuse_kv,kv_3d,explicit_q_rope",
    [
        pytest.param(2, 4, 64, 0, False, False, False, id="single-bank"),
        pytest.param(5, 24, 256, 64, False, False, False, id="head-mask-split"),
        pytest.param(3, 8, 128, 64, True, False, False, id="reuse-kv-bank-b"),
        pytest.param(17, 4, 128, 128, False, False, True, id="split-k-dual-bank"),
        pytest.param(4, 32, 128, 64, False, True, True, id="kv-3d-two-head-blocks"),
        pytest.param(1, 1, 64, 0, False, False, False, id="single-row-head"),
    ],
)
def test_sparse_mla_decode_matches_reference(
    rows: int,
    heads: int,
    topk_a: int,
    topk_b: int,
    reuse_kv: bool,
    kv_3d: bool,
    explicit_q_rope: bool,
) -> None:
    inputs = _make_inputs(
        rows=rows,
        heads=heads,
        topk_a=topk_a,
        topk_b=topk_b,
        reuse_kv=reuse_kv,
        kv_3d=kv_3d,
        explicit_q_rope=explicit_q_rope,
        seed=rows * 1000 + heads,
    )
    out, ref = _run_and_compare(inputs, heads=heads)
    assert out.shape == (rows, heads, D_V)
    assert out.dtype == torch.bfloat16
    if ref.norm() > 0:
        rel = (out.float() - ref).norm() / ref.norm()
        assert float(rel) < 1e-2


@pytest.mark.parametrize("valid_dtype", [torch.bool, torch.uint8])
def test_sparse_mla_decode_valid_rows_mask(valid_dtype: torch.dtype) -> None:
    rows, heads = 5, 8
    inputs = _make_inputs(rows=rows, heads=heads, topk_a=64, topk_b=64, seed=7)
    valid_rows = torch.tensor(
        [True, False, True, False, True], dtype=torch.bool, device=DEVICE
    ).to(valid_dtype)
    out, _ = _run_and_compare(inputs, heads=heads, valid_rows=valid_rows)
    assert torch.equal(
        out[~valid_rows.to(torch.bool)],
        torch.zeros_like(out[~valid_rows.to(torch.bool)]),
    )


def test_sparse_mla_decode_zero_rows() -> None:
    heads = 4
    q_full = torch.empty(0, heads, WIDTH, dtype=torch.bfloat16, device=DEVICE)
    kv = torch.randn(NUM_SLOTS, WIDTH, dtype=torch.bfloat16, device=DEVICE)
    idx = torch.empty(0, 64, dtype=torch.int32, device=DEVICE)
    out = sparse_mla_decode(
        q=q_full,
        num_heads=heads,
        kv_a=kv,
        idx_a=idx,
        kv_b=None,
        idx_b=None,
        sm_scale=SM_SCALE,
        d_v=D_V,
        workspace=SparseDecodeWorkspace(),
    )
    assert out.shape == (0, heads, D_V)
    assert out.dtype == torch.bfloat16


def test_workspace_reuses_and_grows_buffers() -> None:
    workspace = SparseDecodeWorkspace()
    lse, acc = workspace.take(entries=8, d_v=D_V, device=torch.device(DEVICE))
    assert lse.shape == (8,)
    assert acc.shape == (8 * D_V,)
    base_lse, base_acc = lse.data_ptr(), acc.data_ptr()

    lse_small, acc_small = workspace.take(
        entries=4, d_v=D_V, device=torch.device(DEVICE)
    )
    assert lse_small.data_ptr() == base_lse
    assert acc_small.data_ptr() == base_acc

    lse_big, _ = workspace.take(entries=32, d_v=D_V, device=torch.device(DEVICE))
    assert lse_big.shape == (32,)
    assert workspace.lse.numel() == 32
    assert lse_big.data_ptr() != base_lse


def test_sparse_mla_decode_reuses_workspace_across_shapes() -> None:
    workspace = SparseDecodeWorkspace()
    small = _make_inputs(rows=2, heads=4, topk_a=64, topk_b=0, seed=11)
    _run_and_compare(small, heads=4, workspace=workspace)
    small_entries = workspace.lse.numel()

    large = _make_inputs(rows=17, heads=4, topk_a=128, topk_b=128, seed=13)
    _run_and_compare(large, heads=4, workspace=workspace)
    assert workspace.lse.numel() > small_entries


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
