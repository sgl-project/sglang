"""Static, CPU reference, and live CUDA parity tests for DFlash2 fused unpacked TP candidate merge."""

import ast
import math
import random
import sys
from pathlib import Path

import pytest

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")

try:
    import torch

    _HAS_CUDA = torch.cuda.is_available()
except ImportError:
    torch = None
    _HAS_CUDA = False

REPO_ROOT = Path(__file__).resolve().parents[5]
CANDIDATES = REPO_ROOT / "python/sglang/kernels/ops/speculative/dflash_candidates.py"
DFLASH_MODEL = REPO_ROOT / "python/sglang/srt/models/dflash.py"
DFLASH_TOPK = REPO_ROOT / "python/sglang/srt/speculative/dflash_candidate_topk.py"


def _ref_merge_unpacked_row(vals, ids, k, multiplier=1.0, softcap=None):
    """Pure-Python reference matching _merge_unpacked_kernel NaN/tie-breaking and transforms."""
    active = [True] * len(vals)
    out_ids = []
    out_vals = []
    for _ in range(k):
        nan_positions = [
            idx for idx, (v, ok) in enumerate(zip(vals, active)) if ok and math.isnan(v)
        ]
        if nan_positions:
            best_pos = nan_positions[0]
            best_val = float("nan")
        else:
            best_val = max(v for v, ok in zip(vals, active) if ok)
            best_pos = next(
                idx
                for idx, (v, ok) in enumerate(zip(vals, active))
                if ok and v == best_val
            )
        active[best_pos] = False
        x = best_val * multiplier if multiplier != 1.0 else best_val
        if softcap is not None:
            x = math.tanh(x / softcap) * softcap
        out_ids.append(ids[best_pos])
        out_vals.append(x)
    return out_ids, out_vals


def test_dflash_unpacked_merge_reference_ties_neg_inf_and_nan():
    rng = random.Random(2026)
    vals = [rng.uniform(-5.0, 5.0) for _ in range(32)]
    vals[2] = vals[9] = 10.0
    vals[4] = vals[11] = float("-inf")
    ids = [100 + i for i in range(32)]

    out_ids, out_vals = _ref_merge_unpacked_row(
        vals, ids, k=8, multiplier=0.17677669529663687, softcap=20.0
    )
    assert out_ids[:2] == [102, 109]
    assert len(set(out_ids)) == 8
    assert all(out_vals[i] >= out_vals[i + 1] for i in range(7))

    # All -inf row still selects distinct columns in ascending index order.
    inf_ids, _ = _ref_merge_unpacked_row([float("-inf")] * 8, list(range(8)), k=4)
    assert inf_ids == [0, 1, 2, 3]

    # NaN entries select their real column IDs in ascending index order without fabricating 0.
    nan_vals = [1.0, float("nan"), 3.0, float("nan"), 2.0, -1.0]
    nan_ids = [50, 51, 52, 53, 54, 55]
    got_ids, got_vals = _ref_merge_unpacked_row(nan_vals, nan_ids, k=4)
    assert got_ids == [51, 53, 52, 54]
    assert math.isnan(got_vals[0]) and math.isnan(got_vals[1])
    assert got_vals[2:] == [3.0, 2.0]

    # int32 global IDs (from _fused_candidate_all_gather) and int64 IDs (NCCL) match.
    i32_ids = [(1 << 18) + i * 7 for i in range(32)]
    out_i32, vals_i32 = _ref_merge_unpacked_row(vals, i32_ids, k=8)
    out_i64, vals_i64 = _ref_merge_unpacked_row(vals, [int(x) for x in i32_ids], k=8)
    assert out_i32 == out_i64 and vals_i32 == vals_i64
    assert all(0 <= x < (1 << 31) for x in out_i32)


def test_dflash_unpacked_merge_kernel_and_wiring_present():
    c_src = CANDIDATES.read_text(encoding="utf-8")
    ast.parse(c_src)
    assert "def _merge_unpacked_kernel(" in c_src
    assert "def merge_unpacked_candidates(" in c_src
    assert "APPLY_MULT: tl.constexpr" in c_src
    assert "SOFTCAP: tl.constexpr" in c_src
    assert "is_nan = active & (v != v)" in c_src
    assert "if rows == 0:" in c_src
    assert "if gathered_ids.shape != gathered_vals.shape:" in c_src
    assert ".to(tl.int64)" in c_src

    m_src = DFLASH_MODEL.read_text(encoding="utf-8")
    ast.parse(m_src)
    assert "unpacked_unary_transform" in m_src
    assert "UNPACKED_MERGE_MAX_COLS" in m_src

    t_src = DFLASH_TOPK.read_text(encoding="utf-8")
    ast.parse(t_src)
    assert "UNPACKED_MERGE_MAX_COLS = 512" in t_src
    assert "and k <= 32" in t_src
    assert "unpacked_unary_transform" in t_src
    assert "merge_unpacked_candidates" in t_src
    assert "_fused_candidate_all_gather(" in t_src
    assert "radix_topk(logits, k)" in t_src
    assert "sglang.srt.models" not in t_src


@pytest.mark.skipif(not _HAS_CUDA, reason="Requires CUDA GPU")
def test_cuda_dflash_merge_unpacked_parity():
    from sglang.kernels.ops.speculative.dflash_candidates import (
        merge_unpacked_candidates,
    )

    dev = torch.device("cuda:0")
    tp, v_local = 8, 25256
    mult, softcap = 0.17677669529663687, 20.0

    # Empty batch guard.
    empty_ids, empty_vals = merge_unpacked_candidates(
        torch.empty((0, tp * 16), device=dev, dtype=torch.float32),
        torch.empty((0, tp * 16), device=dev, dtype=torch.int64),
        16,
    )
    assert empty_ids.shape == (0, 16) and empty_vals.shape == (0, 16)

    # Edge cases: ties, all -inf, and NaN rows must preserve real distinct column IDs.
    edge_vals = torch.tensor(
        [
            [5.0, 1.0, 5.0, 3.0, 5.0, 0.0, 2.0, 4.0],
            [float("-inf")] * 8,
            [1.0, float("nan"), 3.0, float("nan"), 2.0, -1.0, 0.0, 0.5],
        ],
        device=dev,
        dtype=torch.float32,
    )
    edge_ids = (
        torch.arange(100, 108, device=dev, dtype=torch.int64).expand(3, -1).contiguous()
    )
    got_edge_ids, got_edge_vals = merge_unpacked_candidates(edge_vals, edge_ids, 4)
    assert got_edge_ids[0].tolist() == [100, 102, 104, 107]
    assert got_edge_ids[1].tolist() == [100, 101, 102, 103]
    assert got_edge_ids[2].tolist() == [101, 103, 102, 104]
    assert torch.isnan(got_edge_vals[2, :2]).all()
    assert got_edge_vals[2, 2:].tolist() == [3.0, 2.0]

    for k in (8, 16):
        for n in (7, 28, 112, 224):
            torch.manual_seed(9000 + k + n)
            g_vals = torch.randn((n, tp * k), device=dev, dtype=torch.float32) * 5.0
            g_ids = (
                (
                    torch.randint(0, v_local, (n, tp, k), device=dev, dtype=torch.int64)
                    + (torch.arange(tp, device=dev, dtype=torch.int64) * v_local).view(
                        1, tp, 1
                    )
                )
                .reshape(n, tp * k)
                .contiguous()
            )

            tv, sel = torch.topk(g_vals, k, dim=-1)
            ref_ids = torch.gather(g_ids, -1, sel).long()
            ref_vals_raw = tv.float()
            ref_vals_xform = torch.tanh((ref_vals_raw * mult) / softcap) * softcap

            ids_raw, vals_raw = merge_unpacked_candidates(g_vals, g_ids, k)
            assert torch.equal(ids_raw, ref_ids)
            assert float((vals_raw - ref_vals_raw).abs().max().item()) <= 1e-6

            ids_xf, vals_xf = merge_unpacked_candidates(
                g_vals, g_ids.to(torch.int32), k, multiplier=mult, softcap=softcap
            )
            assert torch.equal(ids_xf, ref_ids)
            assert float((vals_xf - ref_vals_xform).abs().max().item()) <= 1e-5


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
