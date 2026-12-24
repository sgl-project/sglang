"""SM100/SM103 fused lm_head UMMA + block-level Top-K kernel and candidate_topk dispatch."""

from types import SimpleNamespace
from unittest import mock

import pytest
import torch
from torch import nn

from sglang.kernels.arch import current_arch
from sglang.kernels.ops.gemm.lmhead import (
    can_use_lmhead_umma_topk,
    lmhead_umma_topk,
)
from sglang.srt.speculative.dflash_candidate_topk import candidate_topk
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=45, stage="base-b-kernel-unit", runner_config="1-gpu-b200")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or not current_arch().is_sm(10),
    reason="CUDA SM100+ required",
)


@pytest.mark.parametrize("n", [1, 7, 16, 32, 56, 64, 96, 128])
@pytest.mark.parametrize("k", [1, 8, 16, 32])
def test_lmhead_umma_topk_matches_reference(n, k):
    torch.manual_seed(42 + n * 17 + k)
    v, hidden = 4096, 512
    x = torch.randn((n, hidden), dtype=torch.bfloat16, device="cuda") * 0.1
    w = torch.randn((v, hidden), dtype=torch.bfloat16, device="cuda") * 0.1
    assert can_use_lmhead_umma_topk(x, w, k)

    vals, ids = lmhead_umma_topk(x, w, k)
    ref_logits = (x.float() @ w.float().T).to(torch.bfloat16)
    ref_vals, ref_ids = torch.topk(ref_logits, k, dim=-1, largest=True, sorted=True)

    assert vals.shape == (n, k)
    assert vals.dtype == torch.bfloat16
    assert ids.shape == (n, k)
    assert ids.dtype == torch.int64
    # Values must be sorted non-increasing and match BF16 reference closely.
    if k > 1:
        assert bool((vals[:, :-1] >= vals[:, 1:]).all())
    torch.testing.assert_close(vals, ref_vals, rtol=1e-2, atol=2e-2)
    # Every returned id must be distinct within each row and reproduce its reported value.
    for row in range(n):
        assert ids[row].unique().numel() == k
    gathered = ref_logits.gather(-1, ids)
    torch.testing.assert_close(vals, gathered, rtol=1e-2, atol=2e-2)


def test_lmhead_umma_topk_padding_mask_and_deterministic_ties():
    """Rows >= num_org must be masked out and exact ties must prefer smaller vocab IDs."""
    v, hidden, k = 4096, 512, 16
    num_org = 1800
    x = torch.zeros((4, hidden), dtype=torch.bfloat16, device="cuda")
    x[:, 0] = 1.0
    w = torch.zeros((v, hidden), dtype=torch.bfloat16, device="cuda")
    # 64 tied rows inside [0, num_org) all scoring 2.0 -> smallest 16 IDs must win.
    w[100:164, 0] = 2.0
    # Padding tail rows >= num_org score 10.0 -> must be completely ignored.
    w[num_org:, 0] = 10.0

    vals, ids = lmhead_umma_topk(x, w, k, num_org=num_org)
    expected_ids = torch.arange(100, 100 + k, device="cuda", dtype=torch.int64)
    for row in range(4):
        assert torch.equal(ids[row], expected_ids)
        torch.testing.assert_close(
            vals[row],
            torch.full((k,), 2.0, dtype=torch.bfloat16, device="cuda"),
            rtol=0,
            atol=0,
        )


def test_lmhead_umma_topk_cuda_graph_capture():
    torch.manual_seed(7)
    n, v, hidden, k = 28, 4096, 512, 16
    x = torch.randn((n, hidden), dtype=torch.bfloat16, device="cuda") * 0.1
    w = torch.randn((v, hidden), dtype=torch.bfloat16, device="cuda") * 0.1
    ref_vals, ref_ids = lmhead_umma_topk(x, w, k, num_org=3900)

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        g_vals, g_ids = lmhead_umma_topk(x, w, k, num_org=3900)
    g.replay()
    torch.cuda.synchronize()
    assert torch.equal(g_ids, ref_ids)
    assert torch.equal(g_vals, ref_vals)


def test_can_use_lmhead_umma_topk_guards():
    x = torch.randn((8, 512), dtype=torch.bfloat16, device="cuda")
    w = torch.randn((1024, 512), dtype=torch.bfloat16, device="cuda")
    assert can_use_lmhead_umma_topk(x, w, 16)
    # Unsupported K
    assert not can_use_lmhead_umma_topk(x, w, 12)
    assert not can_use_lmhead_umma_topk(x, w, 128)
    # N out of bounds
    assert not can_use_lmhead_umma_topk(
        torch.empty((0, 512), dtype=torch.bfloat16, device="cuda"), w, 16
    )
    assert not can_use_lmhead_umma_topk(
        torch.randn((129, 512), dtype=torch.bfloat16, device="cuda"), w, 16
    )
    # Wrong dtype
    assert not can_use_lmhead_umma_topk(x.float(), w.float(), 16)
    # Non-contiguous weight
    assert not can_use_lmhead_umma_topk(x, w.T.contiguous().T, 16)
    # Unaligned hidden / vocab
    assert not can_use_lmhead_umma_topk(
        torch.randn((8, 96), dtype=torch.bfloat16, device="cuda"),
        torch.randn((1024, 96), dtype=torch.bfloat16, device="cuda"),
        16,
    )
    assert not can_use_lmhead_umma_topk(
        x, torch.randn((64, 512), dtype=torch.bfloat16, device="cuda"), 16
    )


def test_candidate_topk_uses_fused_path_and_preserves_partition_fallback():
    torch.manual_seed(11)
    v, num_org, hidden, k = 4096, 3900, 512, 16
    head = nn.Module()
    head.weight = nn.Parameter(
        torch.randn((v, hidden), dtype=torch.bfloat16, device="cuda") * 0.1,
        requires_grad=False,
    )
    head.quant_method = None
    head.tp_size = 1
    head.org_vocab_size = num_org
    x = torch.randn((14, hidden), dtype=torch.bfloat16, device="cuda") * 0.1

    called = {"count": 0}
    orig = lmhead_umma_topk

    def spy(*args, **kwargs):
        called["count"] += 1
        return orig(*args, **kwargs)

    with mock.patch(
        "sglang.srt.speculative.dflash_candidate_topk.lmhead_umma_topk",
        side_effect=spy,
    ):
        ids, vals, lse = candidate_topk(x, head, k, with_partition=False)
        assert called["count"] == 1
        assert lse is None
        assert ids.shape == (14, k) and ids.dtype == torch.int64
        assert bool((ids < num_org).all())
        assert vals.shape == (14, k) and vals.dtype == torch.bfloat16

        # with_partition=True must fall back to full logits + lilicorr_topk_lse
        ids_p, vals_p, lse_p = candidate_topk(x, head, k, with_partition=True)
        assert called["count"] == 1
        assert lse_p is not None and lse_p.shape == (14,)


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v", "-s"]))
