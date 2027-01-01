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

register_cuda_ci(est_time=45, stage="base-b-kernel-unit", runner_config="4-gpu-b200")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or not (current_arch().is_sm(10, 0) or current_arch().is_sm(10, 3)),
    reason="CUDA SM100+ required",
)


@pytest.mark.parametrize(
    "n,k",
    [(1, 1), (7, 8), (16, 16), (64, 32), (65, 1), (96, 8), (127, 16), (128, 64)],
)
def test_lmhead_umma_topk_matches_reference(n, k):
    torch.manual_seed(42 + n * 17 + k)
    v, hidden = (151936 if k == 64 else 4096), 512
    x = torch.randn((n, hidden), dtype=torch.bfloat16, device="cuda") * 0.1
    w = torch.randn((v, hidden), dtype=torch.bfloat16, device="cuda") * 0.1
    assert can_use_lmhead_umma_topk(x, w, k)

    vals, ids = lmhead_umma_topk(x, w, k)
    ref_logits = (x.float() @ w.float().T).to(torch.bfloat16)
    ref_vals = ref_logits.topk(k, dim=-1).values

    assert (vals[:, :-1] >= vals[:, 1:]).all()
    torch.testing.assert_close(vals, ref_vals, rtol=1e-2, atol=2e-2)
    assert (ids.sort(dim=-1).values.diff(dim=-1) > 0).all()
    gathered = ref_logits.gather(-1, ids)
    torch.testing.assert_close(vals, gathered, rtol=1e-2, atol=2e-2)


def test_lmhead_umma_topk_padding_mask_and_deterministic_ties():
    v, hidden, k = 4096, 512, 16
    num_org = 1800
    x = torch.zeros((4, hidden), dtype=torch.bfloat16, device="cuda")
    x[:, 0] = 1.0
    x[0, 0] = torch.nan
    w = torch.zeros((v, hidden), dtype=torch.bfloat16, device="cuda")
    w[100:164, 0] = 2.0
    w[num_org:, 0] = 10.0  # Padding would otherwise win every slot.

    vals, ids = lmhead_umma_topk(x, w, k, num_org=num_org)
    expected_ids = torch.arange(100, 100 + k, device="cuda")
    assert torch.equal(ids[1:], expected_ids.expand(3, k))
    assert torch.equal(vals[1:], x.new_full((3, k), 2.0))
    assert vals[0].isnan().all()
    assert torch.equal(ids[0], torch.arange(k, device="cuda"))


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
    for k in (12, 128):
        assert not can_use_lmhead_umma_topk(x, w, k)
    for n in (0, 129):
        assert not can_use_lmhead_umma_topk(x.new_empty(n, 512), w, 16)
    assert not can_use_lmhead_umma_topk(x.float(), w.float(), 16)
    assert not can_use_lmhead_umma_topk(x, w.T.contiguous().T, 16)
    assert not can_use_lmhead_umma_topk(x.new_empty(8, 96), w.new_empty(1024, 96), 16)
    assert not can_use_lmhead_umma_topk(x, w[:64], 16)


def test_candidate_topk_uses_fused_path_and_preserves_partition_fallback():
    torch.manual_seed(11)
    v, num_org, hidden, k = 131136, 131072, 4096, 16
    head = nn.Module()
    head.weight = nn.Parameter(
        torch.empty((v, hidden), dtype=torch.bfloat16, device="cuda").normal_(0, 0.1),
        requires_grad=False,
    )
    head.quant_method = None
    head.tp_size = 1
    head.org_vocab_size = num_org
    x = torch.randn((28, hidden), dtype=torch.bfloat16, device="cuda") * 0.1

    with mock.patch(
        "sglang.srt.speculative.dflash_candidate_topk.lmhead_umma_topk",
        wraps=lmhead_umma_topk,
    ) as fused:
        ids, vals, lse = candidate_topk(x, head, k, with_partition=False)
        fused.assert_called_once()
        assert lse is None
        assert ids.shape == (28, k) and ids.dtype == torch.int64
        assert (ids < num_org).all()
        assert vals.shape == (28, k) and vals.dtype == torch.bfloat16

        fused.reset_mock()
        candidate_topk(x[:8], head, k)
        candidate_topk(x, head, 64)
        ids_p, vals_p, lse_p = candidate_topk(x, head, k, with_partition=True)
        fused.assert_not_called()

    logits = (x @ head.weight.T).float()
    logits[:, num_org:] = -torch.inf
    scores = logits.topk(k, dim=-1).values
    torch.testing.assert_close(
        vals_p.float().sort(descending=True).values, scores, rtol=1e-2, atol=2e-2
    )
    torch.testing.assert_close(
        vals_p.float(), logits.gather(1, ids_p), rtol=1e-2, atol=2e-2
    )
    torch.testing.assert_close(lse_p, logits.logsumexp(dim=-1), rtol=1e-4, atol=1e-4)


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v", "-s"]))
