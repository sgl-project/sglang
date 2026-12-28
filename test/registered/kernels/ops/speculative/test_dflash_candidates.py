"""DFlash2's candidate kernels: per-rank top-k and the merge after the all-gather, against torch.topk."""

import sys

import pytest
import torch

from sglang.kernels.ops.speculative.dflash_candidates import (
    merge_candidates,
    topk_packed,
)
from sglang.srt.speculative.dflash_candidate_topk import dflash_fused_kernels
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=30, stage="base-a-jit-kernel-unit", runner_config="amd")

TP, K, SHARD = (
    4,
    16,
    50512,
)  # Muse Spark's vocabulary at TP4: not a multiple of the 1024-column chunks


@pytest.fixture(autouse=True, scope="module")
def _fused_kernels_only():
    if not dflash_fused_kernels:
        pytest.skip("requires a GPU that runs the fused draft kernels")


@pytest.mark.parametrize("rows", [1, 8, 65])
@pytest.mark.parametrize("softcap", [None, 30.0])
def test_candidates_match_torch_topk(rows, softcap):
    g = torch.Generator(device="cuda").manual_seed(rows)
    # BF16 logits have many equal values: ties must go to the lower id.
    logits = torch.randn((rows, TP * SHARD), device="cuda", generator=g).bfloat16()
    logits[:, -1] = 9.0  # the last column of the last shard's partial chunk
    packed = [
        topk_packed(shard, K, rank * SHARD)
        for rank, shard in enumerate(logits.split(SHARD, dim=1))
    ]
    ids, values = merge_candidates(
        torch.cat(packed, dim=1), K, multiplier=0.5, softcap=softcap
    )
    want, want_ids = torch.sort(logits.float(), dim=1, descending=True, stable=True)
    assert torch.equal(ids, want_ids[:, :K])
    want = want[:, :K] * 0.5
    if softcap is not None:
        want = torch.tanh(want / softcap) * softcap
    torch.testing.assert_close(values, want, rtol=1e-6, atol=1e-6)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
