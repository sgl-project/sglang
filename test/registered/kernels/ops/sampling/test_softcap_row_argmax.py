"""A verify's deferred greedy pick over vocab shards must equal the gathered argmax."""

import pytest
import torch

from sglang.kernels.ops.activation.softcap import (
    gathered_softcap_logits,
    softcap_to_float32_logits,
)
from sglang.kernels.ops.sampling.softcap_row_argmax import (
    merge_row_argmax_shards,
    softcap_row_argmax,
)
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")
# backend-specific: ROCm splits each row over vocab chunks and gathers half-precision shards
register_amd_ci(est_time=30, stage="base-a-jit-kernel-unit", runner_config="amd")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="GPU kernels")

VOCAB, WORLD = 163840, 8


def _logits(rows, dtype, ties, seed):
    gen = torch.Generator(device="cuda").manual_seed(seed)
    full = (torch.randn(rows, VOCAB, generator=gen, device="cuda") * 8).to(dtype)
    if ties:
        # maxima that saturate the softcap, in several shards: equal once capped
        for row in range(rows):
            cols = torch.randint(0, VOCAB, (3,), generator=gen, device="cuda")
            full[row, cols] = torch.tensor(1e4 + row, device="cuda").to(dtype)
    return full


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("cap", [30.0, None])
@pytest.mark.parametrize("rows", [1, 36, 144])
@pytest.mark.parametrize("ties", [False, True])
def test_shard_argmax_merge_is_the_gathered_argmax(dtype, cap, rows, ties):
    full = _logits(rows, dtype, ties, seed=rows)
    shard = VOCAB // WORLD
    shards = full.view(rows, WORLD, shard).permute(1, 0, 2).contiguous()
    out = torch.empty(rows, VOCAB, dtype=torch.float32, device="cuda")
    if cap:
        ref = softcap_to_float32_logits(full, cap, out.clone())
    else:
        ref = full.float()
    # the non-deferred route: gathered shards softcapped (or cast) in one pass
    fused = gathered_softcap_logits(shards, cap, out)
    assert torch.equal(fused.view(torch.int32), ref.view(torch.int32))
    local = torch.stack(
        [softcap_row_argmax(shards[k], cap, shard, k * shard) for k in range(WORLD)]
    ).contiguous()
    # lowest vocab index among ties, like torch.argmax
    assert torch.equal(merge_row_argmax_shards(local), ref.argmax(dim=-1))


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
