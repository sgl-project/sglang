"""The vocab-parallel greedy argmax ends (``speculative.draft_argmax_gather``): packing each rank's shard (max, global
id) and selecting from the gathered rows equals the torch chain the DFlash draft sampler used (``torch.argmax`` over
the gathered maxima, then ``torch.gather`` of the ids), with ties across ranks, NaN maxima and BF16 / FP32 maxima."""

import pytest
import torch

from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=10, suite="base-b-test-1-gpu-small-amd-mi35x")

if not torch.cuda.is_available():
    pytest.skip("GPU only", allow_module_level=True)

from sglang.kernels.ops.speculative.draft_argmax_gather import (  # noqa: E402
    pack_shard_argmax,
    select_global_argmax,
)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize(
    "n,world,shard", [(1, 8, 100), (7, 8, 25256), (112, 8, 25256), (300, 4, 1000)]
)
def test_matches_torch_chain(n, world, shard, dtype):
    g = torch.Generator(device="cuda").manual_seed(n * world)
    logits = torch.randn(world, n, shard, device="cuda", generator=g).to(dtype)
    # ties across ranks (the same max on two ranks) and NaN rows
    if n > 3 and world > 5:
        logits[3, 1] = logits[1, 1]
        logits[5, 2, 7] = float("nan")
        logits[2, 2, 9] = float("nan")
    maxes, args = [], []
    packed = torch.empty(world, n, 4, device="cuda", dtype=torch.float32)
    for r in range(world):
        m, a = torch.max(logits[r], dim=-1)
        maxes.append(m)
        args.append(a + r * shard)
        pack_shard_argmax(m, a, r * shard, packed[r])
    gathered_max = torch.stack(maxes)
    gathered_ids = torch.stack(args)
    best = torch.argmax(gathered_max, dim=0, keepdim=True)
    ref = torch.gather(gathered_ids, 0, best).view(-1)
    out = torch.empty(n, dtype=torch.int64, device="cuda")
    select_global_argmax(packed, out)
    assert torch.equal(out, ref)
