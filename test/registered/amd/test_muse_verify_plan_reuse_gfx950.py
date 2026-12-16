"""Muse balanced full-layer verify (gfx950): the split-KV plan kept across the layers of a forward is the plan of
the lengths it is asked for, also for inference tensors, which have no version counter.

One GPU: python3 -m pytest -q test/registered/amd/test_muse_verify_plan_reuse_gfx950.py
"""

import pytest
import torch

from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=30, suite="base-b-test-1-gpu-small-amd-mi35x")

pytestmark = pytest.mark.skipif(
    not (
        torch.cuda.is_available()
        and torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx950")
    ),
    reason="Muse FlyDSL verify kernels need gfx950",
)

# Four requests at 4 KV heads per rank; the last two end 1 and 0 tokens before a 32-token KV chunk boundary.
LENGTHS = (4096, 1000, 63, 32)


def _plan(B, lengths, segments):
    plan = B._forward_plan(lengths, segments, 0)
    for got, fresh in zip(plan, B.verify_plan(lengths, segments, 0)):
        assert torch.equal(got, fresh)
    return [t.clone() for t in plan]


@pytest.mark.parametrize("inference", [False, True])
def test_plan_follows_the_lengths(inference):
    from sglang.kernels.ops.attention import muse_verify_balanced as B

    segments = B.segments_for(len(LENGTHS), 4, 4)
    with torch.inference_mode(inference), torch.no_grad():
        lengths = torch.tensor(LENGTHS, dtype=torch.int32, device="cuda")
        assert lengths.is_inference() == inference
        first = _plan(B, lengths, segments)
        if not inference:
            again = B._forward_plan(lengths, segments, 0)
            assert again[0] is B._forward_plan(lengths, segments, 0)[0]
        # The next forward's lengths in a new tensor, then written into the same buffer.
        second = _plan(B, lengths + 8, segments)
        lengths += 8
        third = _plan(B, lengths, segments)
    assert not torch.equal(first[2], second[2])
    for a, b in zip(second, third):
        assert torch.equal(a, b)


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-q"]))
