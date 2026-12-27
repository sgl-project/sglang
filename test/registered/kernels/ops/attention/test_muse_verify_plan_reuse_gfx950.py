"""Muse Spark verify on gfx950: plan reuse and sliding-window mask boundaries."""

import pytest
import torch

from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=60, stage="base-b", runner_config="1-gpu-small-amd-mi35x")

pytestmark = pytest.mark.skipif(
    not (
        torch.version.hip is not None
        and torch.cuda.is_available()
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


def test_swa_interior_matches_masked_loop():
    from sglang.kernels.ops.attention.muse_verify_balanced import swa_verify_flydsl

    # Include short contexts, both sides of the window, and misaligned head and tail chunks.
    lengths = [25, 300, 2046, 2047, 2048, 2053, 4096, 5003] * 2
    g = torch.Generator(device="cuda").manual_seed(47)
    n = len(lengths)
    pages = (max(lengths) + 127) // 128
    table = torch.randperm(
        n * pages, device="cuda", dtype=torch.int32, generator=g
    ).view(n, pages)
    q = torch.randn(n * 8, 32, 64, device="cuda", generator=g, dtype=torch.bfloat16)
    k, v = torch.randn(2, n * pages, 128, 4, 64, device="cuda", generator=g).to(
        torch.float8_e4m3fn
    )
    seq_lens = torch.tensor(lengths, dtype=torch.int32, device="cuda")
    scale = torch.ones(1, device="cuda")

    def run(interior):
        return swa_verify_flydsl(
            q,
            k,
            v,
            torch.empty_like(q),
            seq_lens,
            table,
            0.125,
            scale,
            scale,
            window=2047,
            interior=interior,
        )

    assert torch.equal(run(False), run(True))


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-q"]))
