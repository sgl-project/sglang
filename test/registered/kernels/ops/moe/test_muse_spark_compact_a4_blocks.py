"""Muse Spark compact A4 MXFP4 experts (gfx950): from LARGE_ROWS the kernel streams 32-slot expert blocks instead of
16-slot ones. Each slot's GEMMs are the same either way (same K order, same per-row MXFP4 activations), so every
local (token, slot) row must be bitwise main's 16-slot result, also when a hot expert spans several blocks.

One GPU: python3 -m pytest -q test/registered/kernels/ops/moe/test_muse_spark_compact_a4_blocks.py
"""

import sys
from types import SimpleNamespace

import pytest
import torch

from sglang.kernels.ops.moe import mxfp4_compact_a4_moe as C
from sglang.srt.rocm_muse_spark import mxfp4_moe
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=60, stage="base-b", runner_config="1-gpu-small-amd-mi35x")

# One TP4 / EP4 rank: experts 64-127 of 256, top-8
E, START, TOPK = 64, 64, 8

pytestmark = pytest.mark.skipif(
    not (
        torch.cuda.is_available()
        and torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx950")
    ),
    reason="scaled fp4 MFMA needs gfx950",
)


@pytest.fixture(scope="module")
def weights():
    g = torch.Generator(device="cuda").manual_seed(0)
    experts = SimpleNamespace(
        w13_weight=torch.randint(
            0, 256, (E, 8192, 2048), dtype=torch.uint8, device="cuda", generator=g
        ),
        w2_weight=torch.randint(
            0, 256, (E, 4096, 2048), dtype=torch.uint8, device="cuda", generator=g
        ),
        w13_weight_scale=torch.randint(
            118, 125, (E, 8192, 128), dtype=torch.uint8, device="cuda", generator=g
        ),
        w2_weight_scale=torch.randint(
            118, 125, (E, 4096, 128), dtype=torch.uint8, device="cuda", generator=g
        ),
        num_local_experts=E,
        expert_hidden_size=4096,
        intermediate_size=4096,
        native_dropped=False,
    )
    mxfp4_moe.prepare_a4w4_weights(experts, keep_native=False)
    return mxfp4_moe._compact_a4_operands(experts)


def _routing(m: int, live: bool) -> torch.Tensor:
    """Top-8 ids of uniform logits; ``live`` adds a fixed per-expert bias and keeps the first draw in which the rank
    touches 34-37 of its 64 experts, as the served TP4 c40 verify routing does."""
    for seed in range(200):
        g = torch.Generator(device="cuda").manual_seed(1000 * m + seed)
        logits = torch.rand(m, 256, device="cuda", generator=g)
        if live:
            logits += torch.randn(256, device="cuda", generator=g) * 0.08
        ids = torch.topk(logits, TOPK, dim=1)[1].int()
        local = ids[(ids >= START) & (ids < START + E)]
        if not live or 34 <= local.unique().numel() <= 37:
            return ids
    raise AssertionError(f"no live-like routing at {m} rows")


@torch.no_grad()
@pytest.mark.parametrize("m", [C.LARGE_ROWS, 136, 160, 192, 256, 320, 376])
@pytest.mark.parametrize("live", [True, False], ids=["live", "uniform"])
def test_large_blocks_bitwise_equal_small_blocks(weights, m, live):
    ids = _routing(m, live)
    if live:  # a hot expert spans several 16-slot blocks
        assert (
            torch.bincount(ids.flatten().long(), minlength=256)[START : START + E].max()
            > C.BLOCK_M
        )
    g = torch.Generator(device="cuda").manual_seed(m)
    x = (torch.randn(m, 4096, device="cuda", generator=g) * 0.5).bfloat16()
    local = ((ids >= START) & (ids < START + E)).flatten()
    served = C.compact_a4_experts(x, ids, *weights, local_start=START, shuffled=True)
    small = C.compact_a4_experts(
        x, ids, *weights, local_start=START, shuffled=True, block_m=C.BLOCK_M
    )
    assert torch.equal(served[local], small[local])


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
