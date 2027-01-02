"""The CuTe DSL TGV GEMM's row push (tgv_push_build / tgv_push_gemm) on an SM10x GPU:
the rows it stores into the owner ranks' reduce-scatter slots are bit for bit
cutedsl_bf16_gemm's output at the same tactic, each 32-bit word of 0 sent as 0x00008000
(the push plane's empty marker), over 4 owners in both phases, and nothing else in the
slots is written. Covers SGLang's own tactic per row count for a [6144, 4096] weight, and
every tactic the push accepts for output sizes that fill no whole tile. The owners' slots
share this GPU: the kernel stores to the addresses it is given."""

import sys

import pytest
import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import get_ci_test_range
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=120, stage="base-b-kernel-unit", runner_config="4-gpu-b200")

if not torch.cuda.is_available():
    pytest.skip("CUDA required", allow_module_level=True)

from flashinfer.gemm.kernels.tgv_gemm_cute_ext import (  # noqa: E402
    get_tgv_cute_ext_tactic_num,
)

from sglang.kernels.ops.gemm.cutedsl_bf16_gemm import (  # noqa: E402
    _pick_tactic,
    cutedsl_bf16_gemm,
    tgv_push_build,
    tgv_push_gemm,
    tgv_push_tactic,
)

WORLD = 4
N, K = 6144, 4096
SENTINEL = 0xAB
ROWS = get_ci_test_range(list(range(WORLD, 129, WORLD)), [4, 8, 16, 32, 64, 128])


# Output features that end inside a 64- and a 128-feature tile.
RAGGED_N = 1032


def _weight(n):
    return (torch.randn(n, K, device="cuda") / K**0.5).to(torch.bfloat16)


@pytest.fixture(scope="module", autouse=True)
def _sm10x():
    if not current_arch().is_sm(10):
        pytest.skip("SM10x required")
    torch.manual_seed(0)


def _check(weight, calls, phase):
    """Push each (m, tactic) and compare every byte of the slots."""
    n = weight.shape[0]
    # Slots a row larger than the largest shard, so a stray row shows.
    slot_bytes = (max(m for m, _ in calls) // WORLD + 1) * n * 2
    # [owner][phase][source rank][slot bytes]; this is source rank 0
    slots = torch.empty((WORLD, 2, WORLD, slot_bytes), dtype=torch.uint8, device="cuda")
    bases = torch.tensor(
        [slots[owner, 0, 0].data_ptr() for owner in range(WORLD)],
        dtype=torch.int64,
        device="cuda",
    )
    # the phase is bit 0 of the epoch word's high 32-bit half
    epoch = torch.tensor([phase << 32], dtype=torch.int64, device="cuda")
    for m, tactic in calls:
        tgv_push_build(weight, m, tactic, WORLD)
        x = torch.randn(m, K, device="cuda").to(torch.bfloat16)
        x[1].zero_()  # an output row of zeros: every word is the empty marker
        want = cutedsl_bf16_gemm(x, weight, tactic=tactic).view(torch.int32)
        want = torch.where(want == 0, torch.full_like(want, 0x8000), want)
        shard = m // WORLD
        slots.fill_(SENTINEL)
        expected = slots.clone()
        for owner in range(WORLD):
            rows = want[owner * shard : (owner + 1) * shard].contiguous()
            expected[owner, phase, 0, : shard * n * 2] = rows.view(
                torch.uint8
            ).flatten()
        tgv_push_gemm(
            x,
            weight,
            torch.empty((m, n), dtype=torch.bfloat16, device="cuda"),
            tactic=tactic,
            owner_bases=bases,
            epoch_ptr=epoch.data_ptr(),
            phase_stride=WORLD * slot_bytes,
            shard_rows=shard,
        )
        torch.cuda.synchronize()
        assert torch.equal(slots, expected), (m, n, tactic)


@pytest.mark.parametrize("phase", [0, 1])
def test_pushed_rows_are_the_tgv_gemm_bit_for_bit(phase):
    calls = [(m, tgv_push_tactic(_pick_tactic(m, N, K))) for m in ROWS]
    assert all(tactic is not None for _, tactic in calls)
    _check(_weight(N), calls, phase)


@pytest.mark.parametrize("phase", [0, 1])
def test_every_tactic_pushes_only_the_output_of_a_partial_tile(phase):
    tactics = [
        t
        for t in range(get_tgv_cute_ext_tactic_num())
        if tgv_push_tactic(t) is not None
    ]
    _check(_weight(RAGGED_N), [(m, t) for t in tactics for m in (4, 20, 132)], phase)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
