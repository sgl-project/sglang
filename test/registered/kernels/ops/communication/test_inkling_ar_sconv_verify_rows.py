"""The fused all-reduce -> short convolution -> add + RMSNorm verify kernel saves
each sequence's conv windows at the scratch row it is given.

Through the model's fused call, the windows land at rows that differ from batch
positions and state slots, in scratch whose rows sit a whole request entry apart
(the last past 2**31 elements), bitwise equal to the positional windows in
compact scratch; the reduced hidden states and residuals do not change. A padded
sequence writes the sink row 0.

Run with ``python <this file>``; it relaunches under torchrun on 2 and 4 GPUs.
"""

import math
import os
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from sglang.kernels.jit.utils import cache_once
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.utils import multigpu_pytest_main

register_cuda_ci(est_time=60, stage="weekly", runner_config="4-gpu-b200")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.cuda.get_device_capability()[0] < 9,
    reason="the fused all-reduce kernels need NVLink multicast (SM90+)",
)

W = 4
UNITS = (3, 1, 0)  # sequence 2 is padding on the sink row
SCRATCH_ROWS = 4


@cache_once
def _comm():
    import torch.distributed._symmetric_memory as torch_symm_mem

    from sglang.srt.models.inkling_common.kernels import comm as fused

    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group("nccl", device_id=torch.device("cuda", local_rank))
    world = dist.get_world_size()
    # The regions the model's communicator reserves at the tail of its buffer.
    total = (
        fused._INKLING_AR_SSCONV_OUT_REGION
        + (1 + 2 * world) * fused._INKLING_AR_V5_REGION
        + 3 * fused._INKLING_AR_V4_REGION
    )
    buffer = torch_symm_mem.empty(total, dtype=torch.bfloat16, device="cuda")
    comm = SimpleNamespace(
        group=SimpleNamespace(group_name=dist.group.WORLD.group_name),
        world_size=world,
        buffer=buffer,
        dtype=torch.bfloat16,
        disabled=False,
    )
    res = fused._get_inkling_ar_resources(comm)
    assert res is not None and res.multicast_ptr != 0, "needs NVLink multicast"
    return comm


def _scratch(inner, far):
    n = math.prod(inner)
    entry = (2**31 // (SCRATCH_ROWS - 1) // n + 1) * n if far else n + 64
    raw = torch.zeros(SCRATCH_ROWS * entry, dtype=torch.bfloat16, device="cuda")
    return raw.as_strided((SCRATCH_ROWS, *inner), (entry, *torch.empty(inner).stride()))


@pytest.mark.parametrize("far", [False, True])
def test_verify_windows_at_rows(far):
    from sglang.srt.models.inkling_common.kernels import comm as fused

    comm = _comm()
    if far and torch.cuda.mem_get_info()[0] < 8 * 2**30:
        pytest.skip("needs 8 GiB of free device memory")
    batch, steps, d = 3, 4, 2048
    tokens = batch * steps
    shared = torch.Generator(device="cuda").manual_seed(0)
    own = torch.Generator(device="cuda").manual_seed(1 + dist.get_rank())

    def randn(*shape, generator=shared):
        return torch.randn(*shape, device="cuda", generator=generator).bfloat16()

    partial = randn(tokens, d, generator=own)
    residual = randn(tokens, d)
    norm = SimpleNamespace(weight=randn(d), variance_epsilon=1e-6)
    cache = randn(8, W - 1, d)
    slots = torch.tensor([5, 2, 0], dtype=torch.int32, device="cuda")
    mask = torch.tensor([True, False, True], device="cuda")
    conv_weight = randn(d, W) * 0.3
    forward_batch = SimpleNamespace(
        forward_mode=ForwardMode.TARGET_VERIFY,
        spec_info=SimpleNamespace(draft_token_num=steps),
    )
    group = SimpleNamespace(torch_symm_mem_comm=comm)

    def run(window, rows):
        sconv = SimpleNamespace(
            activation=None,
            use_residual=True,
            verify_fused_ar_inputs=lambda _: (cache, slots, mask, conv_weight, window),
            verify_scratch_rows=lambda _: rows,
        )
        return fused.ar_sconv_norm_fused(
            partial, residual, sconv, norm, forward_batch, group
        )

    inner = (steps, W - 1, d)
    compact = torch.zeros(batch, *inner, dtype=torch.bfloat16, device="cuda")
    expected = run(compact, None)
    scratch = _scratch(inner, far)
    actual = run(scratch, torch.tensor(UNITS, dtype=torch.int32, device="cuda"))
    torch.cuda.synchronize()
    for a, b in zip(actual, expected):
        assert torch.equal(a, b)
    for seq in range(2):
        assert torch.equal(scratch[UNITS[seq]], compact[seq]), seq
    assert compact[1].any()
    assert not scratch[2].any()
    dist.barrier()


if __name__ == "__main__":
    multigpu_pytest_main(__name__, __file__, num_gpus=(2, 4))
