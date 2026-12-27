"""Correctness test for the symmetric-memory multimem all-gather kernel.

Compares ``all_gather_inner`` (concat-along-hidden multimem.st gather) against
NCCL all-gather for a sweep of token counts, hidden widths, and the
``safe`` / ``skip_entry_sync`` knobs, in both eager and CUDA-graph modes.

Usage::

    # Run on the default world sizes (2, 4, 8 GPUs):
    python test/registered/kernels/ops/communication/test_symm_mem_all_gather.py
    # Pick a specific world size (or comma-separated list):
    python test/registered/kernels/ops/communication/test_symm_mem_all_gather.py --num-gpu 4
    python test/registered/kernels/ops/communication/test_symm_mem_all_gather.py --num-gpu 2,4,8
    # Extra pytest args (forwarded to each torchrun worker):
    python test/registered/kernels/ops/communication/test_symm_mem_all_gather.py -k 16384
"""

from __future__ import annotations

import atexit
import logging
import os

import pytest
import torch
import torch.distributed as dist

import sglang.srt.distributed.parallel_state as ps
from sglang.kernels.jit.utils import cache_once, get_ci_test_range
from sglang.srt.distributed.device_communicators.triton_symm_mem_ag import (
    MultimemAllGatherer,
    all_gather_inner,
    create_state,
)
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.utils import multigpu_pytest_main
from sglang.test.test_utils import publish_build_topology

register_cuda_ci(est_time=39, stage="extra-b", runner_config="8-gpu-h200")
# Nightly is not redundant here: it sets SGLANG_JIT_KERNEL_RUN_FULL_TESTS=1 to expand get_ci_test_range sweeps.
register_cuda_ci(est_time=70, stage="nightly", runner_config="8-gpu-h200")

# ---------------------------------------------------------------------------
# Test parameters
# ---------------------------------------------------------------------------

# Full gathered hidden width H (per-rank shard is H / world_size). Each value
# is a multiple of 8 * 8 so it stays valid for world sizes 2 / 4 / 8.
TEST_HIDDEN = [2048, 7168, 16384]
TEST_NUM_TOKENS = [1, 8, 16, 128]
TEST_LOOP = 8

TEST_HIDDEN = get_ci_test_range(TEST_HIDDEN, [7168])
TEST_NUM_TOKENS = get_ci_test_range(TEST_NUM_TOKENS, [16])

MAX_HIDDEN = max(TEST_HIDDEN)
MAX_TOKENS = max(TEST_NUM_TOKENS)

# ---------------------------------------------------------------------------
# Per-rank distributed setup (run once per torchrun worker)
# ---------------------------------------------------------------------------


@cache_once
def _init_cpu_group_once() -> dist.ProcessGroup:
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="gloo")
    ps._WORLD = ps.init_world_group(
        ranks=list(range(world_size)),
        local_rank=local_rank,
        backend="nccl",
    )
    publish_build_topology(tp_size=world_size, world_rank=int(os.environ["RANK"]))
    get_parallel().override_permanently(world_group=ps._WORLD)
    atexit.register(dist.destroy_process_group)
    logging.disable(logging.INFO)
    torch.cuda.set_stream(torch.cuda.Stream())
    cpu_group = ps._WORLD.cpu_group
    assert isinstance(cpu_group, dist.ProcessGroup)
    return cpu_group


@cache_once
def _init_nccl_group_once() -> dist.ProcessGroup:
    _init_cpu_group_once()
    coord = ps._WORLD
    assert coord is not None and coord.device_group is not None
    return coord.device_group


@cache_once
def _init_state_once():
    _init_cpu_group_once()
    coord = ps._WORLD
    return create_state(
        group=coord.device_group,
        rank_in_group=coord.rank_in_group,
        max_tokens=MAX_TOKENS,
        hidden_size=MAX_HIDDEN,
    )


def _nccl_all_gather(x: torch.Tensor, group: dist.ProcessGroup, world_size: int):
    """Reference gather matching ``tensor_model_parallel_all_gather(dim=-1)``:
    concat per-rank ``[T, H/W]`` shards in rank order into ``[T, H]``."""
    num_tokens, local_hidden = x.shape
    gathered = torch.empty(
        world_size * num_tokens, local_hidden, dtype=x.dtype, device=x.device
    )
    dist.all_gather_into_tensor(gathered, x.contiguous(), group=group)
    return (
        gathered.reshape(world_size, num_tokens, local_hidden)
        .movedim(0, 1)
        .reshape(num_tokens, world_size * local_hidden)
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("skip_entry_sync", [False, True])
@pytest.mark.parametrize("safe", [False, True])
@pytest.mark.parametrize("hidden", TEST_HIDDEN)
@pytest.mark.parametrize("num_tokens", TEST_NUM_TOKENS)
@torch.inference_mode()
def test_symm_mem_all_gather(
    num_tokens: int,
    hidden: int,
    safe: bool,
    skip_entry_sync: bool,
) -> None:
    nccl_group = _init_nccl_group_once()
    state = _init_state_once()
    world_size = state.world_size
    device = torch.device(f"cuda:{int(os.environ['LOCAL_RANK'])}")

    if state.symm_mem_hdl.multicast_ptr == 0:
        pytest.skip(f"multimem multicast unavailable for world_size={world_size}")

    local_hidden = hidden // world_size
    if hidden % world_size != 0 or local_hidden % 8 != 0:
        pytest.skip(f"hidden={hidden} incompatible with world_size={world_size}")

    def gather(x: torch.Tensor) -> torch.Tensor:
        return all_gather_inner(
            state,
            x,
            tp_hidden_dim=hidden,
            skip_entry_sync=skip_entry_sync,
            safe=safe,
        ).clone()

    for _ in range(TEST_LOOP):
        # Entry barrier may be skipped on the kernel side; make sure every rank's
        # input is ready and the buffer is free before the next gather.
        dist.barrier(nccl_group)
        x = torch.randn(num_tokens, local_hidden, dtype=torch.bfloat16, device=device)
        ref = _nccl_all_gather(x, nccl_group, world_size)
        out = gather(x)
        # Pure copy gather: exact bitwise equality.
        torch.testing.assert_close(out, ref, atol=0, rtol=0)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32], ids=["bf16", "fp32"])
@pytest.mark.parametrize("skip_entry_sync", [False, True])
@torch.inference_mode()
def test_wrapped_gather_preserves_bits_and_reuses_storage(dtype, skip_entry_sync):
    """The multicast buffer copies every payload bit and remains stable across calls."""
    nccl_group = _init_nccl_group_once()
    state = _init_state_once()
    if state.symm_mem_hdl.multicast_ptr == 0:
        pytest.skip(f"multimem multicast unavailable for world_size={state.world_size}")

    rows, hidden = 4, 154880
    width = hidden // state.world_size
    integer_dtype = torch.int32 if dtype == torch.float32 else torch.int16
    bit_width = 32 if dtype == torch.float32 else 16
    special = (
        [0, -(2**31), 1, 2139095040, -8388608, 2143289345, 2143289351]
        if dtype == torch.float32
        else [0, -(2**15), 1, 32640, -128, 32705, 32711]
    )
    device = state.device

    def payload(iteration):
        generator = torch.Generator(device=device).manual_seed(
            29 + state.rank_in_group + iteration * 97
        )
        raw = torch.randint(
            -(2 ** (bit_width - 1)),
            2 ** (bit_width - 1),
            (rows, width),
            generator=generator,
            dtype=integer_dtype,
            device=device,
        )
        raw[0, : len(special)] = torch.tensor(
            special, dtype=integer_dtype, device=device
        )
        return raw.view(dtype)

    def check(actual, expected):
        assert actual.dtype == expected.dtype == dtype
        assert torch.equal(
            actual.contiguous().view(integer_dtype),
            expected.contiguous().view(integer_dtype),
        )

    with get_parallel().override(tp_group=ps._WORLD):
        gatherer = MultimemAllGatherer(
            max_tokens=rows,
            skip_entry_sync=skip_entry_sync,
            allow_fp32_views=True,
        )
        x = payload(0)
        expected = _nccl_all_gather(x, nccl_group, state.world_size)
        first = gatherer(x)
        check(first, expected)
        expected = _nccl_all_gather(x, nccl_group, state.world_size)
        second = gatherer(x)
        check(second, expected)
        assert first.data_ptr() == second.data_ptr()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=torch.cuda.current_stream()):
            captured = gatherer(x).clone()
        for iteration in (1, 2):
            x.copy_(payload(iteration))
            expected = _nccl_all_gather(x, nccl_group, state.world_size)
            graph.replay()
            check(captured, expected)


@torch.inference_mode()
def test_fp32_gather_keeps_previous_outputs_by_default():
    """A caller retaining FP32 logits must not see a later gather overwrite them."""
    _init_nccl_group_once()
    state = _init_state_once()
    if state.symm_mem_hdl.multicast_ptr == 0:
        pytest.skip(f"multimem multicast unavailable for world_size={state.world_size}")
    rows, hidden = 4, 154880
    width = hidden // state.world_size
    x = torch.full(
        (rows, width),
        state.rank_in_group + 0.25,
        dtype=torch.float32,
        device=state.device,
    )
    expected = (
        torch.arange(state.world_size, dtype=torch.float32, device=state.device)
        .repeat_interleave(width)
        .add_(0.25)
        .expand(rows, -1)
    )
    with get_parallel().override(tp_group=ps._WORLD):
        gatherer = MultimemAllGatherer(max_tokens=rows)
        first = gatherer(x)
        assert torch.equal(first, expected)
        x.add_(16)
        second = gatherer(x)
        assert torch.equal(first, expected), "unconsumed FP32 output changed"
        assert torch.equal(second, expected + 16)


if __name__ == "__main__":
    # multimem multicast needs world_size in {4, 6, 8} (cc9) or {6, 8} (cc10);
    # unsupported sizes self-skip via the multicast_ptr guard above.
    multigpu_pytest_main(__name__, __file__, num_gpus=(4, 8))
