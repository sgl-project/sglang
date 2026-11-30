"""Muse Spark large-prefill exchange on 8 Hopper GPUs (``muse_spark_exchange.py``):

- the in-place multicast reduction against an fp64 reference, the same bits on every
  rank and on a second call;
- the row-owned layer boundary against the existing fused norm-residual kernel run on
  all rows of the reduced branch: the same bits, for the published BF16 rows and for
  the gathered FP32 residual stream;
- the owned-row gather of the narrow attention exchange against an NCCL all-gather;
- the row pooler's owned-rows pre-expert projection and router logits against the full
  products;
- sliced decode projections against the full product of the existing GEMM dispatch.

Run with ``python <this file>``; it relaunches under torchrun on 8 GPUs.
"""

from __future__ import annotations

import atexit
import logging
import os
from types import SimpleNamespace
from unittest import mock

import pytest
import torch
import torch.distributed as dist

import sglang.srt.distributed.parallel_state as ps
from sglang.kernels.jit.utils import cache_once
from sglang.kernels.ops.layernorm.muse_spark_norm_residual_jit import (
    fused_norm_residual,
)
from sglang.srt.distributed.comm_cleanup import register_comm_cleanup
from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
    CustomAllReduceV2,
)
from sglang.srt.distributed.device_communicators.symm_workspace import (
    WorkspaceRequest,
    is_multicast_supported,
    request_group_workspace,
)
from sglang.srt.layers.communication.muse_spark_exchange import LargeMulticast
from sglang.srt.layers.communication.muse_spark_owner_epilogue import MuseOwnerEpilogue
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.utils import multigpu_pytest_main

register_cuda_ci(est_time=240, stage="extra-b", runner_config="8-gpu-h200")

HIDDENS = [4096, 8192]  # Muse Spark's expert and residual widths
HIDDEN = 8192
CAPACITY = 16384 * 8192 * 2  # one 16,384-row chunk at the wider one, BF16
# the opt-in switch of the slice kernels, read when the plans are agreed
os.environ.setdefault("SGLANG_ENABLE_MUSE_SPARK_DECODE_PROJECTION_KERNEL", "1")


@cache_once
def _init():
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="gloo")
    ps._WORLD = coord = ps.init_world_group(
        ranks=list(range(world_size)), local_rank=local_rank, backend="nccl"
    )
    get_parallel().override_permanently(world_group=coord)
    atexit.register(dist.destroy_process_group)
    logging.disable(logging.INFO)
    device = torch.device(f"cuda:{local_rank}")
    comm = CustomAllReduceV2(coord.cpu_group, device)
    register_comm_cleanup(comm)
    large = None
    if (
        world_size == 8
        and not comm.disabled
        and torch.cuda.get_device_capability()[0] == 9
        and is_multicast_supported(coord.cpu_group, device)
    ):
        large = LargeMulticast(comm, CAPACITY)
        atexit.register(large.close)
    return coord, comm, large


@cache_once
def _owner():
    coord, _, large = _init()
    owner = MuseOwnerEpilogue.create(
        large, CAPACITY // (HIDDEN * 2), HIDDEN, coord.device_group
    )
    assert owner is not None
    return owner


def _require(large):
    if large is None:
        pytest.skip("needs 8 Hopper GPUs with NVLink multicast")


def _gather(coord, t: torch.Tensor) -> list[torch.Tensor]:
    out = [torch.empty_like(t) for _ in range(coord.world_size)]
    dist.all_gather(out, t, group=coord.device_group)
    return out


def _same_bits(a: torch.Tensor, b: torch.Tensor) -> bool:
    as_int = {2: torch.int16, 4: torch.int32}[a.element_size()]
    return a.shape == b.shape and torch.equal(
        a.contiguous().view(as_int), b.contiguous().view(as_int)
    )


def _rows_above_cap(comm: CustomAllReduceV2, hidden: int, extra: int) -> int:
    """The first multiple of 8 rows past the custom all-reduce's size cap, plus ``extra``."""
    return (comm.max_size // (hidden * 2) // 8 + 1) * 8 + extra


def _randn(shape, seed, dtype=torch.bfloat16):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    return torch.randn(shape, device="cuda", generator=generator).to(dtype)


@pytest.mark.parametrize("hidden", HIDDENS)
@pytest.mark.parametrize("extra", [0, 8, 1024])
def test_reduce_in_place(hidden: int, extra: int):
    coord, comm, large = _init()
    _require(large)
    rows = _rows_above_cap(comm, hidden, extra)
    out = large.output(rows, hidden, torch.bfloat16)
    assert out is not None, f"{rows} x {hidden} BF16 does not fit the output buffer"
    addend = _randn((rows, hidden), 1130 + coord.rank)
    addends = _gather(coord, addend)
    reference = torch.stack([a.double() for a in addends]).sum(0)

    results = []
    for _ in range(2):
        out.copy_(addend)
        torch.cuda.synchronize()
        dist.barrier(group=coord.device_group)
        assert large.reduce(out) is out
        torch.cuda.synchronize()
        results.append(out.clone())
    # FP32 accumulation and one rounding to BF16: within one BF16 step of the
    # exact sum (8 mantissa bits), whatever order the eight addends arrive in.
    torch.testing.assert_close(results[0].double(), reference, rtol=2**-7, atol=1e-5)
    assert torch.equal(results[0], results[1]), "a second call gives other bits"
    for rank, other in enumerate(_gather(coord, results[0])):
        assert torch.equal(other, results[0]), f"rank {rank} holds other bits"


def test_small_and_foreign_tensors_are_declined():
    _, comm, large = _init()
    _require(large)
    hidden = HIDDENS[0]
    at_cap = comm.max_size // (hidden * 2)
    assert large.output(at_cap, hidden, torch.bfloat16) is None
    assert large.output(at_cap + 8, hidden, torch.float16) is None
    assert large.output(CAPACITY // (hidden * 2) + 8, hidden, torch.bfloat16) is None
    with pytest.raises(ValueError):
        large.reduce(torch.zeros(at_cap + 8, hidden, dtype=torch.bfloat16).cuda())


@pytest.mark.parametrize("extra", [0, 8, 2056])
@pytest.mark.parametrize(
    "input_scale,weights,gate,pre_norm_bf16",
    [
        (False, False, None, False),
        (True, True, "channel", False),
        (False, True, "scalar", True),
        (True, True, "scalar", False),
    ],
)
def test_owner_boundary_equals_fused_norm_residual(
    extra, input_scale, weights, gate, pre_norm_bf16
):
    coord, comm, large = _init()
    _require(large)
    owner = _owner()
    rows = _rows_above_cap(comm, HIDDEN, extra)
    kwargs = dict(
        post_eps=1e-6,
        pre_eps=1e-6,
        post_norm_is_input_scale=input_scale,
        post_weight=_randn((HIDDEN,), 3) * 0.1 + 1 if weights else None,
        pre_weight=_randn((HIDDEN,), 4) * 0.1 + 1 if weights else None,
        alpha=None,
        beta=None,
    )
    if gate is not None:
        size = HIDDEN if gate == "channel" else 1
        kwargs["alpha"] = _randn((size,), 5, torch.float32) * 0.1 + 1
        kwargs["beta"] = _randn((size,), 6, torch.float32) * 0.1 + 1
    # the residual stream is the same on every rank; the branch addends differ
    stream = _randn((rows, HIDDEN), 7, torch.float32)
    addend = _randn((rows, HIDDEN), 2000 + coord.rank)
    out = large.output(rows, HIDDEN, torch.bfloat16)

    out.copy_(addend)
    torch.cuda.synchronize()
    dist.barrier(group=coord.device_group)
    large.reduce(out)
    reduced = out.clone()
    expected, expected_stream, _ = fused_norm_residual(
        reduced, stream, pre_norm_bf16=pre_norm_bf16, **kwargs
    )

    # reduce inside the boundary: rows read as the sum over the ranks
    out.copy_(addend)
    torch.cuda.synchronize()
    dist.barrier(group=coord.device_group)
    owner.begin(stream)
    published = owner.boundary(
        out, reduce_branch=True, pre_norm_bf16=pre_norm_bf16, **kwargs
    )
    torch.cuda.synchronize()
    dist.barrier(group=coord.device_group)
    assert _same_bits(published, expected), "published rows differ"
    assert _same_bits(owner.gather(torch.float32), expected_stream), "stream differs"

    # a local branch of the owned rows only, kept local
    first, count, _ = owner.rows(rows)
    owner.begin(stream)
    local = owner.boundary(
        reduced[first : first + count].contiguous(),
        reduce_branch=False,
        local_branch=True,
        local_output=True,
        pre_norm_bf16=pre_norm_bf16,
        **kwargs,
    )
    torch.cuda.synchronize()
    dist.barrier(group=coord.device_group)
    assert _same_bits(local, expected[first : first + count]), "owned rows differ"


@pytest.mark.parametrize("extra", [0, 8, 2056])
def test_owned_row_gather(extra):
    from sglang.srt.layers.muse_spark.narrow_attention import _gather_module

    coord, comm, large = _init()
    _require(large)
    owner = _owner()
    rows = _rows_above_cap(comm, HIDDEN, extra)
    k = HIDDEN // 8
    first, count, chunk = owner.rows(rows)
    source = large.output_tensor[: 8 * chunk * k * 2].view(torch.bfloat16)
    source = source.view(8 * chunk, k)
    mine = _randn((rows, k), 3000 + coord.rank)
    source[:rows].copy_(mine)
    source[rows:].zero_()
    reference = _gather(coord, mine)
    received = torch.zeros((count, 8 * k), dtype=torch.bfloat16, device="cuda")
    table = (large.addresses[1:].view(torch.int64) + first * k * 2).view(torch.uint64)
    _gather_module(HIDDEN).run(
        table, received, owner.semaphores, owner.sem_mc, min(owner.max_blocks, 132)
    )
    torch.cuda.synchronize()
    dist.barrier(group=coord.device_group)
    received = received.view(count, 8, k)
    for peer in range(8):
        assert _same_bits(received[:, peer], reference[peer][first : first + count]), (
            f"rows of rank {peer} differ"
        )


@pytest.mark.parametrize("shape", [(4096, 8192), (8192, 4096)])
def test_sliced_projection_equals_full_product(shape):
    from sglang.kernels.ops.communication.muse_spark_all_gather import MAX_TOKENS
    from sglang.srt.layers.communication import muse_spark_sliced_projection as sliced
    from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch

    coord, _, large = _init()
    _require(large)
    torch.set_float32_matmul_precision("high")  # as the server sets it for this model
    lease = request_group_workspace(
        coord,
        WorkspaceRequest(
            owner="test_muse_spark_exchange", push_slot_bytes=MAX_TOKENS * 8192 * 2
        ),
    )
    assert lease is not None and lease.has_multicast
    if sliced.agree_slice_plans(coord, lease) == 0:
        pytest.skip("no slice entry validated on every rank (another SM count)")
    n, k = shape
    low, high = sliced.ROW_LIMITS[shape]
    weight = _randn((n, k), 11)
    assert sliced.sliced_projection(lease, _randn((high + 1, k), 12), weight) is None
    taken = 0
    for rows in (low, low + 1, 16, 33, 64, high):
        x = _randn((rows, k), 4000 + rows)
        expected = bf16_gemm_dispatch(x, weight, None)
        for _ in range(2):
            out = sliced.sliced_projection(lease, x, weight)
            if out is None:
                assert (n, k, rows) not in sliced._AGREED
                break
            torch.cuda.synchronize()
            taken += 1
            assert _same_bits(out, expected), f"{rows} rows differ"
    dist.barrier(group=coord.device_group)
    assert taken > 0


@cache_once
def _row_pooler():
    """A RowPooler as the model builds it for 16,384-row chunks at TP 8 / EP 8."""
    from sglang.srt.layers.muse_spark import row_pooler

    coord, _, large = _init()
    parallel = SimpleNamespace(
        tp_size=8, moe_ep_size=8, attn_dp_size=1, attn_tp_size=8, tp_group=coord
    )
    execution = SimpleNamespace(
        deterministic=SimpleNamespace(enable_deterministic_inference=False),
        kernel=SimpleNamespace(bf16_gemm_backend="auto"),
    )
    schedule = SimpleNamespace(chunked_prefill_size=16384, max_prefill_tokens=16384)
    with (
        mock.patch.object(row_pooler, "get_parallel", lambda: parallel),
        mock.patch.object(row_pooler, "get_exec", lambda: execution),
        mock.patch.object(row_pooler, "get_schedule", lambda: schedule),
    ):
        pooler = row_pooler.RowPooler.create(4096, HIDDEN, torch.bfloat16)
    if pooler is not None:
        pooler.prepare_router(256)
    return pooler


def test_row_pooler_equals_full_products():
    """Owned-rows pre-expert projection and router logits against the full products."""
    from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch
    from sglang.srt.models.muse_spark import MuseSpark1xRouter

    coord, _, large = _init()
    _require(large)
    torch.set_float32_matmul_precision("high")  # as the server sets it for this model
    pooler = _row_pooler()
    if pooler is None:
        pytest.skip("no row count passed the cuBLASLt plan queries on every rank")
    weight = _randn((4096, HIDDEN), 21)
    router = MuseSpark1xRouter(HIDDEN, 256, torch.float32).cuda()
    router.weight.data.copy_(_randn((256, HIDDEN), 22, torch.float32) * 0.02)
    router._build_split2()
    owned = [m for m in (8192, 8200, 12288, 16384) if pooler.allow[m]]
    assert owned, "no tested row count is allowed"
    routed = 0
    for rows in owned:
        x = _randn((rows, HIDDEN), 5000 + rows)
        count = rows // 8
        first = coord.rank * count
        mine = x[first : first + count].contiguous()
        pooler.owned_rows = rows
        try:
            product = pooler.product(mine, weight)
            torch.cuda.synchronize()
            dist.barrier(group=coord.device_group)
            assert _same_bits(product, bf16_gemm_dispatch(x, weight, None)), rows
            if rows in pooler.router_rows:
                logits = pooler.logits(mine, router._split2_hi, router._split2_lo)
                expected = torch.mm(x, router._split2_hi, out_dtype=torch.float32)
                expected += torch.mm(x, router._split2_lo, out_dtype=torch.float32)
                assert _same_bits(logits, expected[first : first + count]), rows
                routed += 1
        finally:
            pooler.owned_rows = None
    assert routed > 0, "no tested row count has a router plan"


if __name__ == "__main__":
    multigpu_pytest_main(__name__, __file__, num_gpus=(8,))
