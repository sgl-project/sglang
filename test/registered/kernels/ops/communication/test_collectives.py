from __future__ import annotations

import os
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from sglang.kernels.jit.utils import cache_once
from sglang.kernels.ops.attention import attn_res
from sglang.kernels.ops.communication import (
    attn_res_collective,
    gemm_ag,
    inkling2_comm,
    kimi_k3_comm,
    nvlink_comm,
    sp_collective,
)
from sglang.srt.distributed.comm_cleanup import register_comm_cleanup
from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
    CustomAllReduceV2,
)
from sglang.srt.layers.communication.k3_ar_fusion import _SHARDED_UP_MAX_TOKENS
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.multigpu import init_nccl_group_once, init_world_group_once
from sglang.test.kernels.utils import multigpu_pytest_main

register_cuda_ci(est_time=44, stage="base-c", runner_config="4-gpu-b200")
register_cuda_ci(est_time=480, stage="nightly", runner_config="8-gpu-b200")


def _rows(t):
    """nvlink_comm's [tokens, hidden] view: K3 rows where they divide, else 16-byte rows."""
    if t is None:
        return None
    return t.view(-1, 3584) if t.numel() % 3584 == 0 else t.view(-1, 8)


def _push_res(comm, x, residual):
    """In place: ``x = allreduce(x) [+ residual]``, 1-shot push (K3's small-message path)."""
    nvlink_comm.all_reduce_push(comm.obj, _rows(x), _rows(x), _rows(residual))


_HIDDEN_SIZE = 7168
# The GEMV table's two ends, the first batch past it (slice GEMM + gather_add3 only),
# and the model's gather cap, where the consumer reaches its widest block and strides.
_GEMM_AG_NUM_TOKENS = (
    1,
    gemm_ag.GEMV_MAX_TOKENS,
    gemm_ag.GEMV_MAX_TOKENS + 1,
    _SHARDED_UP_MAX_TOKENS,
)
_MB = 1024 * 1024
_SP_TUNING = sp_collective.Tuning(num_blocks=1, block_size=256)


def _device():
    return torch.device("cuda", int(os.environ["LOCAL_RANK"]))


def _require_sm100():
    if (
        not torch.cuda.is_available()
        or torch.cuda.get_device_capability() < (10, 0)
        or torch.cuda.get_device_capability()[0] == 12
    ):
        pytest.skip("Kimi K3 collectives require SM100+ (excluding SM12x)")


def _init_world():
    coord = init_world_group_once(non_default_stream=False, silence_logging=False)
    cpu_group = coord.cpu_group
    assert isinstance(cpu_group, dist.ProcessGroup)
    nccl_group = init_nccl_group_once(non_default_stream=False, silence_logging=False)
    return cpu_group, nccl_group


@cache_once
def _init_comm():
    cpu_group, _ = _init_world()
    comm = CustomAllReduceV2(
        cpu_group,
        _device(),
        max_pull_size=4 * _MB,
        max_push_size=4 * _MB,
    )
    if comm.disabled or not comm.has_multicast:
        raise RuntimeError("Kimi K3 collectives require multicast symmetric memory")
    kimi_k3_comm.register_comm(lambda: comm.obj, world_size=comm.world_size)
    sp_collective.register_comm(lambda: comm.obj, world_size=comm.world_size)
    attn_res_collective.register_comm(lambda: comm.obj, world_size=comm.world_size)
    register_comm_cleanup(comm)
    return comm


def _symmetric_tensor(shape):
    from torch._C._distributed_c10d import _SymmetricMemory

    cpu_group, _ = _init_world()
    tensor = _SymmetricMemory.empty_strided_p2p(
        shape,
        torch.empty(shape).stride(),
        torch.bfloat16,
        _device(),
        cpu_group.group_name,
    )
    handle = _SymmetricMemory.rendezvous(tensor)
    rank = dist.get_rank()
    multicast_ptr = (
        int(handle.multicast_ptr) + tensor.data_ptr() - int(handle.buffer_ptrs[rank])
    )
    if multicast_ptr == 0:
        raise RuntimeError("symmetric tensor has no multicast mapping")
    return tensor, handle, multicast_ptr


@torch.inference_mode()
def test_inkling2_fp32_oneshot_matches_multimem():
    _, nccl_group = _init_world()
    if dist.get_world_size() not in (4, 8):
        pytest.skip("The Inkling2 one-shot all-reduce supports only 4 or 8 ranks")
    group = SimpleNamespace(world_size=dist.get_world_size(), device_group=nccl_group)
    rank = dist.get_rank()
    for rows in (1, 2, inkling2_comm.FP32_ONESHOT_MAX_TOKENS):
        generator = torch.Generator().manual_seed(100 * rank + rows)
        x = torch.randn((rows, _HIDDEN_SIZE), generator=generator).to(_device())
        ref = inkling2_comm.multicast_all_reduce_input(group, x.shape, torch.float32)
        ref.copy_(x)
        buffer = inkling2_comm.oneshot_all_reduce_input(
            group, rows, _HIDDEN_SIZE, torch.float32, tag="test_f32"
        )
        assert buffer is not None
        buffer.copy_(x)
        torch.cuda.synchronize()
        dist.barrier()
        expected = inkling2_comm.multicast_all_reduce(ref, group).clone()
        out = inkling2_comm.oneshot_all_reduce(buffer, group, tag="test_f32")
        torch.cuda.synchronize()
        torch.testing.assert_close(out, expected, rtol=0, atol=0)
    rows = inkling2_comm.FP32_ONESHOT_MAX_TOKENS + 1
    assert (
        inkling2_comm.oneshot_all_reduce_input(
            group, rows, _HIDDEN_SIZE, torch.float32, tag="test_f32"
        )
        is None
    )


@torch.inference_mode()
def test_inkling2_non_multicast_all_reduce_fallback(monkeypatch):
    _init_world()
    world_group = get_parallel().world_group
    rank = dist.get_rank()
    tag = "test_no_mc_fallback"
    group_name = world_group.device_group.group_name
    monkeypatch.setattr(inkling2_comm, "supports_multicast", lambda *a, **kw: False)
    inkling2_comm._ONESHOT.pop((group_name, _HIDDEN_SIZE, tag), None)
    try:
        assert (
            inkling2_comm.oneshot_all_reduce_input(
                world_group, 2, _HIDDEN_SIZE, torch.bfloat16, tag=tag
            )
            is None
        )
        no_comm_group = SimpleNamespace(
            world_size=world_group.world_size,
            cpu_group=world_group.cpu_group,
            device_group=world_group.device_group,
            device=world_group.device,
            torch_symm_mem_comm=None,
            all_reduce=world_group.all_reduce,
            all_gather=world_group.all_gather,
        )
        for dtype in (torch.bfloat16, torch.float32):
            for rows in (1, 128):
                x = torch.full(
                    (rows, _HIDDEN_SIZE),
                    float(rank + 1),
                    dtype=dtype,
                    device=_device(),
                )
                expected = x.clone()
                dist.all_reduce(expected, group=world_group.device_group)
                out = inkling2_comm.all_reduce(x, no_comm_group, multicast=True)
                torch.testing.assert_close(out, expected, rtol=0, atol=0)
    finally:
        inkling2_comm._ONESHOT.pop((group_name, _HIDDEN_SIZE, tag), None)


@torch.inference_mode()
def test_all_reduce_push():
    _require_sm100()
    comm = _init_comm()
    rank = dist.get_rank()
    generator = torch.Generator().manual_seed(10 + rank)
    x = torch.randint(
        0,
        16,
        (_HIDDEN_SIZE,),
        generator=generator,
        dtype=torch.bfloat16,
    ).to(_device())
    residual = (
        torch.arange(_HIDDEN_SIZE, dtype=torch.int32, device=_device())
        .remainder_(7)
        .to(torch.bfloat16)
    )
    expected = x.clone()
    _, nccl_group = _init_world()
    dist.all_reduce(expected, group=nccl_group)
    expected += residual

    _push_res(comm, x, residual)
    torch.cuda.synchronize()
    torch.testing.assert_close(x, expected, rtol=0, atol=0)


@torch.inference_mode()
def test_sequence_parallel_collectives():
    _require_sm100()
    comm = _init_comm()
    rank, world_size = dist.get_rank(), comm.world_size
    local_tokens = 2
    generator = torch.Generator(device="cuda").manual_seed(20 + rank)
    reduce_input = torch.randn(
        world_size * local_tokens,
        _HIDDEN_SIZE,
        generator=generator,
        device=_device(),
        dtype=torch.bfloat16,
    )
    residual = torch.randn(
        local_tokens,
        _HIDDEN_SIZE,
        generator=torch.Generator(device="cuda").manual_seed(21),
        device=_device(),
        dtype=torch.bfloat16,
    )
    expected_reduce = reduce_input.float()
    _, nccl_group = _init_world()
    dist.all_reduce(expected_reduce, group=nccl_group)
    lo = rank * local_tokens
    expected_reduce = (expected_reduce[lo : lo + local_tokens] + residual.float()).to(
        torch.bfloat16
    )
    reduce_output = torch.empty_like(expected_reduce)
    sp_collective.reduce_scatter_res(
        world_size,
        reduce_input,
        reduce_output,
        residual,
        tuning=_SP_TUNING,
    )

    gather_input = torch.randn(
        local_tokens,
        _HIDDEN_SIZE,
        generator=generator,
        device=_device(),
        dtype=torch.bfloat16,
    )
    expected_gather = torch.empty(
        world_size * local_tokens,
        _HIDDEN_SIZE,
        device=_device(),
        dtype=torch.bfloat16,
    )
    dist.all_gather_into_tensor(
        expected_gather,
        gather_input,
        group=nccl_group,
    )
    gather_output = torch.empty_like(expected_gather)
    sp_collective.all_gather(
        world_size,
        gather_input,
        gather_output,
        tuning=_SP_TUNING,
    )
    torch.cuda.synchronize()

    torch.testing.assert_close(reduce_output, expected_reduce, rtol=2e-2, atol=3e-2)
    torch.testing.assert_close(gather_output, expected_gather, rtol=0, atol=0)


@cache_once
def _gemm_ag_operands():
    generator = torch.Generator().manual_seed(30)
    max_tokens = max(_GEMM_AG_NUM_TOKENS)
    x = (torch.randn(max_tokens, gemm_ag.K, generator=generator) * 0.05).to(
        torch.bfloat16
    )
    weight = (torch.randn(gemm_ag.N, gemm_ag.K, generator=generator) * 0.05).to(
        torch.bfloat16
    )
    b = torch.randn(max_tokens, gemm_ag.N, generator=generator).to(torch.bfloat16)
    c = torch.randn(max_tokens, gemm_ag.N, generator=generator).to(torch.bfloat16)
    return tuple(t.to(_device()) for t in (x, weight, b, c))


@pytest.mark.parametrize("with_c", [False, True])
@pytest.mark.parametrize("num_tokens", _GEMM_AG_NUM_TOKENS)
@torch.inference_mode()
def test_gemm_all_gather(num_tokens, with_c):
    _require_sm100()
    world_size = int(os.environ["WORLD_SIZE"])
    if world_size not in gemm_ag.WORLD_SIZES:
        pytest.skip(f"Kimi K3 gemm_ag is built for TP{gemm_ag.WORLD_SIZES}")
    _init_comm()
    _, nccl_group = _init_world()
    x, weight, b, c = _gemm_ag_operands()
    x, b = x[:num_tokens], b[:num_tokens]
    c = c[:num_tokens] if with_c else None
    output = torch.empty(num_tokens, gemm_ag.N, device=_device(), dtype=torch.bfloat16)

    if num_tokens <= gemm_ag.GEMV_MAX_TOKENS:
        expected = x.float() @ weight.float().t() + b.float()
        if c is not None:
            expected += c.float()
        gemm_ag.gemm_ag_up_proj(world_size, x, weight, b, c, output)
        torch.cuda.synchronize()
        torch.testing.assert_close(
            output, expected.to(torch.bfloat16), rtol=3e-2, atol=3e-2
        )

    # Slice GEMM + gather: exact against the slices gathered by NCCL, with the
    # replicated tail's bf16(bf16(up_proj + b) + c) rounding.
    rows = gemm_ag.N // world_size
    rank = dist.get_rank()
    local = torch.nn.functional.linear(x, weight[rank * rows : (rank + 1) * rows])
    slices = torch.empty(
        world_size, num_tokens, rows, device=_device(), dtype=torch.bfloat16
    )
    dist.all_gather_into_tensor(slices, local, group=nccl_group)
    expected = slices.permute(1, 0, 2).reshape(num_tokens, gemm_ag.N) + b
    if c is not None:
        expected = expected + c
    for _ in range(3):  # each round flips the push-plane phase
        output.fill_(float("nan"))
        gemm_ag.gather_add3(world_size, local, b, c, output)
        torch.cuda.synchronize()
        torch.testing.assert_close(output, expected, rtol=0, atol=0)


@torch.inference_mode()
def test_attention_residual_direct_all_gather():
    _require_sm100()
    comm = _init_comm()
    rank, local_tokens, num_bank_rows = dist.get_rank(), 2, 3
    generator = torch.Generator(device="cuda").manual_seed(50 + rank)
    prefix = torch.randn(
        local_tokens,
        _HIDDEN_SIZE,
        generator=generator,
        device=_device(),
        dtype=torch.bfloat16,
    )
    bank = torch.randn(
        local_tokens,
        num_bank_rows + 1,
        _HIDDEN_SIZE,
        generator=generator,
        device=_device(),
        dtype=torch.bfloat16,
    )
    combine_weight = torch.linspace(
        -0.01, 0.01, _HIDDEN_SIZE, device=_device(), dtype=torch.bfloat16
    )
    output_weight = torch.linspace(
        1.25, 0.75, _HIDDEN_SIZE, device=_device(), dtype=torch.bfloat16
    )
    local_reference = torch.empty_like(prefix)
    attn_res.attn_res_fused_tma(
        prefix,
        bank.clone(),
        combine_weight,
        output_weight,
        local_reference,
        num_bank_rows,
        1e-6,
    )
    full_reference = torch.empty(
        comm.world_size * local_tokens,
        _HIDDEN_SIZE,
        device=_device(),
        dtype=torch.bfloat16,
    )
    _, nccl_group = _init_world()
    dist.all_gather_into_tensor(
        full_reference,
        local_reference,
        group=nccl_group,
    )

    output, handle, multicast_ptr = _symmetric_tensor(tuple(full_reference.shape))
    attn_res_collective.attn_res_fused_direct_ag(
        comm.world_size,
        prefix,
        bank,
        combine_weight,
        output_weight,
        output,
        num_bank_rows,
        1e-6,
        output_mc_ptr=multicast_ptr,
        max_blocks=4,
    )
    torch.cuda.synchronize()
    torch.testing.assert_close(output, full_reference, rtol=2e-2, atol=3e-2)
    assert handle is not None


@pytest.mark.parametrize(
    "num_tokens,num_bank_rows,with_residual",
    [
        (1, 1, True),
        (16, 3, False),
        (17, 4, True),
        (80, 8, True),
        (81, 3, False),
    ],
)
@torch.inference_mode()
def test_attention_residual_lamport_all_reduce(
    num_tokens, num_bank_rows, with_residual
):
    _require_sm100()
    comm = _init_comm()
    local = torch.Generator(device="cuda").manual_seed(60 + dist.get_rank())
    shared = torch.Generator(device="cuda").manual_seed(60)
    shape = (num_tokens, _HIDDEN_SIZE)
    residual = (
        torch.randn(shape, generator=shared, device=_device(), dtype=torch.bfloat16)
        if with_residual
        else None
    )
    # Allocate NB=8 slots (matching production) so nvb < NB exercises stride_bm.
    bank = torch.randn(
        (num_tokens, attn_res._MAX_BANK_ROWS, _HIDDEN_SIZE),
        generator=shared,
        device=_device(),
        dtype=torch.bfloat16,
    )
    combine_weight = torch.linspace(
        -0.01, 0.01, _HIDDEN_SIZE, device=_device(), dtype=torch.bfloat16
    )
    output_weight = torch.linspace(
        1.25, 0.75, _HIDDEN_SIZE, device=_device(), dtype=torch.bfloat16
    )
    _, nccl_group = _init_world()
    out = torch.empty(shape, device=_device(), dtype=torch.bfloat16)
    prefix = torch.empty(shape, device=_device(), dtype=torch.bfloat16)
    out_ref = torch.empty_like(out)
    # Three calls with fresh inputs and NaN-poisoned outputs cover both push
    # epochs, slot reuse, and missing Lamport clears.
    for _ in range(3):
        x = torch.randn(shape, generator=local, device=_device(), dtype=torch.bfloat16)
        summed = x.float()
        dist.all_reduce(summed, group=nccl_group)
        prefix_ref = (
            (summed.bfloat16().float() + residual.float()).bfloat16()
            if residual is not None
            else summed.bfloat16()
        )
        attn_res.attn_res_fused_tma(
            prefix_ref,
            bank,
            combine_weight,
            output_weight,
            out_ref,
            num_bank_rows,
            1e-6,
        )
        out.fill_(float("nan"))
        prefix.fill_(float("nan"))
        attn_res_collective.attn_res_fused_lamport(
            comm.world_size,
            x,
            residual,
            bank,
            combine_weight,
            output_weight,
            out,
            prefix,
            num_bank_rows,
            1e-6,
        )
        torch.cuda.synchronize()
        torch.testing.assert_close(prefix, prefix_ref)
        torch.testing.assert_close(out, out_ref, rtol=2e-2, atol=3e-2)


@pytest.mark.parametrize(
    "num_tokens,num_bank_rows,with_residual,inplace",
    [
        (1, 1, True, True),
        (17, 6, False, True),
        (136, 4, True, True),
        (320, 8, True, True),
        (512, 6, True, False),
        (4096, 8, True, True),
    ],
)
@torch.inference_mode()
def test_attention_residual_pull_all_reduce(
    num_tokens, num_bank_rows, with_residual, inplace
):
    _require_sm100()
    comm = _init_comm()
    local = torch.Generator(device="cuda").manual_seed(70 + dist.get_rank())
    shared = torch.Generator(device="cuda").manual_seed(70)
    shape = (num_tokens, _HIDDEN_SIZE)
    residual = (
        torch.randn(shape, generator=shared, device=_device(), dtype=torch.bfloat16)
        if with_residual
        else None
    )
    bank = torch.randn(
        (num_tokens, attn_res._MAX_BANK_ROWS, _HIDDEN_SIZE),
        generator=shared,
        device=_device(),
        dtype=torch.bfloat16,
    )
    combine_weight = torch.linspace(
        -0.01, 0.01, _HIDDEN_SIZE, device=_device(), dtype=torch.bfloat16
    )
    output_weight = torch.linspace(
        1.25, 0.75, _HIDDEN_SIZE, device=_device(), dtype=torch.bfloat16
    )
    x_sym, x_handle, x_mc = _symmetric_tensor(shape)
    if inplace:
        pref_sym, pref_handle, pref_mc = x_sym, x_handle, x_mc
    else:
        pref_sym, pref_handle, pref_mc = _symmetric_tensor(shape)
    out = torch.empty(shape, device=_device(), dtype=torch.bfloat16)
    out_ref = torch.empty_like(out)

    for _ in range(3):
        x_orig = torch.randn(
            shape, generator=local, device=_device(), dtype=torch.bfloat16
        )
        # Hardware-identical reference: nvlink_comm.all_reduce_pull + attn_res_fused_tma.
        x_sym.copy_(x_orig)
        torch.cuda.synchronize()
        nvlink_comm.all_reduce_pull(
            comm.obj,
            _rows(x_sym),
            _rows(x_sym),
            _rows(residual),
            in_mc_ptr=x_mc,
            out_mc_ptr=x_mc,
            num_unroll=4,
            num_blocks_hint=0,
        )
        prefix_ref = x_sym.clone()
        attn_res.attn_res_fused_tma(
            prefix_ref,
            bank,
            combine_weight,
            output_weight,
            out_ref,
            num_bank_rows,
            1e-6,
        )

        x_sym.copy_(x_orig)
        if not inplace:
            pref_sym.fill_(float("nan"))
        out.fill_(float("nan"))
        torch.cuda.synchronize()
        attn_res_collective.attn_res_fused_pull_ar(
            comm.world_size,
            x_sym,
            residual,
            bank,
            combine_weight,
            output_weight,
            out,
            pref_sym,
            num_bank_rows,
            1e-6,
            input_mc_ptr=x_mc,
            prefix_mc_ptr=pref_mc,
        )
        torch.cuda.synchronize()
        assert torch.equal(pref_sym, prefix_ref)
        torch.testing.assert_close(out, out_ref, rtol=2e-2, atol=3e-2)
    assert x_handle is not None and pref_handle is not None


def test_attention_residual_pull_all_reduce_cuda_graph():
    _require_sm100()
    comm = _init_comm()
    num_tokens, num_bank_rows = 320, 8
    shape = (num_tokens, _HIDDEN_SIZE)
    local = torch.Generator(device="cuda").manual_seed(80 + dist.get_rank())
    shared = torch.Generator(device="cuda").manual_seed(80)
    x_orig = torch.randn(shape, generator=local, device=_device(), dtype=torch.bfloat16)
    residual = torch.randn(
        shape, generator=shared, device=_device(), dtype=torch.bfloat16
    )
    bank = torch.randn(
        (num_tokens, attn_res._MAX_BANK_ROWS, _HIDDEN_SIZE),
        generator=shared,
        device=_device(),
        dtype=torch.bfloat16,
    )
    combine_weight = torch.linspace(
        -0.01, 0.01, _HIDDEN_SIZE, device=_device(), dtype=torch.bfloat16
    )
    output_weight = torch.linspace(
        1.25, 0.75, _HIDDEN_SIZE, device=_device(), dtype=torch.bfloat16
    )
    x_sym, x_handle, x_mc = _symmetric_tensor(shape)
    out = torch.empty(shape, device=_device(), dtype=torch.bfloat16)

    # Warmup outside capture.
    x_sym.copy_(x_orig)
    attn_res_collective.attn_res_fused_pull_ar(
        comm.world_size,
        x_sym,
        residual,
        bank,
        combine_weight,
        output_weight,
        out,
        x_sym,
        num_bank_rows,
        1e-6,
        input_mc_ptr=x_mc,
    )
    torch.cuda.synchronize()
    prefix_ref, out_ref = x_sym.clone(), out.clone()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        x_sym.copy_(x_orig)
        attn_res_collective.attn_res_fused_pull_ar(
            comm.world_size,
            x_sym,
            residual,
            bank,
            combine_weight,
            output_weight,
            out,
            x_sym,
            num_bank_rows,
            1e-6,
            input_mc_ptr=x_mc,
        )
    for _ in range(20):
        graph.replay()
    torch.cuda.synchronize()
    assert torch.equal(x_sym, prefix_ref)
    assert torch.equal(out, out_ref)
    assert x_handle is not None


@pytest.mark.parametrize("num_tokens", [320, 4096])
@torch.inference_mode()
def test_attention_residual_pull_all_reduce_concurrent_stream_overlap(num_tokens):
    """Stress the 8-SM headroom of attn_res_fused_pull_ar under concurrent
    side-stream (`alt_stream`) GEMMs so co-resident Role-A / Role-B CTAs never
    deadlock when another stream occupies SMs."""
    _require_sm100()
    comm = _init_comm()
    num_bank_rows = 8
    shape = (num_tokens, _HIDDEN_SIZE)
    local = torch.Generator(device="cuda").manual_seed(90 + dist.get_rank())
    shared = torch.Generator(device="cuda").manual_seed(90)
    x_orig = torch.randn(shape, generator=local, device=_device(), dtype=torch.bfloat16)
    residual = torch.randn(
        shape, generator=shared, device=_device(), dtype=torch.bfloat16
    )
    bank = torch.randn(
        (num_tokens, attn_res._MAX_BANK_ROWS, _HIDDEN_SIZE),
        generator=shared,
        device=_device(),
        dtype=torch.bfloat16,
    )
    combine_weight = torch.linspace(
        -0.01, 0.01, _HIDDEN_SIZE, device=_device(), dtype=torch.bfloat16
    )
    output_weight = torch.linspace(
        1.25, 0.75, _HIDDEN_SIZE, device=_device(), dtype=torch.bfloat16
    )
    side_a = torch.randn(
        (512, 2048), generator=local, device=_device(), dtype=torch.bfloat16
    )
    side_b = torch.randn(
        (2048, 512), generator=local, device=_device(), dtype=torch.bfloat16
    )
    alt_stream = torch.cuda.Stream(device=_device())

    x_sym, x_handle, x_mc = _symmetric_tensor(shape)
    out = torch.empty(shape, device=_device(), dtype=torch.bfloat16)

    x_sym.copy_(x_orig)
    torch.cuda.synchronize()
    attn_res_collective.attn_res_fused_pull_ar(
        comm.world_size,
        x_sym,
        residual,
        bank,
        combine_weight,
        output_weight,
        out,
        x_sym,
        num_bank_rows,
        1e-6,
        input_mc_ptr=x_mc,
    )
    torch.cuda.synchronize()
    prefix_ref, out_ref = x_sym.clone(), out.clone()
    side_ref = side_a @ side_b

    for _ in range(10):
        x_sym.copy_(x_orig)
        out.fill_(float("nan"))
        ready = torch.cuda.Event()
        ready.record()
        with torch.cuda.stream(alt_stream):
            alt_stream.wait_event(ready)
            for _ in range(4):
                side_out = side_a @ side_b
        attn_res_collective.attn_res_fused_pull_ar(
            comm.world_size,
            x_sym,
            residual,
            bank,
            combine_weight,
            output_weight,
            out,
            x_sym,
            num_bank_rows,
            1e-6,
            input_mc_ptr=x_mc,
        )
        torch.cuda.current_stream().wait_stream(alt_stream)
        torch.cuda.synchronize()
        assert torch.equal(x_sym, prefix_ref)
        torch.testing.assert_close(out, out_ref, rtol=2e-2, atol=3e-2)
        torch.testing.assert_close(side_out, side_ref, rtol=1e-2, atol=1e-2)
    assert x_handle is not None


def _precompile(num_gpus):
    cap = torch.cuda.get_device_capability() if torch.cuda.is_available() else (0, 0)
    has_sm100 = cap >= (10, 0) and cap[0] != 12
    for world_size in num_gpus:
        nvlink_comm._jit_push_module(torch.bfloat16, world_size)
        sp_collective._jit_module(world_size)
        if world_size in gemm_ag.WORLD_SIZES:
            gemm_ag._jit_module(world_size)
        if has_sm100:
            for two_shot, cluster_size in ((False, 4), (True, 4), (True, 1)):
                attn_res._jit_fused_lamport_module(world_size, two_shot, cluster_size)
    if has_sm100:
        for cfg in ((4, 1, 200), (5, 1, 200)):
            attn_res._jit_fused_tma_module(*cfg)


if __name__ == "__main__":
    multigpu_pytest_main(
        __name__,
        __file__,
        num_gpus=(2, 4, 8),
        pre_launch_fn=_precompile,
    )
