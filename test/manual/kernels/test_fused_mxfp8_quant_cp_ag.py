"""Multi-GPU bit-parity and CUDA-graph replay test for fused_mxfp8_quant_cp_ag."""

from __future__ import annotations

import socket

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from sglang.kernels.ops.communication.all_reduce import PullPlane
from sglang.kernels.ops.communication.fused_mxfp8_quant_cp_ag import (
    fused_mxfp8_quant_cp_ag,
    get_fused_mxfp8_quant_cp_ag_module,
    is_supported_arch,
)
from sglang.srt.distributed.device_communicators.symm_workspace import SymmetricBuffer

_HIDDEN, _TOP_K, _MAX_TOKENS, _SEM_BYTES = 6144, 8, 16384, 64 * 128


def _all_gather(local: torch.Tensor) -> torch.Tensor:
    out = torch.empty(
        (dist.get_world_size(), *local.shape), dtype=local.dtype, device=local.device
    )
    dist.all_gather_into_tensor(out, local)
    return out.flatten(0, 1)


def _inputs(rows: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    x = torch.randn((rows, _HIDDEN), dtype=torch.bfloat16, device="cuda") * 2.5
    x[0, :32], x[0, 32:64], x[0, 64:96], x[0, 96:128] = 0, 448, -1e-4, 1e-6
    weights = torch.rand((rows, _TOP_K), dtype=torch.float32, device="cuda")
    ids = torch.randint(0, 256, (rows, _TOP_K), dtype=torch.int32, device="cuda")
    return x, weights, ids


def _worker(rank: int, world: int, port: int) -> None:
    from sglang.srt.layers.quantization.fp8_utils import flashinfer_mxfp8_quantize

    device = torch.device("cuda", rank)
    torch.cuda.set_device(device)
    torch.manual_seed(1700 + rank)
    dist.init_process_group(
        "nccl", init_method=f"tcp://127.0.0.1:{port}", rank=rank, world_size=world
    )
    cpu_group = dist.new_group(backend="gloo")
    sizes = (
        _MAX_TOKENS * _HIDDEN,
        _MAX_TOKENS * (_HIDDEN // 32),
        _MAX_TOKENS * _TOP_K * 4,
        _MAX_TOKENS * _TOP_K * 4,
    )
    buf = SymmetricBuffer(cpu_group, device, _SEM_BYTES + sum(sizes))
    plane = PullPlane(
        rank,
        world,
        workspaces=[s[_SEM_BYTES:] for s in buf.slabs],
        semaphores=[s[:_SEM_BYTES].view(-1, 128) for s in buf.slabs],
    )
    q_buf, sf_buf, tw_buf, ti_buf = buf.slabs[rank][_SEM_BYTES:].split(sizes)
    outputs = (
        q_buf.view(torch.float8_e4m3fn).view(_MAX_TOKENS, _HIDDEN),
        sf_buf.view(_MAX_TOKENS, _HIDDEN // 32),
        tw_buf.view(torch.float32).view(_MAX_TOKENS, _TOP_K),
        ti_buf.view(torch.int32).view(_MAX_TOKENS, _TOP_K),
    )
    try:
        get_fused_mxfp8_quant_cp_ag_module(world)
        rows_global = 1024
        rows_local = rows_global // world
        with torch.cuda.stream(torch.cuda.Stream(device=device)):
            x, weights, ids = _inputs(rows_local)
            fused_mxfp8_quant_cp_ag(x, weights, ids, plane)
            torch.cuda.synchronize(device)

            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                fused_mxfp8_quant_cp_ag(x, weights, ids, plane)

            for step in range(8):
                nx, nw, ni = _inputs(rows_local)
                x.copy_(nx)
                weights.copy_(nw)
                ids.copy_(ni)
                graph.replay()
                ref_q, ref_sf = flashinfer_mxfp8_quantize(x, False)
                ref_sf = ref_sf.view(torch.uint8).view(rows_local, -1)
                for out_t, local_t in zip(outputs, (ref_q, ref_sf, weights, ids)):
                    assert torch.equal(
                        out_t[:rows_global].view(torch.uint8),
                        _all_gather(local_t.view(torch.uint8)),
                    ), f"mismatch at step={step}"
                outputs[3][:rows_global].fill_(-1)
        torch.cuda.synchronize(device)
    finally:
        buf.close()
        dist.destroy_process_group()


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.device_count() < 2
    or not is_supported_arch(),
    reason="Requires >=2 SM100/SM103 CUDA GPUs",
)
def test_multigpu_parity_and_cuda_graph():
    world = max(w for w in (2, 4, 8) if w <= torch.cuda.device_count())
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    mp.spawn(_worker, args=(world, port), nprocs=world, join=True)
