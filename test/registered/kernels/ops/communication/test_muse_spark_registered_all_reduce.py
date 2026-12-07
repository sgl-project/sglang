"""Muse Spark all-reduces on registered buffers (TP4, gfx950, aiter communicator in copy-in mode): the registered
all-reduce writes the bits of the TP group's copy-in all-reduce, eager and under graph replay; a row-parallel linear
on the pair writes the bits of the layer's GEMM + all-reduce (also through the copy-in fallback when aiter's tgemm
takes no ``out``); the pair stays off in register-for-capture mode; and a
result is overwritten by the pair's next call."""

import os
from unittest import mock

import pytest
import torch
from torch import nn

from sglang.srt.distributed.parallel_state import (
    destroy_distributed_environment,
    destroy_model_parallel,
    get_tp_group,
    init_distributed_environment,
    initialize_model_parallel,
)
from sglang.srt.runtime_context import reset_context
from sglang.srt.utils import is_gfx95_supported, is_hip
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.kernels.utils import multigpu_pytest_main
from sglang.test.test_utils import publish_build_topology

register_amd_ci(est_time=60, stage="base-c", runner_config="large-8-gpu-amd-mi35x")
pytestmark = pytest.mark.skipif(
    not is_hip() or "LOCAL_RANK" not in os.environ,
    reason="run through the four-GPU entry point",
)

H = 8192
ROWS = [1, 8, 64, 160, 512, 1024]


@pytest.fixture(scope="module")
def group():
    """The TP4 group the server builds, with the aiter communicator staging captured inputs (copy-in mode)."""
    rank, world = int(os.environ["LOCAL_RANK"]), int(os.environ["WORLD_SIZE"])
    if not is_gfx95_supported() or world != 4:
        pytest.skip("requires a gfx950 group of four GPUs")
    torch.cuda.set_device(rank)
    torch.cuda.set_stream(torch.cuda.Stream())
    init_distributed_environment(
        world_size=world, rank=rank, local_rank=rank, backend="nccl"
    )
    publish_build_topology(tp_size=world, world_rank=rank, moe_runner_backend="aiter")
    initialize_model_parallel()
    tp = get_tp_group()
    # The server reaches copy-in mode through expandable segments; the host opt-out reaches the same capture path.
    tp.ca_comm.enable_register_for_capturing = False
    yield tp
    destroy_model_parallel()
    destroy_distributed_environment()
    reset_context()


@pytest.fixture(scope="module")
def pair(group):
    from sglang.srt.layers.communication.muse_spark_registered_all_reduce import (
        registered_pair,
    )

    ar = registered_pair("test", H, torch.device("cuda", torch.cuda.current_device()))
    assert ar.ca is not None, "the TP group's communicator took no registered buffers"
    return ar


@pytest.fixture(scope="module")
def linears(group):
    """Row-parallel linears with the TP4 attention O / draft O and draft down shapes, on the server's GEMM routes."""
    from sglang.kernels.ops.gemm.bf16_tiled_small_m_gemm import LAYOUT
    from sglang.srt.layers.linear import RowParallelLinear
    from sglang.srt.layers.quantization.unquant import (
        register_gfx950_unquantized_gemm_shapes,
    )

    # The shapes the Muse Spark model opts in before its weights load.
    register_gfx950_unquantized_gemm_shapes(
        tiled_weights=tuple(LAYOUT), rowmajor_weights=((8192, 2048), (8192, 1024))
    )
    out = []
    for k in (2048, 7168):
        layer = RowParallelLinear(
            k * group.world_size, H, bias=False, params_dtype=torch.bfloat16
        ).cuda()
        with torch.no_grad():
            layer.weight.copy_(torch.randn_like(layer.weight) * 0.02)
        layer.quant_method.process_weights_after_loading(layer)
        out.append(layer)
    return out


def _inputs(rows, seed, cols=H):
    rank = get_tp_group().rank_in_group
    g = torch.Generator(device="cuda").manual_seed(seed * 101 + rank)
    return torch.randn(rows, cols, device="cuda", generator=g).to(torch.bfloat16)


def _bits(t):
    return t.contiguous().view(torch.int16)


@pytest.mark.parametrize("rows", ROWS)
def test_registered_matches_copy_in(group, pair, rows):
    assert pair.takes(rows)
    x = _inputs(rows, seed=rows)
    ref = group.all_reduce(x.clone())
    pair.inp[:rows].copy_(x)
    got = pair.all_reduce(rows)
    assert torch.equal(_bits(got), _bits(ref))

    src = torch.empty_like(x)

    def copy_in():
        return group.all_reduce(src.clone())

    def registered():
        pair.inp[:rows].copy_(src)
        return pair.all_reduce(rows).clone()

    graphs = []
    for run in (copy_in, registered):
        graph = torch.cuda.CUDAGraph()
        with group.graph_capture() as capture:
            run()
            with torch.cuda.graph(graph, stream=capture.stream):
                out = run()
        graphs.append((graph, out))
    for seed in range(3):
        src.copy_(_inputs(rows, seed=1000 + seed))
        for graph, _ in graphs:
            graph.replay()
        torch.cuda.synchronize()
        assert torch.equal(_bits(graphs[0][1]), _bits(graphs[1][1])), seed


def test_linear_matches_layer(group, pair, linears):
    """``apply(out=)`` writes ``out`` exactly when its route takes caller storage, with ``apply``'s bits, and leaves
    it untouched otherwise; the pair's linear reproduces the layer's GEMM + all-reduce either way."""
    claimed = 0
    for layer in linears:
        n, k = layer.weight.shape
        for rows in ROWS + [24, 128, 256]:
            x = _inputs(rows, seed=rows, cols=k)
            y = layer.quant_method.apply(layer, x)
            out = torch.full((rows, n), float("nan"), device="cuda", dtype=x.dtype)
            got = layer.quant_method.apply(layer, x, out=out)
            assert torch.equal(_bits(got), _bits(y)), (k, rows)
            if got is out:
                claimed += 1
            else:
                assert out.isnan().all(), (k, rows)
            ref, _ = layer(x)
            assert torch.equal(_bits(pair.linear(layer, x)), _bits(ref)), (k, rows)
    assert claimed > 0


def test_tgemm_without_out_falls_back(group, pair, linears):
    """On an aiter whose ``TunedGemm.mm`` has no ``out``, the tgemm route declines ``out``: ``out`` is untouched and
    the pair's linear falls back to the copy-in all-reduce of the GEMM's own result, with the layer's bits."""
    from sglang.srt.layers.quantization import unquant

    real, calls = unquant.tgemm, []

    class Spy:
        def mm(self, *args, **kwargs):
            calls.append(kwargs)
            return real.mm(*args, **kwargs)

    routed = 0
    with mock.patch.object(unquant, "_tgemm_takes_out", False):
        for layer in linears:
            n, k = layer.weight.shape
            for rows in ROWS + [24, 128, 256]:
                x = _inputs(rows, seed=rows, cols=k)
                ref, _ = layer(x)
                calls.clear()
                with mock.patch.object(unquant, "tgemm", Spy()):
                    out = torch.full(
                        (rows, n), float("nan"), device="cuda", dtype=x.dtype
                    )
                    got = layer.quant_method.apply(layer, x, out=out)
                    if not calls:
                        continue
                    routed += 1
                    assert "out" not in calls[0] and got is not out, (k, rows)
                    assert out.isnan().all(), (k, rows)
                    y = pair.linear(layer, x)
                assert y.data_ptr() != pair.out.data_ptr(), (k, rows)
                assert torch.equal(_bits(y), _bits(ref)), (k, rows)
    assert routed > 0


def test_register_for_capture_mode_declines(group, linears):
    """Without copy-in there is no copy to remove: nothing is allocated and the layers keep their own path."""
    from sglang.srt.layers.communication import muse_spark_registered_all_reduce as m

    device = torch.device("cuda", torch.cuda.current_device())
    on, off = nn.Module(), nn.Module()
    on.registered_ar = off.registered_ar = None
    m.attach(owner="mode_on", targets=[(on, linears[0])], hidden=H, device=device)
    assert on.registered_ar is not None
    live = len(m._live)
    group.ca_comm.enable_register_for_capturing = True
    try:
        m.attach(owner="mode_off", targets=[(off, linears[0])], hidden=H, device=device)
    finally:
        group.ca_comm.enable_register_for_capturing = False
    assert off.registered_ar is None
    assert m.registered_pair("mode_off", H, device).ca is None
    assert len(m._live) == live


def test_result_valid_until_next_call(pair, linears):
    """A result is a view of the pair's output buffer: the pair's next call overwrites it."""
    layer = linears[0]
    k = layer.weight.shape[1]
    first = pair.linear(layer, _inputs(256, seed=1, cols=k))
    kept = first.clone()
    second = pair.linear(layer, _inputs(256, seed=2, cols=k))
    assert first.data_ptr() == second.data_ptr() == pair.out.data_ptr()
    assert torch.equal(_bits(first), _bits(second))
    assert not torch.equal(_bits(first), _bits(kept))


if __name__ == "__main__":
    multigpu_pytest_main(__name__, __file__, num_gpus=(4,))
