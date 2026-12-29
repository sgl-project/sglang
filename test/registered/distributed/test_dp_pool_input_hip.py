"""MoE combine and FFN-input RMSNorm written into aiter's input pool
must reduce-scatter / all-gather bit-identically to the copy-in path, eagerly and in a graph.

8 gfx950 ranks (DP attention 8, TP 8, MAX_LEN padding); the test spawns them itself.
"""

import multiprocessing
import os
import socket
import time
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.utils import is_gfx95_supported
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=30, stage="base-c", runner_config="large-8-gpu-amd-mi35x")

WORLD_SIZE = 8
HIDDEN = 6144
GRAPH_CALLS = 3


def _get_open_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("", 0))
        return sock.getsockname()[1]


def _replay_in_graph(fn, ca_comm):
    fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with ca_comm.capture():
        with torch.cuda.graph(graph):
            for _ in range(GRAPH_CALLS):
                fn()
    graph.replay()
    torch.cuda.synchronize()


def _check_rows(rows: int) -> None:
    from sglang.srt.distributed.parallel_state_rocm import is_aiter_input_pool
    from sglang.srt.layers.dp_attention import (
        DpPaddingMode,
        set_dp_buffer_len,
    )
    from sglang.srt.layers.dp_attention_hip import dp_gather_pool_view, norm_output_into
    from sglang.srt.layers.layernorm import RMSNorm
    from sglang.srt.layers.quantization.mxfp4_flashinfer_trtllm_moe import (
        maybe_fuse_routed_scale_and_shared_add,
    )
    from sglang.srt.runtime_context import get_parallel

    group = get_parallel().tp_group
    ca_comm = group.ca_comm
    assert ca_comm is not None and not ca_comm.disabled
    set_dp_buffer_len(rows * WORLD_SIZE, rows, True, [rows] * WORLD_SIZE)
    fb = SimpleNamespace(dp_padding_mode=DpPaddingMode.MAX_LEN)
    experts = SimpleNamespace(quant_method=None)
    norm = RMSNorm(HIDDEN).cuda().to(torch.bfloat16)
    gen = torch.Generator(device="cuda").manual_seed(11 + group.rank_in_group)
    shape_g, shape_l = (rows * WORLD_SIZE, HIDDEN), (rows, HIDDEN)
    routed = torch.randn(shape_g, generator=gen, device="cuda").bfloat16()
    shared = torch.randn(shape_g, generator=gen, device="cuda").bfloat16()
    attn_out = torch.randn(shape_l, generator=gen, device="cuda").bfloat16()
    residual = torch.randn(shape_l, generator=gen, device="cuda").bfloat16()
    rs_out = torch.empty(shape_l, dtype=torch.bfloat16, device="cuda")
    ag_out = torch.empty(shape_g, dtype=torch.bfloat16, device="cuda")

    def combine():
        merged = maybe_fuse_routed_scale_and_shared_add(
            experts, routed.clone(), shared, 1.0
        )
        group.reduce_scatter_tensor(rs_out, merged)
        return merged

    def gather():
        with norm_output_into(dp_gather_pool_view(attn_out, fb)):
            normed, _ = norm(attn_out, residual)
        group.all_gather_into_tensor(ag_out, normed)
        return normed

    eager = {}
    for on in (False, True):
        with (
            nullcontext()
            if on
            else patch(
                "sglang.srt.layers.dp_attention_hip._dp_pool_input_topology",
                return_value=False,
            )
        ):
            merged = combine()
            normed = gather()
            torch.cuda.synchronize()
            assert is_aiter_input_pool(ca_comm, merged) == on
            assert is_aiter_input_pool(ca_comm, normed) == on
            eager[on] = (rs_out.clone(), ag_out.clone())
            _replay_in_graph(combine, ca_comm)
            _replay_in_graph(gather, ca_comm)
            torch.testing.assert_close(rs_out, eager[on][0], rtol=0, atol=0)
            torch.testing.assert_close(ag_out, eager[on][1], rtol=0, atol=0)
    for want, got in zip(eager[False], eager[True]):
        torch.testing.assert_close(got, want, rtol=0, atol=0)


def _run(rank: int, port: int) -> None:
    # the aiter RMSNorm path (as in ROCm serving) is picked at import
    os.environ["SGLANG_USE_AITER"] = "1"
    from sglang.srt.distributed import parallel_state as ps
    from sglang.srt.layers.dp_attention import (
        init_dp_gathered_buffer,
        initialize_dp_attention,
    )
    from sglang.srt.runtime_context import get_server_args
    from sglang.test.test_utils import publish_build_topology

    torch.cuda.set_device(rank)
    ps.set_custom_all_reduce(True)
    ps.init_distributed_environment(
        world_size=WORLD_SIZE,
        rank=rank,
        local_rank=rank,
        distributed_init_method=f"tcp://127.0.0.1:{port}",
    )
    # DSA + DP attention: aiter stages collective inputs (copy-in) in graphs too
    publish_build_topology(
        world_rank=rank,
        tp_size=WORLD_SIZE,
        attn_dp_size=WORLD_SIZE,
        ep_size=WORLD_SIZE,
        attention_backend="dsa",
        device="cuda",
    )
    ps.initialize_model_parallel()
    initialize_dp_attention(get_server_args())
    init_dp_gathered_buffer(
        SimpleNamespace(
            hf_config=SimpleNamespace(), hidden_size=HIDDEN, dtype=torch.bfloat16
        )
    )
    try:
        with torch.inference_mode():
            for rows in (1, 16):
                _check_rows(rows)
    finally:
        ps.destroy_model_parallel()
        ps.destroy_distributed_environment()


class TestDpPoolInputHip(CustomTestCase):
    @unittest.skipUnless(
        is_gfx95_supported() and torch.cuda.device_count() >= WORLD_SIZE,
        "needs eight gfx950 GPUs",
    )
    def test_pool_input_matches_copy_in(self):
        port = _get_open_port()
        context = multiprocessing.get_context("spawn")
        processes = [
            context.Process(target=_run, args=(rank, port))
            for rank in range(WORLD_SIZE)
        ]
        for process in processes:
            process.start()
        deadline = time.monotonic() + 600
        for process in processes:
            process.join(max(0, deadline - time.monotonic()))
        if any(process.is_alive() for process in processes):
            for process in processes:
                if process.is_alive():
                    process.terminate()
                    process.join()
            self.fail("DP pool-input test timed out")
        for rank, process in enumerate(processes):
            self.assertEqual(process.exitcode, 0, f"rank {rank} failed")


if __name__ == "__main__":
    unittest.main()
