"""CP4 KDA transport against gather-then-quantize, including Graph replay."""

import tempfile
import unittest
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=120, stage="nightly", runner_config="4-gpu-h100")


class TestKdaFp8Transport(CustomTestCase):
    def test_kda_fp8_transport(self):
        if torch.cuda.device_count() < 4:
            self.skipTest("requires four CUDA GPUs")
        with tempfile.TemporaryDirectory() as directory:
            rendezvous = Path(directory, "rendezvous").as_uri()
            mp.spawn(_worker, args=(rendezvous,), nprocs=4, join=True)


def _exact(actual, expected):
    assert torch.equal(
        actual.contiguous().view(torch.uint8), expected.contiguous().view(torch.uint8)
    )


def _worker(rank, rendezvous):
    torch.cuda.set_device(rank)
    from sglang.srt.distributed import parallel_state as ps
    from sglang.srt.runtime_context import get_parallel

    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=4,
        timeout=timedelta(seconds=180),
    )
    ps._WORLD = world = ps.init_world_group(list(range(4)), rank, "nccl")
    group = ps.init_model_parallel_group(
        [list(range(4))],
        rank,
        "nccl",
        use_pynccl=True,
        use_custom_allreduce=False,
        use_torch_symm_mem_allreduce=False,
        group_name="kda-fp8-test",
    )
    get_parallel().override_permanently(
        world_group=world,
        attn_cp_group=group,
        attn_cp_size=4,
        tp_size=4,
        enable_prefill_cp=True,
        enable_cp_tp_group_sharing=True,
        cp_strategy="interleave",
        attn_dp_size=1,
    )
    try:
        _check_transport(rank=rank, group=group, cpu_group=world.cpu_group)
    finally:
        group.destroy()
        ps.destroy_distributed_environment()


def _check_transport(*, rank, group, cpu_group):
    from sglang.srt.environ import envs
    from sglang.srt.models import glm5_next as model

    torch.cuda.set_stream(torch.cuda.Stream())
    torch.manual_seed(42 + rank)
    threshold = torch.cuda.get_device_properties(rank).multi_processor_count * 16
    for live, width in [
        (7, 512),
        (threshold - 1, 512),
        (threshold, 512),
        (32594, 4096),
        (32768, 4096),
    ]:
        _check_transport_case(
            rank=rank, group=group, cpu_group=cpu_group, live=live, width=width
        )
    with envs.SGLANG_OPT_GLM53_KDA_PTPC_MODULES.override("qkv_proj,f_a_proj,g_a_proj"):
        assert model._kda_cp_gathers_input()
    with envs.SGLANG_OPT_GLM53_KDA_PTPC_MODULES.override("o_proj"):
        assert not model._kda_cp_gathers_input()
    dist.barrier(group=cpu_group)


def _check_transport_case(*, rank, group, cpu_group, live, width):
    from sglang.kernels.ops.memory.interleave_rows import interleave_rows
    from sglang.kernels.ops.quantization.per_token_quant_fp8 import per_token_quant_fp8
    from sglang.srt.layers.cp import kda_fp8_transport as transport
    from sglang.srt.layers.cp.interleave import InterleaveContextParallelMetadata
    from sglang.srt.models import glm5_next as model

    local_rows = (live + 3) // 4
    shard = torch.randn((local_rows, width), dtype=torch.bfloat16, device="cuda")
    ids = rank + torch.arange(local_rows, device="cuda") * 4
    shard[ids >= live] = 96  # Nonzero physical padding must survive Graphs.
    if rank == 0:
        shard[0].zero_()
    gathered = shard.new_empty((local_rows * 4, width))
    method = model._KdaFp8LinearMethod(
        model._KdaFp8Config(is_checkpoint_fp8_serialized=False)
    )
    method._dynamic_per_token = method._in_tree_platform = True
    n = 6416 if width == 4096 else 256
    layer = SimpleNamespace(
        quant_method=method,
        weight=torch.randn((n, width), device="cuda").to(torch.float8_e4m3fn).t(),
        weight_scale=torch.ones((1, n), device="cuda"),
        output_size_per_partition=n - 1,
        bias=None,
    )
    metadata = InterleaveContextParallelMetadata(total_seq_lens=live)
    for rows in sorted({live, local_rows * 4}):
        metadata.graph_num_tokens = rows if rows != live else None

        def reference():
            group.all_gather_into_tensor(gathered, shard)
            ordered = interleave_rows(gathered, 4, rows)
            q = torch.empty_like(ordered, dtype=torch.float8_e4m3fn)
            scale = torch.empty((rows, 1), device="cuda")
            per_token_quant_fp8(ordered, q, scale)
            return q, scale, ordered

        q, scale, ordered = reference()
        actual = transport.cp_kda_fp8_all_gather(shard, 4, rows)
        _exact(actual[0], q)
        _exact(actual[1], scale)
        expected = method.apply(layer, ordered)
        projected = model._try_kda_cp_fp8_projection(
            shard, layer, metadata=metadata, cp_size=4
        )
        _exact(projected, expected)
        assert projected.shape == (rows, n - 1)
        for _ in range(3):
            transport.cp_kda_fp8_all_gather(shard, 4, rows)
        torch.cuda.synchronize()
        dist.barrier(group=cpu_group)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            actual = transport.cp_kda_fp8_all_gather(shard, 4, rows)
            graph_projected = method._apply_quantized(
                layer, actual[0], actual[1], shard.dtype
            )[..., : layer.output_size_per_partition]
        for _ in range(2):
            shard.add_(0.5)
            q, scale, ordered = reference()
            expected = method.apply(layer, ordered)
            graph.replay()
            _exact(actual[0], q)
            _exact(actual[1], scale)
            _exact(graph_projected, expected)
        graph.reset()
        if live == 7:
            compiled = torch.compile(
                transport.cp_kda_fp8_all_gather, backend="eager", fullgraph=True
            )
            actual = compiled(shard, 4, rows)
            q, scale, _ = reference()
            _exact(actual[0], q)
            _exact(actual[1], scale)
        if rank == 0:
            print(f"PASS CP4 live={live} output={rows} width={width}", flush=True)
    if live == 7:
        _check_projection_fallbacks(shard=shard, layer=layer, metadata=metadata)


def _check_projection_fallbacks(*, shard, layer, metadata):
    from sglang.srt.layers.cp import kda_fp8_transport as transport
    from sglang.srt.models import glm5_next as model

    with patch.object(
        transport,
        "cp_kda_fp8_all_gather",
        side_effect=AssertionError("fallback entered an FP8 collective"),
    ):
        metadata.gather_index = torch.arange(1, device="cuda")
        assert (
            model._try_kda_cp_fp8_projection(shard, layer, metadata=metadata, cp_size=4)
            is None
        )
        metadata.gather_index = None
        layer.quant_method._dynamic_per_token = False
        assert (
            model._try_kda_cp_fp8_projection(shard, layer, metadata=metadata, cp_size=4)
            is None
        )
        layer.quant_method._dynamic_per_token = True
        layer.quant_method = object()
        assert (
            model._try_kda_cp_fp8_projection(shard, layer, metadata=metadata, cp_size=4)
            is None
        )


if __name__ == "__main__":
    unittest.main()
