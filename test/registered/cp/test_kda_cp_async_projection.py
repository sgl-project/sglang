"""Two-GPU Async-TP fallback, eager, and CUDA Graph replay regressions."""

import os
import tempfile
import unittest
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=60, stage="base-b", runner_config="2-gpu-large")


@torch.inference_mode()
def _check_interleaved_forward(rank, parallel):
    from sglang.kernels.ops.attention.fla.kda import chunk_kda
    from sglang.srt.layers.cp import async_projection as ap
    from sglang.srt.layers.cp import base, interleave
    from sglang.srt.mem_cache.page_interleave import (
        PageInterleavePlacement,
        PageShardSpec,
    )
    from sglang.srt.model_executor.forward_mode import ForwardMode
    from sglang.srt.models import glm5_next as glm

    tokens, width, heads, dim = 8191, 128, 8, 32
    batch = SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        logical_forward_mode=ForwardMode.EXTEND,
        attn_cp_metadata=interleave.InterleaveContextParallelMetadata(
            total_seq_lens=tokens
        ),
    )
    torch.manual_seed(176)
    rows = torch.randn(tokens + 1, width, device="cuda", dtype=torch.bfloat16)
    rows[-1].zero_()
    # KV placement and CP activation placement are independent. Exercise the
    # actual CP splitter, including the last rank's single padding row.
    metadata = batch.attn_cp_metadata
    local_rows = rows.shape[0] // 2
    metadata.per_rank_actual_token = [local_rows] * 2
    metadata.per_rank_logical_token = [local_rows, local_rows - 1]
    parallel.attn_cp_rank = rank
    parallel.enable_kv_cache_sharding = True
    with patch.object(base, "get_parallel", return_value=parallel):
        shard = interleave.InterleaveCPStrategy(2).shard_hidden_states(rows, batch)
    torch.testing.assert_close(shard, rows[rank::2], rtol=0, atol=0)

    class KdaForwardFixture(torch.nn.Module):
        """Run the real KDA forward with small, deterministic test projections."""

        forward = glm.Glm5NextLinearAttention.forward
        forward_qkvbfg_fused = glm.Glm5NextLinearAttention.forward_qkvbfg_fused
        kda_cp_async_projection_weight = (
            glm.Glm5NextLinearAttention.kda_cp_async_projection_weight
        )

        def __init__(self):
            super().__init__()
            self.hidden_size, self.head_dim = width, dim
            self.kda_cp_async_input_gather = self.do_fuse_qkvbfg = True
            self.split_sizes = (3 * heads * dim, heads, 2 * dim)

    layer = KdaForwardFixture()
    proj = torch.nn.Linear(
        width, sum(layer.split_sizes), bias=False, device="cuda", dtype=rows.dtype
    )
    # Selecting individual features makes the projection exact in either GEMM.
    proj.weight.zero_()
    idx = torch.arange(proj.out_features, device="cuda")
    proj.weight[idx, idx % width] = 1
    layer.fused_qkvbfg_a_proj = proj
    layer.fused_fg_b_proj = lambda gates: tuple(x.repeat(1, heads) for x in gates)
    seen = []

    def attention(batch, mixed_qkv, a, b):
        seen.append((mixed_qkv, a, b))
        q, k, v = mixed_qkv.reshape(1, tokens, 3, heads, dim).unbind(2)
        return chunk_kda(
            q,
            k,
            v,
            -torch.nn.functional.softplus(a.float()).reshape_as(q),
            b.float().sigmoid(),
            initial_state=torch.zeros((1, heads, dim, dim), device="cuda"),
            initial_state_indices=torch.zeros(1, dtype=torch.int32, device="cuda"),
            use_qk_l2norm_in_kernel=True,
        )

    layer.attn = attention
    layer.o_norm = lambda x, gate: x * gate.sigmoid()
    layer.o_proj = lambda x: (x, None)

    def require_async(shard, weight):
        result = ap.try_kda_cp_async_projection(shard, weight)
        assert result is not None
        return result

    # Supply the ordinary single-node NCCL collective without a serving coordinator.
    def ordinary_gather(local):
        out = local.new_empty(rows.shape)
        dist.all_gather_into_tensor(out, local)
        return out

    with (
        patch.object(glm, "get_parallel", return_value=parallel),
        patch.object(interleave, "get_parallel", return_value=parallel),
        patch.object(
            interleave, "attn_cp_interleave_gather", side_effect=ordinary_gather
        ),
    ):
        with patch.object(glm, "try_kda_cp_async_projection", return_value=None):
            reference = layer(shard, batch)
        with patch.object(
            glm, "try_kda_cp_async_projection", side_effect=require_async
        ) as fused:
            actual = layer(shard, batch)
            fused.assert_called_once()

        # Also simulate activations packed by KV page ownership. This tests
        # the explicit permutation contract, not a sharded DSA server launch.
        page_size = 64
        placement = PageInterleavePlacement(
            PageShardSpec(rank, 2, page_size, 0, tokens + 1)
        )
        loc = torch.arange(tokens + 1, device=rows.device)
        owner = placement.owner_of(loc)
        page_shard = rows[owner == rank]
        page_index = owner * local_rows + placement.local_index(loc)
        packed = ordinary_gather(page_shard)
        # A token-strided inverse must fail on this fixture.
        wrong = interleave.cp_interleave_to_sequence_order(packed, batch)
        assert not torch.equal(wrong, rows[:tokens])
        metadata.gather_index = page_index[:tokens]
        restored = interleave.cp_interleave_to_sequence_order(packed, batch)
        torch.testing.assert_close(restored, rows[:tokens], rtol=0, atol=0)
        with patch.object(
            glm, "try_kda_cp_async_projection", side_effect=require_async
        ) as fused:
            page_output = layer(page_shard, batch)
            fused.assert_called_once()

    # Compare all rows in sequence order, including the zero padding row.
    reference_seq = reference.view(2, local_rows, -1).transpose(0, 1).flatten(0, 1)
    torch.testing.assert_close(
        page_output.index_select(0, page_index), reference_seq, rtol=0, atol=0
    )
    assert actual.shape == reference.shape == (tokens + 1, heads * dim)
    torch.testing.assert_close(actual, reference, rtol=0, atol=0)
    assert actual[-1].count_nonzero().item() == 0
    assert len(seen) == 3
    for inputs in seen[1:]:
        for observed, expected in zip(inputs, seen[0], strict=True):
            torch.testing.assert_close(observed, expected, rtol=0, atol=0)


def _worker(rank, store, isolated, unsafe_ipc=False, forward_only=False):
    visible = os.environ.get("CUDA_VISIBLE_DEVICES", "0,1").split(",")
    if isolated:
        os.environ["CUDA_VISIBLE_DEVICES"] = visible[rank]
    os.environ["SGLANG_ONE_VISIBLE_DEVICE_PER_PROCESS"] = "1" if isolated else "0"
    device = 0 if isolated else rank
    torch.cuda.set_device(device)
    dist.init_process_group(
        "nccl",
        init_method=f"file://{store}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=90),
    )
    cpu_group = dist.new_group(backend="gloo", timeout=timedelta(seconds=90))
    from sglang.srt.layers.cp import async_projection as ap

    parallel = SimpleNamespace(
        enable_prefill_cp=True,
        enable_cp_tp_group_sharing=True,
        cp_strategy="interleave",
        attn_cp_size=2,
        tp_size=2,
        attn_dp_size=1,
        attn_cp_group=SimpleNamespace(
            device_group=dist.group.WORLD, cpu_group=cpu_group
        ),
    )
    torch.manual_seed(123)
    weight = torch.randn(64, 128, device="cuda", dtype=torch.bfloat16) * 0.1
    torch.manual_seed(124 + rank)
    shard = torch.randn(4096, 128, device="cuda", dtype=torch.bfloat16) * 0.1

    from sglang.srt.layers.linear import MergedColumnParallelRepeatedLinear
    from sglang.srt.models.glm5_next import Glm5NextLinearAttention

    # Use a real bias-free projection without requiring a serving TP group.
    with torch.device(shard.device):
        projection = MergedColumnParallelRepeatedLinear(
            input_size=128,
            column_output_sizes=[32],
            repeated_output_sizes=[32],
            params_dtype=weight.dtype,
            parallel_group="replicated",
        )
    layer = SimpleNamespace(
        do_fuse_qkvbfg=True, fused_qkvbfg_a_proj=projection, hidden_size=128
    )
    assert not hasattr(projection, "bias")
    assert (
        Glm5NextLinearAttention.kda_cp_async_projection_weight(layer)
        is projection.weight
    )

    def reference():
        gathered = [torch.empty_like(shard) for _ in range(2)]
        dist.all_gather(gathered, shard)
        return torch.cat(gathered) @ weight.t()

    with patch("sglang.srt.runtime_context.get_parallel", return_value=parallel):
        assert ap.kda_cp_async_tp_enabled(), "eligible layout must work by default"
        expected = reference()  # NCCL works even with rank-local cuda:0.
        if unsafe_ipc:
            # Only one rank has an unsafe rendezvous path. Both ranks must
            # reject overlap before any symmetric-memory allocation/rendezvous.
            os.environ["TMPDIR"] = "/" + "x" * 128 if rank == 0 else "/tmp"
        if forward_only:
            _check_interleaved_forward(rank, parallel)
        elif isolated or unsafe_ipc:
            with patch(
                "torch.distributed._symmetric_memory.get_symm_mem_workspace",
                side_effect=AssertionError("unsupported group used symmetric memory"),
            ):
                ap.prepare_kda_cp_async_graph(4096, 128, device)
                assert ap.try_kda_cp_async_projection(shard, weight) is None
                assert not ap._GRAPH_WORKSPACE_CAPACITY
                torch.testing.assert_close(reference(), expected, rtol=0, atol=0)
        else:
            ap.prepare_kda_cp_async_graph(2048, 128, device)
            assert not ap._GRAPH_WORKSPACE_CAPACITY
            output = ap.try_kda_cp_async_projection(shard, weight)
            assert output is not None, "small graph cap disabled eligible eager batch"
            torch.testing.assert_close(output, expected, rtol=0.02, atol=0.005)
            ap.prepare_kda_cp_async_graph(4096, 128, device)
            for _ in range(3):
                ap.try_kda_cp_async_projection(shard, weight)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                output = ap.try_kda_cp_async_projection(shard, weight)
            for _ in range(2):
                shard.neg_().add_(0.01 * (rank + 1))
                expected = reference()
                graph.replay()
                torch.cuda.synchronize()
                torch.testing.assert_close(output, expected, rtol=0.02, atol=0.005)
            large = torch.empty(8192, 128, device="cuda", dtype=torch.bfloat16)
            assert ap.try_kda_cp_async_projection(large, weight) is None
    dist.barrier()
    dist.destroy_process_group()


class TestKdaAsyncProjection(unittest.TestCase):
    def setUp(self):
        # Spawned workers import this module before setting their visibility.
        # Do not query CUDA at module scope and freeze their device namespace.
        if torch.cuda.device_count() < 2:
            self.skipTest("requires two CUDA GPUs")

    def _run(self, isolated, unsafe_ipc=False, forward_only=False):
        with tempfile.TemporaryDirectory() as directory:
            mp.spawn(
                _worker,
                args=(
                    os.path.join(directory, "store"),
                    isolated,
                    unsafe_ipc,
                    forward_only,
                ),
                nprocs=2,
                join=True,
            )

    def test_per_process_visibility_fallback(self):
        self._run(True)

    def test_one_rank_long_tmpdir_collective_fallback(self):
        self._run(False, unsafe_ipc=True)

    def test_cp2_8191_token_interleaved_forward(self):
        self._run(False, forward_only=True)

    def test_eager_and_changed_input_graph_replay(self):
        self._run(False)


if __name__ == "__main__":
    unittest.main()
