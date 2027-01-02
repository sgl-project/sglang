"""4-GPU CUDA tests for DFlash2 NVLink push all-gather in candidate_topk and deferred_argmax.

Usage::

    python test/registered/kernels/ops/speculative/test_dflash_nvlink_push_ag.py
"""

from __future__ import annotations

import atexit
import os
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist

import sglang.srt.distributed.parallel_state as ps
from sglang.kernels.jit.utils import cache_once
from sglang.kernels.ops.speculative.dflash_candidates import (
    merge_stacked_candidates,
    pack_candidates,
)
from sglang.srt.distributed.device_communicators.symm_workspace import (
    close_symm_workspaces,
    register_v2_push_slot_bytes,
)
from sglang.srt.distributed.device_communicators.vocab_gather import (
    NcclVocabGather,
    NVLinkVocabGather,
)
from sglang.srt.layers.logits_processor import LogitsProcessor, row_gather
from sglang.srt.runtime_context import get_parallel, publish
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative import dflash_candidate_topk as candidate_mod
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.utils import multigpu_pytest_main

register_cuda_ci(est_time=60, stage="base-c", runner_config="4-gpu-b200")


def _device() -> torch.device:
    return torch.device(f"cuda:{int(os.environ['LOCAL_RANK'])}")


@cache_once
def _init_tp_group():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    torch.cuda.set_device(_device())
    dist.init_process_group(backend="gloo")
    world_size = int(os.environ["WORLD_SIZE"])
    publish(ServerArgs(model_path="dummy", tp_size=world_size), role="worker")
    ps._WORLD = coord = ps.init_world_group(
        ranks=list(range(world_size)),
        local_rank=int(os.environ["LOCAL_RANK"]),
        backend="nccl",
    )
    get_parallel().override_permanently(world_group=coord, tp_group=coord)
    register_v2_push_slot_bytes(coord.cpu_group, 1 << 20)
    atexit.register(dist.destroy_process_group)
    atexit.register(close_symm_workspaces)
    torch.cuda.set_stream(torch.cuda.Stream())
    return coord


def _require_nvlink_gather():
    group = _init_tp_group()
    if group.world_size != 4:
        pytest.skip("TP4 test requires 4 GPUs")
    gatherer = row_gather(group)
    if not isinstance(gatherer, NVLinkVocabGather):
        pytest.skip("NVLink multicast symmetric memory unavailable")
    return group, gatherer


def _ref_merge(
    group,
    vals: torch.Tensor,
    ids: torch.Tensor,
    start: int,
    k: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    g_vals = group.all_gather(vals.float(), dim=-1)
    g_ids = group.all_gather(ids.long() + start, dim=-1)
    # torch.topk on CUDA is not stable on ties; stable sort matches
    # merge_stacked_candidates' lowest-rank, earliest-slot tie-break contract.
    sorted_vals, order = torch.sort(g_vals, dim=-1, descending=True, stable=True)
    top_vals = sorted_vals[:, :k]
    top_ids = torch.gather(g_ids, -1, order[:, :k]).long()
    return top_ids, top_vals


@pytest.mark.parametrize("num_tokens,k", [(4, 16), (16, 16), (64, 16), (8, 8)])
@torch.inference_mode()
def test_gather_stacked_merge_parity_eager(num_tokens: int, k: int):
    group, gatherer = _require_nvlink_gather()
    rank = group.rank_in_group
    shard_vocab = 50512
    start = rank * shard_vocab

    g = torch.Generator(device="cpu").manual_seed(1000 + num_tokens * 31 + rank)
    vals = torch.randn(num_tokens, k, generator=g).to(_device(), torch.float32)
    vals, _ = torch.sort(vals, dim=-1, descending=True)
    ids = torch.randint(0, shard_vocab, (num_tokens, k), generator=g).to(_device())

    # Inject cross-rank ties on row 0 and sparse finite entries on row 1
    # (only 1 finite value per rank -> 4 total < k, forcing -inf selection).
    vals[0, :2] = 7.5
    ids[0, :2] = torch.tensor([11, 22], device=_device())
    if num_tokens > 1:
        vals[1, 1:] = float("-inf")

    packed = pack_candidates(vals, ids, start)
    gathered = gatherer.gather_stacked(packed)
    out_ids, out_vals = merge_stacked_candidates(gathered, k, tp=group.world_size)
    ref_ids, ref_vals = _ref_merge(group, vals, ids, start, k)
    torch.cuda.synchronize()
    torch.testing.assert_close(out_ids, ref_ids, atol=0, rtol=0)
    torch.testing.assert_close(out_vals, ref_vals, atol=0, rtol=0)


@torch.inference_mode()
def test_gather_stacked_merge_cuda_graph():
    group, gatherer = _require_nvlink_gather()
    rank = group.rank_in_group
    num_tokens, k = 16, 16
    shard_vocab = 50512
    start = rank * shard_vocab

    vals = torch.zeros(num_tokens, k, device=_device(), dtype=torch.float32)
    ids = torch.zeros(num_tokens, k, device=_device(), dtype=torch.int64)

    # Eager warmup before CUDA graph capture.
    merge_stacked_candidates(
        gatherer.gather_stacked(pack_candidates(vals, ids, start)),
        k,
        tp=group.world_size,
    )
    torch.cuda.synchronize()
    dist.barrier(group=group.cpu_group)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        packed = pack_candidates(vals, ids, start)
        gathered = gatherer.gather_stacked(packed)
        out_ids, out_vals = merge_stacked_candidates(gathered, k, tp=group.world_size)

    for rep in range(4):
        g = torch.Generator(device="cpu").manual_seed(5000 + rep * 97 + rank)
        nv = torch.randn(num_tokens, k, generator=g).to(_device(), torch.float32)
        nv, _ = torch.sort(nv, dim=-1, descending=True)
        ni = torch.randint(0, shard_vocab, (num_tokens, k), generator=g).to(_device())
        vals.copy_(nv)
        ids.copy_(ni)
        ref_ids, ref_vals = _ref_merge(group, vals, ids, start, k)
        torch.cuda.synchronize()
        dist.barrier(group=group.cpu_group)
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(out_ids, ref_ids, atol=0, rtol=0)
        torch.testing.assert_close(out_vals, ref_vals, atol=0, rtol=0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@torch.inference_mode()
def test_candidate_topk_nvlink_push_matches_nccl(dtype):
    group, _ = _require_nvlink_gather()
    rank = group.rank_in_group
    num_tokens, hidden_dim, shard_vocab, k = 8, 64, 4096, 16
    start = rank * shard_vocab

    gh = torch.Generator(device="cpu").manual_seed(2026)
    gw = torch.Generator(device="cpu").manual_seed(3030 + rank)
    hidden = torch.randn(num_tokens, hidden_dim, generator=gh).to(_device(), dtype)
    weight = (
        torch.randn(shard_vocab, hidden_dim, generator=gw).to(_device(), dtype) * 0.1
    )
    lm_head = SimpleNamespace(
        weight=weight,
        quant_method=None,
        tp_size=group.world_size,
        tp_group=group,
        org_vocab_size=group.world_size * shard_vocab,
        shard_indices=SimpleNamespace(
            num_org_elements=shard_vocab, org_vocab_start_index=start
        ),
    )

    out_ids, out_vals, out_lse = candidate_mod.candidate_topk(hidden, lm_head, k)
    assert out_lse is None

    nccl = NcclVocabGather(group)
    with patch.object(candidate_mod, "row_gather", return_value=nccl):
        ref_ids, ref_vals, _ = candidate_mod.candidate_topk(hidden, lm_head, k)

    torch.cuda.synchronize()
    torch.testing.assert_close(out_vals, ref_vals, atol=0, rtol=0)
    if dtype == torch.float32:
        torch.testing.assert_close(out_ids, ref_ids, atol=0, rtol=0)
    else:
        # BF16 logits contain exact ties across ranks where CUDA torch.topk is unstable;
        # verify every selected id maps back to the exact gathered BF16 logit value.
        full_logits = group.all_gather(torch.matmul(hidden, weight.t()).float(), dim=-1)
        picked = torch.gather(full_logits, -1, out_ids)
        torch.testing.assert_close(picked, out_vals, atol=0, rtol=0)


@pytest.mark.parametrize("softcap", [None, 30.0])
@torch.inference_mode()
def test_deferred_argmax_row_gather_eager_and_graph(softcap):
    group, _ = _require_nvlink_gather()
    rank = group.rank_in_group
    num_tokens, shard_vocab = 16, 4096
    vocab_size = shard_vocab * group.world_size
    valid_vocab = vocab_size - 7

    cfg = SimpleNamespace(
        vocab_size=vocab_size,
        final_logit_softcapping=softcap,
    )
    proc = LogitsProcessor(cfg)
    assert proc.use_row_gather is True
    proc.valid_vocab_size = valid_vocab

    def _ref_argmax(shard_logits: torch.Tensor) -> torch.Tensor:
        full = group.all_gather(shard_logits.float(), dim=-1)
        if softcap is not None:
            full = torch.tanh(full / softcap) * softcap
        full[:, valid_vocab:] = float("-inf")
        return full.argmax(dim=-1)

    g = torch.Generator(device="cpu").manual_seed(7000 + rank)
    logits = torch.randn(num_tokens, shard_vocab, generator=g).to(
        _device(), torch.float32
    )
    # Cross-rank exact tie on row 0 and masked-out spike on rank 3 tail.
    logits[0, 5] = 12.0
    if rank == group.world_size - 1:
        logits[:, -7:] = 100.0

    # Eager check: row_gather=True matches full-vocab argmax and row_gather=False.
    out_eager = proc.deferred_argmax(logits)
    ref_eager = _ref_argmax(logits)
    proc.use_row_gather = False
    out_nccl = proc.deferred_argmax(logits)
    proc.use_row_gather = True
    torch.cuda.synchronize()
    torch.testing.assert_close(out_eager, ref_eager, atol=0, rtol=0)
    torch.testing.assert_close(out_eager, out_nccl, atol=0, rtol=0)

    # CUDA graph capture + multi-step replay.
    buf = logits.clone()
    dist.barrier(group=group.cpu_group)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out_graph = proc.deferred_argmax(buf)

    for rep in range(4):
        gr = torch.Generator(device="cpu").manual_seed(8000 + rep * 41 + rank)
        nxt = torch.randn(num_tokens, shard_vocab, generator=gr).to(
            _device(), torch.float32
        )
        nxt[0, 13] = 15.0
        if rank == group.world_size - 1:
            nxt[:, -7:] = 100.0
        buf.copy_(nxt)
        ref = _ref_argmax(buf)
        torch.cuda.synchronize()
        dist.barrier(group=group.cpu_group)
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(out_graph, ref, atol=0, rtol=0)


if __name__ == "__main__":
    multigpu_pytest_main(__name__, __file__, num_gpus=(4,))
