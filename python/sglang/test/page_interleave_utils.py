"""Shared helpers for base and extra test modules."""

import os

import torch

from sglang.srt.distributed import (
    init_distributed_environment,
    initialize_model_parallel,
)
from sglang.srt.mem_cache.page_interleave import PageShardSpec
from sglang.srt.runtime_context import publish
from sglang.srt.server_args import ServerArgs
from sglang.test.test_utils import publish_build_topology

_GATHER_WORLD = 2
_GATHER_PAGE_SIZE = 16
_GATHER_GRANULE = _GATHER_WORLD * _GATHER_PAGE_SIZE
_GATHER_DTYPE = torch.bfloat16


def _mla_value(loc, dim):
    """Deterministic canonical latent value for logical slot ``loc``."""
    loc = loc.to(torch.float32)
    return (loc.unsqueeze(-1) + torch.arange(dim, device=loc.device) * 0.001).to(
        _GATHER_DTYPE
    )


def _gather_make_spec(shard_rank, max_prefix_groups=16, chunk_groups=4):
    return PageShardSpec(
        shard_rank=shard_rank,
        shard_size=_GATHER_WORLD,
        page_size=_GATHER_PAGE_SIZE,
        max_prefix_tokens=max_prefix_groups * _GATHER_GRANULE,
        chunk_tokens=chunk_groups * _GATHER_GRANULE,
    )


def _fake_req_to_token(groups, seq_len, device):
    """req_to_token row where sequence group j is allocator group groups[j]."""
    row = torch.zeros(
        (1, len(groups) * _GATHER_GRANULE), dtype=torch.int32, device=device
    )
    for j, q in enumerate(groups):
        row[0, j * _GATHER_GRANULE : (j + 1) * _GATHER_GRANULE] = torch.arange(
            q * _GATHER_GRANULE,
            (q + 1) * _GATHER_GRANULE,
            dtype=torch.int32,
            device=device,
        )
    return row[:, :seq_len] if seq_len < row.shape[1] else row


def _dist_init(rank, world, port, attn_cp_size):
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world)
    os.environ.setdefault("no_proxy", "127.0.0.1,localhost")
    torch.cuda.set_device(rank)

    init_distributed_environment(
        world_size=world,
        rank=rank,
        local_rank=rank,
        distributed_init_method=f"tcp://127.0.0.1:{port}",
        backend="nccl",
    )
    # Publish the widths the groups below are about to be built at. The derived
    # quotients (attn_tp_size, attn_dcp_size, ...) are projected from these
    # leaves at publish; initialize_model_parallel no longer supplies them, and
    # MLATokenToKVPool.set_mla_kv_buffer reads attn_dcp_size on the write path.
    publish(
        ServerArgs(model_path="dummy", tp_size=world, attn_cp_size=attn_cp_size),
        role="scheduler",
    )
    publish_build_topology(tp_size=world, attn_cp_size=attn_cp_size, world_rank=rank)
    initialize_model_parallel()


def _check_gather_path(pool, multicast=None):
    """The pool runs exactly one gather: the multicast one iff ``multicast``
    (None: either, as the host allows). Multicast ones copy in small chunks."""
    gather = pool._multicast_gather
    assert (gather is None) != (pool.kv_gather_comm is None)
    if multicast is not None:
        assert (gather is not None) == multicast, "unexpected prefix gather"
    if gather is not None:
        # Several copies per gather here, each but the last 1026 bytes.
        gather.chunk_bytes = 1026
