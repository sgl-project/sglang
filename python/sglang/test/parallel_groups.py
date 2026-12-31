"""Group metadata fixtures for tests that do not initialize distributed groups."""

from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.runtime_context import SpawnRanks, get_parallel
from sglang.srt.runtime_context import publish as publish_context
from sglang.srt.runtime_context import reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.test_utils import CustomTestCase


def _group_metadata(values):
    parallel = get_parallel()
    for name in ("tp", "attn_tp"):
        rank_key, size_key, group_key = (
            f"{name}_rank",
            f"{name}_size",
            f"{name}_group",
        )
        rank = values.get(rank_key, getattr(parallel, rank_key))
        size = values.get(size_key, getattr(parallel, size_key))
        if group_key not in values and (rank_key in values or size_key in values):
            values[group_key] = SimpleNamespace(rank_in_group=rank, world_size=size)
        group = values.get(group_key)
        if group is not None:
            # Execution mocks also need placement metadata when used to build layers.
            if not isinstance(getattr(group, "rank_in_group", None), int):
                group.rank_in_group = rank
            if not isinstance(getattr(group, "world_size", None), int):
                group.world_size = size
    return values


def publish(*args, **kwargs):
    if kwargs.get("ranks") is None:
        kwargs["ranks"] = SpawnRanks(world_rank=0)
    context = publish_context(*args, **kwargs)
    parallel = get_parallel()
    groups = {
        f"{name}_group": SimpleNamespace(
            rank_in_group=getattr(parallel, f"{name}_rank"),
            world_size=getattr(parallel, f"{name}_size"),
        )
        for name in ("tp", "attn_tp")
    }
    parallel.override_permanently(**groups)
    return context


@contextmanager
def parallel_scope(**values):
    with get_parallel().override(**_group_metadata(values)) as parallel:
        yield parallel


def _unsharded_layout():
    return dict(
        tp_size=1,
        tp_rank=0,
        tp_group=None,
        attn_tp_size=1,
        attn_tp_rank=0,
        attn_tp_group=None,
        attn_dp_size=1,
        attn_dp_rank=0,
        attn_cp_size=1,
        attn_cp_rank=0,
        moe_tp_size=1,
        moe_tp_rank=0,
        moe_ep_size=1,
        moe_ep_rank=0,
        moe_ep_group=None,
        moe_dp_size=1,
        moe_dp_rank=0,
    )


def loading_scope(changed):
    """Optionally load with a different topology from the one used for construction."""
    if not changed:
        return nullcontext()
    return parallel_scope(**_unsharded_layout())


def loading_override(changed):
    """Use the runtime override directly for loaders without group fixtures."""
    if not changed:
        return nullcontext()
    return get_parallel().override(**_unsharded_layout())


def rank_size(layer, *, kv=False):
    """Read the retained query or KV partition used by a native linear layer."""
    group = layer.kv_tp_group if kv else layer.tp_group
    return (0, 1) if group is None else (group.rank_in_group, group.world_size)


def load_projection(layer):
    """Load known full weights under rank zero, returning the expected owned shard."""
    from sglang.srt.layers.linear import QKVParallelLinear, RowParallelLinear

    rank, size = rank_size(layer)[0], rank_size(layer)[1]
    row = isinstance(layer, RowParallelLinear)
    dtype, device = layer.weight.dtype, layer.weight.device

    def values(rows, columns, offset):
        return (
            (
                torch.arange(rows * columns, device=device).reshape(rows, columns)
                + offset
            )
            % 23
            / 128
        ).to(dtype)

    with parallel_scope(tp_rank=0, attn_dp_rank=0, attn_tp_rank=0):
        if isinstance(layer, QKVParallelLinear):
            weights, biases = [], []
            for offset, shard_id in enumerate(("q", "k", "v")):
                heads = (
                    layer.total_num_heads
                    if shard_id == "q"
                    else layer.total_num_kv_heads
                )
                weight = values(heads * layer.head_size, layer.input_size, offset)
                partitions = size if shard_id == "q" else min(heads, size)
                index = rank if shard_id == "q" else rank // max(size // heads, 1)
                layer.weight.weight_loader(layer.weight, weight, shard_id)
                weights.append(weight.chunk(partitions)[index])
                if layer.bias is not None:
                    bias = values(heads * layer.head_size, 1, offset).flatten()
                    layer.bias.weight_loader(layer.bias, bias, shard_id)
                    biases.append(bias.chunk(partitions)[index])
            shard = torch.cat(weights)
            bias_shard = torch.cat(biases) if biases else None
        else:
            weight = values(layer.output_size, layer.input_size, 3)
            layer.weight.weight_loader(layer.weight, weight)
            shard = (
                weight.chunk(size, dim=1)[rank]
                if row
                else torch.cat(
                    [
                        p.chunk(size)[rank]
                        for p in weight.split(
                            getattr(layer, "output_sizes", [layer.output_size])
                        )
                    ]
                )
            )
            bias_shard = None
            if layer.bias is not None:
                bias = values(layer.output_size, 1, 4).flatten()
                layer.bias.weight_loader(layer.bias, bias)
                bias_shard = (
                    bias
                    if row
                    else torch.cat(
                        [
                            p.chunk(size)[rank]
                            for p in bias.split(
                                getattr(layer, "output_sizes", [layer.output_size])
                            )
                        ]
                    )
                )
    return shard, bias_shard


class ModelContextTestCase(CustomTestCase):
    """Single-rank runtime context with native CPU RoPE for model construction tests."""

    context_device = "cuda"
    override_single_rank_pp = True

    def setUp(self):
        super().setUp()
        reset_context()
        self.addCleanup(reset_context)
        # CPU CI does not enable the CPU engine; keep RoPE on the native path.
        self.enterContext(
            patch("sglang.srt.layers.rotary_embedding.base._is_cpu", True)
        )
        publish(
            ServerArgs(model_path="dummy", device=self.context_device, tp_size=1),
            role="test",
        )
        if self.override_single_rank_pp:
            get_parallel().override_permanently(
                pp_group=SimpleNamespace(
                    is_first_rank=True,
                    is_last_rank=True,
                    rank_in_group=0,
                    world_size=1,
                )
            )
