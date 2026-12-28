"""A MAGI-2 expert-parallel rank keeps the rows of its own heads out of a weight update
that carries the rows of every head, and refuses one that carries a rank's share."""

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from sglang.multimodal_gen.runtime.loader.component_loaders.magi2_loader import (
    Magi2ExpertShard,
    _install_expert_weight_loaders,
)
from sglang.multimodal_gen.runtime.models.dits.magi2_moe import Magi2MultiHeadMoE
from sglang.multimodal_gen.runtime.post_training.weights_updater import (
    load_weights_into_model,
)

NUM_HEADS, NUM_EXPERTS, HEAD_DIM, INTERMEDIATE = 4, 3, 8, 16
EXPERT_PARAMS = ("router.gate", "experts.w13_weight", "experts.w2")


def _load_moe(ep_group):
    """Built on meta and moved off it as the loader does, which replaces the parameters."""
    with torch.device("meta"):
        moe = Magi2MultiHeadMoE(
            num_heads=NUM_HEADS,
            num_experts=NUM_EXPERTS,
            hidden_size=NUM_HEADS * HEAD_DIM,
            intermediate_size=INTERMEDIATE,
            top_k=2,
            route_scale=1.0,
            ep_group=ep_group,
        )
    moe.to_empty(device="cpu")
    shard = Magi2ExpertShard.from_group(
        ep_group=ep_group, num_heads=NUM_HEADS, num_experts=NUM_EXPERTS
    )
    _install_expert_weight_loaders(moe, shard)
    return moe


def _worker(rank, world_size, rendezvous):
    dist.init_process_group(
        "gloo", init_method=rendezvous, rank=rank, world_size=world_size
    )
    moe = _load_moe(dist.group.WORLD if world_size > 1 else None)
    params = dict(moe.named_parameters())
    generator = torch.Generator().manual_seed(0)
    full = {
        name: torch.randn(
            NUM_HEADS * NUM_EXPERTS, *params[name].shape[1:], generator=generator
        ).to(params[name].dtype)
        for name in EXPERT_PARAMS
    }

    load_weights_into_model(full.items(), params)
    owned_rows = NUM_HEADS // world_size * NUM_EXPERTS
    for name, tensor in full.items():
        expected = tensor[rank * owned_rows : (rank + 1) * owned_rows]
        assert torch.equal(params[name], expected), name

    if world_size > 1:
        for name in EXPERT_PARAMS:
            share = params[name].clone()
            with pytest.raises(ValueError, match="not one rank's share"):
                load_weights_into_model([(name, share)], params)
    dist.destroy_process_group()


@pytest.mark.parametrize("world_size", [1, 2, 4])
def test_expert_rows_follow_ep_rank(tmp_path, world_size):
    rendezvous = (tmp_path / "rendezvous").as_uri()
    mp.spawn(_worker, args=(world_size, rendezvous), nprocs=world_size)
