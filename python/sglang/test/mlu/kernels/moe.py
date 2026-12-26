"""Reference computations and distributed setup for MLU MoE tests."""

import tempfile
from contextlib import contextmanager
from pathlib import Path

import torch
import torch.multiprocessing as mp
import torch.nn.functional as F
from transformers import PretrainedConfig

from sglang.srt.distributed.parallel_state import (
    destroy_distributed_environment,
    destroy_model_parallel,
    init_distributed_environment,
    initialize_model_parallel,
)
from sglang.srt.layers.moe.utils import initialize_moe_config
from sglang.srt.model_executor.cuda_graph_config import CudaGraphConfig
from sglang.test.test_utils import publish_build_topology


def moe_reference(layer, x, ids, weights):
    # Shared native references cannot combine biases with -1 padding.
    result = torch.zeros_like(x, dtype=torch.float32)
    for expert in range(layer.num_experts):
        rows, slots = torch.where(ids == expert)
        if rows.numel() == 0:
            continue
        bias13 = getattr(layer, "w13_weight_bias", None)
        bias2 = getattr(layer, "w2_weight_bias", None)
        gate, up = (
            F.linear(
                x[rows].float(),
                layer.w13_weight[expert].cpu().float(),
                None if bias13 is None else bias13[expert].cpu().float(),
            )
            .to(x.dtype)
            .float()
            .chunk(2, dim=-1)
        )
        # TMO rounds SiLU to the activation dtype before multiplying by up.
        silu = (gate * torch.sigmoid(gate)).to(x.dtype)
        activated = (silu.float() * up).to(x.dtype).float()
        down = F.linear(
            activated,
            layer.w2_weight[expert].cpu().float(),
            None if bias2 is None else bias2[expert].cpu().float(),
        ).to(x.dtype)
        result[rows] += down.float() * weights[rows, slots, None]
    return result.to(x.dtype)


@torch.no_grad()
def make_deepseek_moe(hidden_size: int):
    """Route every token equally to experts 3 and 0, one on each EP2 rank."""
    from sglang.srt.model_loader.utils import set_default_torch_dtype
    from sglang.srt.models.deepseek_v2 import DeepseekV2MoE

    with set_default_torch_dtype(torch.bfloat16):
        config = PretrainedConfig(
            hidden_size=hidden_size,
            moe_intermediate_size=128,
            hidden_act="silu",
            n_routed_experts=4,
            num_experts_per_tok=2,
            n_shared_experts=1,
            n_group=1,
            topk_group=1,
            topk_method="noaux_tc",
            scoring_func="sigmoid",
            norm_topk_prob=True,
            routed_scaling_factor=2.5,
        )
        model = DeepseekV2MoE(config, layer_id=0).to("mlu")
    for parameter in model.parameters():
        parameter.normal_(std=0.05)
    model.gate.weight.zero_()
    model.gate.e_score_correction_bias.copy_(torch.tensor([2, 0, 1, 3], device="mlu"))
    return model


def deepseek_moe_reference(model, x, experts):
    """Use the full expert weights even when the model holds only a local shard."""
    ids = torch.tensor([3, 0]).expand(x.shape[0], -1)
    weights = torch.full((x.shape[0], 2), 0.5, dtype=torch.float32)
    routed = moe_reference(experts, x, ids, weights)
    projected = F.linear(
        x.float(), model.shared_experts.gate_up_proj.weight.cpu().float()
    ).to(x.dtype)
    gate, up = projected.float().chunk(2, dim=-1)
    shared = F.linear(
        (F.silu(gate) * up).to(x.dtype).float(),
        model.shared_experts.down_proj.weight.cpu().float(),
    ).to(x.dtype)
    return routed * model.config.routed_scaling_factor + shared


def spawn_mlu_workers(worker, world_size: int, *args):
    """Run worker(rank, init_method, *args) on each MLU with a shared rendezvous."""
    available = torch.mlu.device_count()
    if available < world_size:
        raise AssertionError(f"Expected at least {world_size} MLUs, found {available}")
    with tempfile.TemporaryDirectory() as directory:
        init_method = (Path(directory) / "rendezvous").as_uri()
        mp.spawn(worker, args=(init_method, *args), nprocs=world_size, join=True)


@contextmanager
def mlu_moe_test_context(rank: int, init_method: str, **server_args_fields):
    """Initialize one rank's CNCL MoE topology and tear down its process groups."""
    torch.mlu.set_device(rank)
    publish_build_topology(
        world_rank=rank,
        device="mlu",
        moe_runner_backend="mlu",
        cuda_graph_config=CudaGraphConfig(),
        disable_cuda_graph=True,
        disable_custom_all_reduce=True,
        **server_args_fields,
    )
    try:
        init_distributed_environment(
            world_size=server_args_fields["tp_size"],
            rank=rank,
            local_rank=rank,
            distributed_init_method=init_method,
            backend="cncl",
            timeout=90,
        )
        initialize_model_parallel(backend="cncl")
        initialize_moe_config()
        yield
    finally:
        destroy_model_parallel()
        destroy_distributed_environment()
