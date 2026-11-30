"""Muse Spark expert sharing between ranks (``ExpertShare`` in
``muse_spark_fp4_marlin_prefill.py``) on 8 Hopper GPUs at EP 8: in a full prefill
chunk a rank may hand up to three of its experts to a less loaded rank, which
computes their rows through CUDA IPC mappings and returns them; rows that do not
return in time are recomputed by their owner. Whoever computes a row, the layer's
output must have the bits it has when every rank computes all of its own experts.

Run with ``python <this file>``; it relaunches under torchrun on 8 GPUs.
"""

from __future__ import annotations

import atexit
import logging
import os
import warnings
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist

import sglang.srt.distributed.parallel_state as ps
from sglang.kernels.jit.utils import cache_once
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.utils import multigpu_pytest_main

register_cuda_ci(est_time=240, stage="extra-b", runner_config="8-gpu-h200")

HIDDEN, LOCAL_EXPERTS, NUM_EXPERTS, TOP_K = 4096, 32, 256, 8
# One "full chunk" for the share: num_routes / NUM_EXPERTS must reach 128 routes per expert.
ROWS = 4096


@cache_once
def _init():
    local_rank = int(os.environ["LOCAL_RANK"])
    world_size = int(os.environ["WORLD_SIZE"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group(backend="gloo")
    ps._WORLD = coord = ps.init_world_group(
        ranks=list(range(world_size)), local_rank=local_rank, backend="nccl"
    )
    get_parallel().override_permanently(world_group=coord)
    atexit.register(dist.destroy_process_group)
    logging.disable(logging.INFO)
    return coord


@cache_once
def _layer():
    """This rank's experts module (its 32 of 256 experts), filled without the model."""
    from sglang.srt.environ import envs
    from sglang.srt.layers.muse_spark.muse_spark_fp4_marlin_prefill import (
        prefill_experts_enabled,
    )
    from sglang.srt.layers.muse_spark.muse_spark_fp4_moe import MuseSpark1xFp4Experts
    from sglang.srt.layers.muse_spark.muse_spark_layers import (
        MuseSpark1xRMSNorm,
        MuseSpark1xRMSNormWithInputScale,
    )
    from sglang.srt.layers.quantization.marlin_utils_fp4 import (
        prepare_moe_nvfp4_layer_for_marlin,
    )
    from sglang.test.test_marlin_utils import make_nvfp4_weight_and_ref

    coord = _init()
    rank = coord.rank_in_group
    torch.manual_seed(1130 + rank)
    dtype = torch.bfloat16
    layer = MuseSpark1xFp4Experts.__new__(MuseSpark1xFp4Experts)
    torch.nn.Module.__init__(layer)
    layer.quant_config = SimpleNamespace(group_size=16)
    layer.moe_runner_config = SimpleNamespace(is_gated=True)
    layer.params_dtype = dtype
    layer.expert_tp_size = 1
    layer.use_marlin = True
    layer.hidden_size = HIDDEN
    layer.top_k = TOP_K
    layer.intermediate_size_per_partition = HIDDEN
    layer.num_local_experts = LOCAL_EXPERTS
    layer.global_num_experts = NUM_EXPERTS
    layer._sm_major = torch.cuda.get_device_capability()[0]
    expert_map = torch.full((NUM_EXPERTS,), -1, dtype=torch.int32, device="cuda")
    start = rank * LOCAL_EXPERTS
    expert_map[start : start + LOCAL_EXPERTS] = torch.arange(
        LOCAL_EXPERTS, dtype=torch.int32
    )
    layer._expert_map = expert_map
    for prefix, n, k in (("w13", 2 * HIDDEN, HIDDEN), ("w2", HIDDEN, HIDDEN)):
        parts = [
            make_nvfp4_weight_and_ref(n, k, dtype)[:3] for _ in range(LOCAL_EXPERTS)
        ]
        for index, suffix in enumerate(("weight", "weight_scale", "weight_scale_2")):
            setattr(
                layer,
                f"{prefix}_{suffix}",
                torch.nn.Parameter(
                    torch.stack([part[index] for part in parts]), requires_grad=False
                ),
            )
    prepare_moe_nvfp4_layer_for_marlin(layer)
    pre = MuseSpark1xRMSNorm(HIDDEN, eps=1e-6).to(device="cuda", dtype=dtype)
    post = MuseSpark1xRMSNormWithInputScale(HIDDEN, eps=1e-6).to(
        device="cuda", dtype=dtype
    )
    for norm in (pre, post):
        norm.weight.data.copy_(
            torch.linspace(0.5, 1.5, HIDDEN, device="cuda", dtype=dtype)
        )
    layer._post_expert_norm = post
    layer._post_expert_norm_weight = post.weight.detach()
    layer._post_expert_norm_eps = post.eps
    layer._post_expert_norm_weight_first = True
    layer._marlin_weight_overlap = True
    layer._route_tile_decode = False
    with patch.object(
        envs.SGLANG_ENABLE_MUSE_SPARK_MARLIN_PREFILL_KERNEL, "get", lambda: True
    ):
        layer._wgmma_prefill = prefill_experts_enabled(layer, HIDDEN)
    return layer, pre, post


@cache_once
def _share():
    from sglang.srt.layers.muse_spark.muse_spark_fp4_marlin_prefill import ExpertShare

    layer, _, _ = _layer()
    return ExpertShare([layer], _init(), ROWS)


def _inputs(seed: int):
    """The same rows and routes on every rank. Every row routes to three of four hot
    experts of rank 0 and to five other experts, so rank 0 carries several times the
    load of its peers and single experts are large enough for the planner to donate."""
    generator = torch.Generator(device="cuda").manual_seed(seed)
    x = torch.randn(ROWS, HIDDEN, generator=generator, device="cuda") / 20
    hot = torch.rand(ROWS, 4, generator=generator, device="cuda").topk(3).indices
    rest = torch.rand(ROWS, NUM_EXPERTS - 4, generator=generator, device="cuda")
    ids = torch.cat([hot, rest.topk(TOP_K - 3).indices + 4], dim=1).to(torch.int32)
    scores = torch.rand(ROWS, TOP_K, generator=generator, device="cuda")
    scores = (scores / scores.sum(-1, keepdim=True)).float()
    return x.to(torch.bfloat16).contiguous(), scores.contiguous(), ids.contiguous()


def _same_bits(a: torch.Tensor, b: torch.Tensor) -> bool:
    return a.shape == b.shape and torch.equal(
        a.contiguous().view(torch.int16), b.contiguous().view(torch.int16)
    )


def test_shared_output_equals_unshared_output():
    from sglang.srt.layers.muse_spark.muse_spark_fp4_marlin_prefill import (
        prefill_experts_forward,
    )

    coord = _init()
    if coord.world_size != 8 or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("expert sharing needs 8 SM90 GPUs on one host")
    layer, pre, post = _layer()
    assert layer._wgmma_prefill
    share = _share()
    if not share.ready:
        pytest.skip("the ranks did not agree on expert sharing (see the setup votes)")
    assert layer._expert_share is share
    share.activate()
    for seed in (11, 12, 13, 14):
        x, scores, ids = _inputs(seed)
        torch.cuda.synchronize()
        dist.barrier(group=coord.device_group)
        layer._expert_share = share
        shared = prefill_experts_forward(
            layer, x, scores, ids, post, pre_expert_norm=pre
        )
        torch.cuda.synchronize()
        dist.barrier(group=coord.device_group)
        layer._expert_share = None
        alone = prefill_experts_forward(
            layer, x, scores, ids, post, pre_expert_norm=pre
        )
        torch.cuda.synchronize()
        assert torch.isfinite(shared.float()).all()
        assert _same_bits(shared, alone), f"seed {seed}: sharing changed the output"
    layer._expert_share = share
    # Work records: columns 2, 3, 4 are donations, served and repairs of the three slots.
    mine = share.work[:, 2:5].sum(0).cpu()
    everyone = [torch.empty_like(mine) for _ in range(coord.world_size)]
    dist.all_gather(everyone, mine, group=coord.cpu_group)
    totals = torch.stack(everyone).sum(0).tolist()
    warnings.warn(
        f"expert share over 4 passes on 8 ranks: donations {totals[0]}, "
        f"served {totals[1]}, repairs {totals[2]}"
    )
    # Without a donation the comparison above would say nothing about sharing.
    assert totals[0] > 0, "the planner donated no expert for these routes"


if __name__ == "__main__":
    multigpu_pytest_main(__name__, __file__, num_gpus=(8,))
