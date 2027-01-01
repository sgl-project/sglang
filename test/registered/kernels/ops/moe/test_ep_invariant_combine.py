"""Exercise the Qwen3 MoE serving path against unsharded weighted expert rows."""

import os
from types import SimpleNamespace

import pytest
import torch

from sglang.srt.distributed import parallel_state as ps
from sglang.srt.environ import envs
from sglang.srt.layers.moe import MoeRunnerConfig, initialize_moe_config
from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe import fused_experts
from sglang.srt.model_loader.utils import set_default_torch_dtype
from sglang.srt.models.qwen3_moe import Qwen3MoeDecoderLayer, Qwen3MoeSparseMoeBlock
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.utils import multigpu_pytest_main
from sglang.test.test_utils import publish_build_topology

register_cuda_ci(est_time=40, stage="base-b-kernel-unit", runner_config="4-gpu-b200")


@pytest.fixture(scope="module")
def parallel():
    rank, size, local = (
        int(os.environ[k]) for k in ("RANK", "WORLD_SIZE", "LOCAL_RANK")
    )
    torch.cuda.set_device(local)
    ps.set_custom_all_reduce(False)
    ps.init_distributed_environment(world_size=size, rank=rank, local_rank=local)
    publish_build_topology(
        world_rank=rank, tp_size=size, ep_size=size, moe_runner_backend="triton"
    )
    ps.initialize_model_parallel()
    initialize_moe_config()
    yield rank, size
    ps.destroy_model_parallel()
    ps.destroy_distributed_environment()


@torch.inference_mode()
def test_qwen3_ep_combine(parallel):
    rank, size = parallel
    config = SimpleNamespace(
        model_type="qwen3_moe",
        num_experts=16,
        num_experts_per_tok=4,
        hidden_size=256,
        moe_intermediate_size=128,
    )
    flag = envs.SGLANG_QWEN3_EP_INVARIANT_COMBINE
    with flag.override(False):
        assert not Qwen3MoeDecoderLayer.stage_facts(config, 0)[1].output_complete

    with (
        flag.override(True),
        torch.device("cuda"),
        set_default_torch_dtype(torch.bfloat16),
    ):
        assert Qwen3MoeDecoderLayer.stage_facts(config, 0)[1].output_complete
        block = Qwen3MoeSparseMoeBlock(0, config)
        torch.manual_seed(178)
        w13 = torch.randn(16, 256, 256) / 16
        w2 = torch.randn(16, 256, 128) / 16
        block.experts.w13_weight.copy_(w13.chunk(size)[rank])
        block.experts.w2_weight.copy_(w2.chunk(size)[rank])
        block.gate.weight.normal_(std=0.0625)
        ref_config = MoeRunnerConfig(
            num_experts=16,
            num_local_experts=16,
            inplace=False,
            no_combine=True,
            no_combine_keep_router_weight=True,
        )
        assert block(torch.empty(0, 256)).shape == (0, 256)
        for tokens in (1, 13, 64):
            x = torch.randn(tokens, 256)
            logits, _ = block.gate(x)
            routes = block.topk(x, logits)
            weighted = fused_experts(x, w13, w2, routes, ref_config)
            leaves = torch.zeros(tokens, 16, 256, dtype=torch.float32)
            indices = routes.topk_ids.long().unsqueeze(-1).expand_as(weighted)
            leaves.scatter_(1, indices, weighted.float())
            while leaves.shape[1] > 1:
                leaves = leaves[:, 0::2] + leaves[:, 1::2]
            expected = leaves[:, 0].bfloat16()
            actual = block(x)
            torch.testing.assert_close(
                actual.view(torch.int16), expected.view(torch.int16), atol=0, rtol=0
            )


multigpu_pytest_main(__name__, __file__, num_gpus=[4])
