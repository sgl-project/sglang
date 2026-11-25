"""Compare Muse Spark MORI-EP with a TP all-reduce on two MI35x GPUs."""

import os
import unittest
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from sglang.srt.distributed.parallel_state import (
    destroy_distributed_environment,
    destroy_model_parallel,
    init_distributed_environment,
    initialize_model_parallel,
)
from sglang.srt.layers.dp_attention import set_dp_buffer_len
from sglang.srt.layers.moe.utils import initialize_moe_config
from sglang.srt.runtime_context import reset_context
from sglang.srt.utils import is_gfx95_supported
from sglang.srt.utils.network import get_open_port
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase, publish_build_topology

register_amd_ci(est_time=90, stage="extra-b", runner_config="large-8-gpu-amd-mi35x")


@torch.no_grad()
def _compare(rank, port):
    torch.cuda.set_device(rank)
    init_distributed_environment(
        world_size=2,
        rank=rank,
        local_rank=rank,
        distributed_init_method=f"tcp://127.0.0.1:{port}",
        backend="nccl",
        timeout=180,
    )
    try:
        publish_build_topology(
            tp_size=2,
            ep_size=2,
            attn_dp_size=2,
            enable_dp_lm_head=True,
            moe_a2a_backend="mori",
            deepep_mode="normal",
            chunked_prefill_size=64,
            world_rank=rank,
        )
        initialize_model_parallel()
        initialize_moe_config()
        from sglang.srt.configs.muse_spark import MuseSparkTextConfig
        from sglang.srt.rocm_muse_spark.model import MuseSpark1xMoE

        # A single BF16 layer with a narrower intermediate dimension. Keep the
        # real transport width, 64 experts per rank and top-8 routing.
        config = MuseSparkTextConfig(
            num_hidden_layers=1,
            hidden_size=4096,
            moe_intermediate_size=256,
            num_local_experts=128,
        )
        moe = MuseSpark1xMoE(config, 0, False, "layers.0.mlp").to(
            device="cuda", dtype=torch.bfloat16
        )
        torch.manual_seed(100 + rank)
        moe.experts.w13_weight.normal_(std=4096**-0.5)
        moe.experts.w2_weight.normal_(std=256**-0.5)
        moe.post_expert_norm.weight.zero_()
        moe.dp_ep.prepare()

        # Each rank sees the same batch in the TP reference. Every row goes to
        # four experts per rank, so the idle rank still contributes to the sum.
        for counts in ([5, 11], [9, 0]):
            n = sum(counts)
            set_dp_buffer_len(n, counts[rank], False, counts)
            torch.manual_seed(n)
            rows = torch.randn(n, 4096, dtype=torch.bfloat16, device="cuda")
            ids = torch.rand(n, 2, 64, device="cuda").topk(4).indices
            ids[:, 1] += 64
            ids = ids.reshape(n, 8).int()
            scores = torch.rand(n, 8, device="cuda").softmax(dim=1)
            reference = moe.run_experts(rows, scores, ids, False, False).float()
            dist.all_reduce(reference)
            if counts[rank] == 0:
                moe.serve_peers()
            else:
                start = sum(counts[:rank])
                here = slice(start, start + counts[rank])
                result = moe._exchange_dp_ep(rows[here], scores[here], ids[here])
                torch.testing.assert_close(
                    result, reference[here].bfloat16(), rtol=0, atol=0
                )
        dist.barrier()
    finally:
        destroy_model_parallel()
        destroy_distributed_environment()
        reset_context()


@unittest.skipUnless(is_gfx95_supported(), "requires MI35x GPUs")
class TestMuseSparkDPExchange(CustomTestCase):
    def test_uneven_and_idle_ranks(self):
        with patch.dict(
            os.environ,
            MORI_SHMEM_MODE="ISOLATION",
            SGLANG_MORI_EP_V2="1",
            SGLANG_MORI_NUM_MAX_DISPATCH_TOKENS_PER_RANK="64",
            MUSE_MOE_BACKEND="triton",
        ):
            mp.spawn(_compare, args=(get_open_port(),), nprocs=2)


if __name__ == "__main__":
    unittest.main()
