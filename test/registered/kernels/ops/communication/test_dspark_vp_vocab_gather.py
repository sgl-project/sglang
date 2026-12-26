"""Exercise the DSpark Markov head on an LM-head VP subgroup without a V2 slot."""

import os

import torch

from sglang.srt.distributed import parallel_state as ps
from sglang.srt.distributed.device_communicators.vocab_gather import NVLinkVocabGather
from sglang.srt.layers.vocab_parallel_embedding import ParallelLMHead, lm_head_vp_group
from sglang.srt.models.deepseek_v4_dspark import DSparkV4MarkovHead
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.utils import multigpu_pytest_main
from sglang.test.test_utils import publish_build_topology

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="4-gpu-b200")


def test_markov_head_subgroup_uses_nvlink():
    rank = int(os.environ["RANK"])
    world = int(os.environ["WORLD_SIZE"])
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    ps.init_distributed_environment(
        world_size=world,
        rank=rank,
        local_rank=local_rank,
        distributed_init_method="env://",
    )
    publish_build_topology(tp_size=world, lm_head_vp_size=2, world_rank=rank)
    ps.initialize_model_parallel()
    try:
        group = lm_head_vp_group()
        assert group.world_size == 2
        head = ParallelLMHead(256, 16, tp_group=group)
        markov = DSparkV4MarkovHead(vocab_size=256, markov_rank=16, is_dsv41=True)
        markov.configure_tp_shard(lm_head=head)
        gather = markov.vocab_shard.gather
        assert isinstance(gather, NVLinkVocabGather)
        rows = torch.full((2, 4), rank + 1, device="cuda", dtype=torch.float32)
        expected = torch.tensor(group.ranks, device="cuda", dtype=rows.dtype) + 1
        torch.testing.assert_close(
            gather.gather_stacked(rows),
            expected.repeat_interleave(2)[:, None].expand(-1, 4),
        )
    finally:
        ps.destroy_model_parallel()
        ps.destroy_distributed_environment()


if __name__ == "__main__":
    multigpu_pytest_main(__name__, __file__, num_gpus=(4,))
