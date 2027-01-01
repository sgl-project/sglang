"""DFlash2 candidate selection across two vocabulary shards on Ascend."""

import unittest
from unittest.mock import patch

import torch

from sglang.srt.distributed import parallel_state as ps
from sglang.srt.layers.vocab_parallel_embedding import ParallelLMHead
from sglang.srt.speculative.dflash_candidate_topk import candidate_topk
from sglang.srt.utils.network import get_open_port
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase, publish_build_topology

register_npu_ci(est_time=60, suite="extra-b-test-2-npu-a3")


@torch.inference_mode()
def _check_candidates(rank, port):
    torch.npu.set_device(rank)
    ps.init_distributed_environment(
        world_size=2,
        rank=rank,
        local_rank=rank,
        backend="hccl",
        distributed_init_method=f"tcp://127.0.0.1:{port}",
    )
    try:
        publish_build_topology(tp_size=2, world_rank=rank)
        ps.initialize_model_parallel(backend="hccl")
        for dtype in (torch.bfloat16, torch.float32):
            head = ParallelLMHead(121, 32, params_dtype=dtype, padding_size=64).npu()
            # Interleave the two shards. Padding would outrank every real token.
            tokens = torch.arange(121)
            scores = tokens % 64 * 2 + tokens // 64
            weight = torch.zeros(121, 32, dtype=dtype)
            weight[:, 0] = scores - 128
            weight[:, 1] = -scores
            if dtype == torch.float32:
                weight[:, 1] += 1 / 1024
            head.weight.fill_(1000)
            shard = weight[rank * 64 : (rank + 1) * 64]
            head.weight[: len(shard)].copy_(shard)
            hidden = torch.eye(2, 32, dtype=dtype)
            group = head.tp_group
            for k in (7, 16):
                with patch.object(
                    group, "all_gather", wraps=group.all_gather
                ) as gather:
                    ids, vals, _ = candidate_topk(hidden.npu(), head, k)
                assert gather.call_count == 1
                expected = (hidden.float() @ weight.float().T).topk(k)
                torch.testing.assert_close(ids.cpu(), expected.indices)
                torch.testing.assert_close(vals.cpu(), expected.values, rtol=0, atol=0)

            # Tokens 3 and 67 tie for the last slot after six higher scores.
            # Use the old two-gather order: unsharded topk can break ties differently.
            k = 7
            head.weight[3, 1] = -6
            query = hidden[1:].npu()
            logits = query @ head.weight[: len(shard)].T
            local_vals, local_ids = logits.topk(k)
            scores = group.all_gather(local_vals.float(), dim=-1)
            candidates = group.all_gather(local_ids + rank * 64, dim=-1)
            expected_vals, order = scores.topk(k)
            expected_ids = candidates.gather(-1, order)

            ids, vals, _ = candidate_topk(query, head, k)
            torch.testing.assert_close(ids, expected_ids)
            torch.testing.assert_close(vals, expected_vals, rtol=0, atol=0)
    finally:
        ps.destroy_model_parallel()
        ps.destroy_distributed_environment()


class TestDFlashCandidateTopKNPU(CustomTestCase):
    def test_sharded_head(self):
        torch.multiprocessing.spawn(
            _check_candidates, args=(get_open_port(),), nprocs=2
        )


if __name__ == "__main__":
    unittest.main()
