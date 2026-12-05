import unittest

import torch

from sglang.kernels.ops.moe.eplb_map_record import (
    eplb_map_and_record,
    eplb_map_rank_invariant,
    record_physical_counts,
)
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=10, stage="base-b", runner_config="1-gpu-small")
register_amd_ci(est_time=10, suite="base-b-test-1-gpu-small-amd")


class TestEplbMapRecord(CustomTestCase):
    def test_map_and_record_filters_padding(self):
        topk_ids = torch.tensor([[0, 1], [2, 3]], dtype=torch.int32, device="cuda")
        dispatch = torch.tensor([2, 0, 3, 1], dtype=torch.int32, device="cuda")
        load = torch.zeros(4, dtype=torch.int32, device="cuda")
        valid_tokens = torch.tensor([1], dtype=torch.int32, device="cuda")
        output = eplb_map_and_record(topk_ids, dispatch, load, valid_tokens)
        torch.cuda.synchronize()
        self.assertTrue(
            torch.equal(output.cpu(), torch.tensor([[2, 0], [3, 1]], dtype=torch.int32))
        )
        self.assertTrue(
            torch.equal(load.cpu(), torch.tensor([1, 0, 1, 0], dtype=torch.int32))
        )

    def test_record_physical_counts_skips_invalid_ids(self):
        topk_ids = torch.tensor(
            [[-1, 0, 3, 4], [3, 9, 0, 3]], dtype=torch.int64, device="cuda"
        )
        load = torch.ones(4, dtype=torch.int32, device="cuda")
        record_physical_counts(topk_ids, load)
        torch.cuda.synchronize()
        self.assertTrue(
            torch.equal(load.cpu(), torch.tensor([3, 1, 1, 4], dtype=torch.int32))
        )

    def test_rank_invariant_map_matches_torch_path(self):
        from sglang.srt.eplb.expert_location_dispatch import (
            ExpertLocationDispatchInfo,
            _topk_ids_logical_to_physical_dynamic,
        )

        g = torch.Generator().manual_seed(0)
        num_logical, num_physical = 16, 24
        # every logical expert once, 8 of them replicated up to 3 times
        physical_to_logical = torch.cat(
            [torch.arange(num_logical), torch.randint(0, 8, (8,), generator=g)]
        )
        replicas = [
            (physical_to_logical == e).nonzero().flatten().tolist()
            for e in range(num_logical)
        ]
        width = max(map(len, replicas))
        # a layer slice of a (layers, logical, width) table, as the dispatch holds
        table = torch.full((2, num_logical, width), -1)
        for e, r in enumerate(replicas):
            table[1, e, : len(r)] = torch.tensor(r)
        for dtype in (torch.int32, torch.int64):
            for tokens, top_k in ((1, 8), (37, 8), (300, 2)):
                ids = torch.randint(0, num_logical, (tokens, top_k), generator=g)
                ids = ids.to(dtype)
                info = ExpertLocationDispatchInfo(
                    ep_dispatch_algorithm="dynamic",
                    partial_logical_to_rank_dispatch_physical_map=None,
                    partial_logical_to_all_physical_map=table[1],
                    partial_logical_to_all_physical_map_num_valid=(table[1] >= 0).sum(
                        -1
                    ),
                    num_physical_experts=num_physical,
                    rank_invariant=True,
                )
                expected = _topk_ids_logical_to_physical_dynamic(ids, info)
                actual = eplb_map_rank_invariant(
                    ids.cuda(), table.cuda()[1], (table[1] >= 0).sum(-1).cuda()
                )
                torch.cuda.synchronize()
                self.assertEqual(actual.dtype, dtype)
                self.assertTrue(torch.equal(actual.cpu(), expected))

    def test_rank_invariant_map_guards_invalid_ids(self):
        # 4 logical experts; logical 2 has no physical expert (num_valid 0)
        table = torch.tensor([[0, 4], [1, -1], [-1, -1], [3, -1]], device="cuda")
        num_valid = torch.tensor([2, 1, 0, 1], device="cuda")
        ids = torch.tensor(
            [[-1, 0], [1, 4], [2, 3], [-7, 1 << 30]], device="cuda", dtype=torch.int32
        )
        out = eplb_map_rank_invariant(ids, table, num_valid)
        expected = [[-1, 0], [1, -1], [-1, 3], [-1, -1]]
        self.assertEqual(out.cpu().tolist(), expected)

    def test_shared_dispatch_keeps_the_torch_path(self):
        """Only Inkling2 takes the Triton map: the shared rank-invariant dynamic
        dispatch (every other model) is unchanged."""
        from sglang.kernels.ops.moe import eplb_map_record
        from sglang.srt.eplb.expert_location_dispatch import (
            ExpertLocationDispatchInfo,
            topk_ids_logical_to_physical,
        )

        table = torch.tensor([[0, 2], [1, -1]], device="cuda")
        info = ExpertLocationDispatchInfo(
            ep_dispatch_algorithm="dynamic",
            partial_logical_to_rank_dispatch_physical_map=None,
            partial_logical_to_all_physical_map=table,
            partial_logical_to_all_physical_map_num_valid=(table >= 0).sum(-1),
            num_physical_experts=3,
            rank_invariant=True,
        )
        ids = torch.tensor([[0, 1], [1, 0], [0, 0]], device="cuda")
        launch = eplb_map_record._eplb_map_rank_invariant_kernel
        try:
            eplb_map_record._eplb_map_rank_invariant_kernel = None
            out = topk_ids_logical_to_physical(ids, info)
        finally:
            eplb_map_record._eplb_map_rank_invariant_kernel = launch
        self.assertEqual(out.cpu().tolist(), [[0, 1], [1, 2], [0, 0]])


if __name__ == "__main__":
    unittest.main()
