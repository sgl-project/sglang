"""Unit tests for static-template DDTree builder and greedy tree verifier."""

from __future__ import annotations

import heapq
import unittest

import torch
import torch.nn.functional as F
from sglang.srt.sampling.host_verify_tree import HostVerifyTree
from sglang.srt.speculative.dflash_ddtree import (
    StaticDDTreeTables,
    build_npu_tree_atten_mask,
    compact_accepted_tree_slots,
    enumerate_ddtree_candidates,
    sample_topk_logprobs_from_logits,
    verify_ddtree_greedy,
)
from sglang.srt.speculative.dflash_info import DFlashVerifyInput
from sglang.srt.utils import is_npu
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=10, suite="extra-a-test-npu")


def _reference_heapq_ddtree(
    anchor: int,
    topk_ids: list[list[int]],
    topk_log_probs: list[list[float]],
    budget: int,
    max_depth: int,
    top_b: int,
) -> tuple[set[tuple[int, ...]], dict[tuple[int, ...], int]]:
    """Reference best-first Python max-heap DDTree for a single request."""
    # Heap entries: (-score, depth, rank_tuple)
    heap: list[tuple[float, int, tuple[int, ...]]] = []
    for r in range(min(top_b, len(topk_ids[0]))):
        heapq.heappush(heap, (-topk_log_probs[0][r], 1, (r,)))

    selected: set[tuple[int, ...]] = {()}
    token_of: dict[tuple[int, ...], int] = {(): anchor}
    while len(selected) < budget + 1 and heap:
        neg_score, depth, tup = heapq.heappop(heap)
        if tup in selected:
            continue
        selected.add(tup)
        token_of[tup] = topk_ids[depth - 1][tup[-1]]
        if depth < max_depth:
            for r in range(min(top_b, len(topk_ids[depth]))):
                child = tup + (r,)
                child_score = -neg_score + topk_log_probs[depth][r]
                heapq.heappush(heap, (-child_score, depth + 1, child))
    return selected, token_of


def _reference_greedy_walk(
    draft_tokens: list[int],
    parent_row: list[int],
    target_predict: list[int],
) -> tuple[list[int], int]:
    """Reference host greedy walk from root 0 following lowest-index matching child."""
    width = len(draft_tokens)
    children: list[list[int]] = [[] for _ in range(width)]
    for node in range(1, width):
        children[parent_row[node]].append(node)

    path = [0]
    cur = 0
    while True:
        pred = target_predict[cur]
        nxt = None
        for child in children[cur]:
            if draft_tokens[child] == pred:
                nxt = child
                break
        if nxt is None:
            break
        path.append(nxt)
        cur = nxt
    return path, target_predict[cur]


def _make_sorted_draft_inputs(
    bs: int,
    max_depth: int,
    top_b: int,
    seed: int = 0,
    device: torch.device | str = "cpu",
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    anchors = torch.randint(10, 500, (bs,), generator=gen, dtype=torch.int64)
    raw = torch.randn((bs, max_depth, top_b * 4), generator=gen, dtype=torch.float32)
    lp = F.log_softmax(raw, dim=-1)
    top_lp, rel_idx = torch.topk(lp, k=top_b, dim=-1, largest=True, sorted=True)
    # Assign distinct token IDs across positions and ranks.
    base = (
        torch.arange(max_depth, dtype=torch.int64).view(1, max_depth, 1) * 100
        + rel_idx
        + 1000
    )
    return anchors.to(device), base.to(device), top_lp.to(device)


class TestStaticDDTree(CustomTestCase):
    def test_enumerate_candidate_counts(self):
        # Verify exact dominance-reachable candidate counts (excluding root).
        self.assertEqual(len(enumerate_ddtree_candidates(6, 6, 3)) - 1, 21)
        self.assertEqual(len(enumerate_ddtree_candidates(6, 6, 6)) - 1, 27)
        self.assertEqual(len(enumerate_ddtree_candidates(8, 8, 3)) - 1, 38)
        self.assertEqual(len(enumerate_ddtree_candidates(12, 12, 3)) - 1, 105)

    def test_matches_reference_heapq_across_shapes(self):
        configs = [
            (1, 5, 5, 2),
            (4, 5, 5, 3),
            (8, 7, 7, 3),
            (4, 11, 11, 3),
            (2, 5, 5, 5),
        ]
        for bs, budget, max_depth, top_b in configs:
            tables = StaticDDTreeTables(
                budget=budget, max_depth=max_depth, top_b=top_b, device="cpu"
            )
            anchors, topk_ids, topk_lp = _make_sorted_draft_inputs(
                bs, max_depth, top_b, seed=100 + budget * 7 + top_b
            )
            plan = tables.build_batch(anchors, topk_ids, topk_lp)

            self.assertEqual(plan.draft_tokens.shape, (bs, budget + 1))
            self.assertEqual(plan.anc_mask.shape, (bs, budget + 1, budget + 1))

            for b in range(bs):
                ref_set, ref_toks = _reference_heapq_ddtree(
                    int(anchors[b]),
                    topk_ids[b].tolist(),
                    topk_lp[b].tolist(),
                    budget=budget,
                    max_depth=max_depth,
                    top_b=top_b,
                )
                sel_tuples = [tables.tuples[int(t)] for t in plan.selected_templates[b]]
                self.assertEqual(set(sel_tuples), ref_set)
                for j, tup in enumerate(sel_tuples):
                    self.assertEqual(int(plan.draft_tokens[b, j]), ref_toks[tup])
                    self.assertEqual(int(plan.position_offsets[b, j]), len(tup))
                    if j == 0:
                        self.assertEqual(int(plan.parent_row[b, j]), -1)
                    else:
                        p_row = int(plan.parent_row[b, j])
                        self.assertGreaterEqual(p_row, 0)
                        self.assertLess(p_row, j)
                        self.assertEqual(sel_tuples[p_row], tup[:-1])

    def test_masked_log_probs_only_exclude_paths_using_them(self):
        tables = StaticDDTreeTables(budget=3, max_depth=3, top_b=2)
        ids = torch.tensor([[[11, 21], [12, 22], [13, 23]]])
        # The last rank at depth three is unused. Masking it must not
        # invalidate the finite second branch at the root.
        lp = torch.tensor([[[-0.6, -0.8], [-0.6, -0.8], [0.0, -torch.inf]]])
        plan = tables.build_batch(torch.tensor([10]), ids, lp)
        self.assertEqual(plan.draft_tokens.tolist(), [[10, 11, 21, 12]])

        lp[0, 0, 1] = -torch.inf
        plan = tables.build_batch(torch.tensor([10]), ids, lp)
        self.assertEqual(plan.draft_tokens.tolist(), [[10, 11, 12, 13]])

    def test_depth_cap_limits_acceptance_and_bonus(self):
        tables = StaticDDTreeTables(budget=3, max_depth=3, top_b=1)
        plan = tables.build_batch(
            torch.tensor([10]), torch.tensor([[[11], [12], [13]]]), torch.zeros(1, 3, 1)
        )
        predictions = torch.tensor([[11, 12, 13, 14]])
        for cap in (0, 1, 3):
            with self.subTest(cap=cap):
                res = verify_ddtree_greedy(plan, predictions, max_depth=cap)
                self.assertEqual(
                    res.accepted_tokens.tolist(), [list(range(10, 11 + cap))]
                )
                self.assertEqual(res.accept_lens.item(), cap + 1)
                self.assertEqual(res.num_correct_drafts.item(), cap)
                self.assertEqual(res.last_accepted_node.item(), cap)
                self.assertEqual(res.bonus_tokens.item(), 11 + cap)

    def test_host_verify_tree_uncommitted_prefixes(self):
        tables = StaticDDTreeTables(budget=7, max_depth=7, top_b=3, device="cpu")
        anchors, topk_ids, topk_lp = _make_sorted_draft_inputs(4, 7, 3, seed=42)
        plan = tables.build_batch(anchors, topk_ids, topk_lp)

        host_tree = HostVerifyTree.from_device(
            plan.retrieve_next_token,
            plan.retrieve_next_sibling,
            plan.draft_tokens,
        )
        pending = [[1, 2], [], [9], [3, 4, 5]]
        prefixes = host_tree.uncommitted_output_ids(pending)
        self.assertEqual(len(prefixes), 4 * 8)

        for b in range(4):
            for node in range(8):
                # Reconstruct exact root-to-node draft path via parent_row.
                chain = []
                cur = node
                while cur > 0:
                    chain.append(int(plan.draft_tokens[b, cur]))
                    cur = int(plan.parent_row[b, cur])
                chain.reverse()
                self.assertEqual(prefixes[b * 8 + node], pending[b] + chain)

    def test_greedy_verify_and_slot_compaction_parity(self):
        tables = StaticDDTreeTables(budget=7, max_depth=7, top_b=3, device="cpu")
        bs = 16
        anchors, topk_ids, topk_lp = _make_sorted_draft_inputs(bs, 7, 3, seed=77)
        plan = tables.build_batch(anchors, topk_ids, topk_lp)

        gen = torch.Generator().manual_seed(999)
        # Construct diverse target predictions: some match branching children, some mismatch.
        target_predict = torch.randint(
            5000, 5050, (bs, 8), generator=gen, dtype=torch.int64
        )
        for b in range(bs):
            # Force several edges to match along arbitrary tree nodes.
            for node in range(1, 8):
                if (b + node) % 2 == 0:
                    p = int(plan.parent_row[b, node])
                    target_predict[b, p] = plan.draft_tokens[b, node]

        res = verify_ddtree_greedy(plan, target_predict, max_depth=7)
        verify_slots = torch.arange(bs * 8, dtype=torch.int64).view(bs, 8) + 100
        compacted = compact_accepted_tree_slots(verify_slots, res.accepted_node_indices)

        for b in range(bs):
            ref_path, ref_bonus = _reference_greedy_walk(
                plan.draft_tokens[b].tolist(),
                plan.parent_row[b].tolist(),
                target_predict[b].tolist(),
            )
            self.assertEqual(int(res.accept_lens[b]), len(ref_path))
            self.assertEqual(int(res.num_correct_drafts[b]), len(ref_path) - 1)
            self.assertEqual(int(res.bonus_tokens[b]), ref_bonus)
            self.assertEqual(int(res.last_accepted_node[b]), ref_path[-1])
            self.assertEqual(
                res.accepted_node_indices[b, : len(ref_path)].tolist(), ref_path
            )
            self.assertTrue((res.accepted_node_indices[b, len(ref_path) :] == -1).all())
            expected_slots = [int(verify_slots[b, idx]) for idx in ref_path]
            self.assertEqual(compacted[b, : len(ref_path)].tolist(), expected_slots)
            self.assertTrue((compacted[b, len(ref_path) :] == -1).all())

    def test_confidence_gap_fast_path_and_remaining_bound(self):
        tables = StaticDDTreeTables(
            budget=5, max_depth=5, top_b=3, device="cpu", gap_threshold=2.0
        )
        anchors = torch.tensor([11, 22], dtype=torch.int64)
        topk_ids = torch.arange(2 * 5 * 3, dtype=torch.int64).view(2, 5, 3) + 100
        # Req 0: very confident at slot 0 (gap = 4.5 > 2.0) -> must select linear chain.
        # Req 1: flat distribution at slot 0 (gap = 0.05 < 2.0) -> must branch.
        lp = torch.tensor(
            [
                [
                    [-0.01, -4.51, -6.0],
                    [-0.5, -0.6, -1.5],
                    [-0.5, -0.6, -1.5],
                    [-0.5, -0.6, -1.5],
                    [-0.5, -0.6, -1.5],
                ],
                [
                    [-0.70, -0.75, -0.80],
                    [-0.70, -0.75, -0.80],
                    [-0.70, -0.75, -0.80],
                    [-0.70, -0.75, -0.80],
                    [-0.70, -0.75, -0.80],
                ],
            ],
            dtype=torch.float32,
        )
        plan = tables.build_batch(anchors, topk_ids, lp)
        self.assertEqual(plan.position_offsets[0].tolist(), [0, 1, 2, 3, 4, 5])
        self.assertLess(int(plan.position_offsets[1].max()), 5)

        # Remaining bound = 2 forces all valid nodes within depth <= 2 before dummies.
        rem_plan = tables.build_batch(
            anchors, topk_ids, lp, remaining=torch.tensor([2, 2], dtype=torch.int64)
        )
        self.assertEqual(int(rem_plan.position_offsets[0, 1]), 1)
        self.assertEqual(int(rem_plan.position_offsets[0, 2]), 2)

    def test_sample_topk_logprobs_and_npu_atten_mask(self):
        gen = torch.Generator().manual_seed(123)
        logits = torch.randn((3, 5, 128), generator=gen, dtype=torch.bfloat16)
        ids, lps = sample_topk_logprobs_from_logits(logits, top_b=3)
        ref_vals, ref_ids = torch.topk(
            F.log_softmax(logits.float(), dim=-1), k=3, dim=-1, sorted=True
        )
        self.assertTrue(torch.equal(ids, ref_ids))
        self.assertTrue(torch.allclose(lps, ref_vals, atol=1e-5, rtol=1e-5))

        tables = StaticDDTreeTables(budget=5, max_depth=5, top_b=3, device="cpu")
        anchors, topk_ids, topk_lp = _make_sorted_draft_inputs(2, 5, 3, seed=9)
        plan = tables.build_batch(anchors, topk_ids, topk_lp)
        prefix_lens = torch.tensor([4, 7], dtype=torch.int64)
        atten_mask = build_npu_tree_atten_mask(
            plan.anc_mask, prefix_lens, max_kv_len=16
        )
        self.assertEqual(atten_mask.shape, (2, 1, 6, 16))
        for b in range(2):
            p = int(prefix_lens[b])
            # Prefix columns [0, p) are allowed (False).
            self.assertTrue((~atten_mask[b, 0, :, :p]).all())
            # Tree columns [p, p+6) match ~anc_mask.
            self.assertTrue(
                torch.equal(atten_mask[b, 0, :, p : p + 6], ~plan.anc_mask[b])
            )
            # Padding columns [p+6, 16) are masked out (True).
            self.assertTrue(atten_mask[b, 0, :, p + 6 :].all())

    def test_dflash_verify_input_tree_contract(self):
        linear_in = DFlashVerifyInput(
            draft_token=torch.zeros(6, dtype=torch.int64),
            positions=torch.arange(6, dtype=torch.int64),
            draft_token_num=6,
        )
        self.assertFalse(linear_in.is_tree)
        self.assertEqual(linear_in.topk, 1)

        tables = StaticDDTreeTables(budget=5, max_depth=5, top_b=3, device="cpu")
        anchors, topk_ids, topk_lp = _make_sorted_draft_inputs(1, 5, 3, seed=5)
        plan = tables.build_batch(anchors, topk_ids, topk_lp)
        tree_in = DFlashVerifyInput(
            draft_token=plan.draft_tokens.reshape(-1),
            positions=plan.position_offsets.reshape(-1),
            draft_token_num=6,
            topk=3,
            retrieve_index=plan.retrieve_index,
            retrieve_next_token=plan.retrieve_next_token,
            retrieve_next_sibling=plan.retrieve_next_sibling,
            tree_anc_mask=plan.anc_mask,
            tree_parent_index=plan.parent_row,
        )
        self.assertTrue(tree_in.is_tree)
        self.assertEqual(tree_in.topk, 3)

    @unittest.skipUnless(is_npu(), "Requires Ascend NPU")
    def test_npu_parity_and_npu_graph_capture_replay(self):
        device = torch.device("npu")
        bs, budget, max_depth, top_b = 4, 5, 5, 3
        cpu_tables = StaticDDTreeTables(budget=budget, max_depth=max_depth, top_b=top_b)
        npu_tables = StaticDDTreeTables(
            budget=budget, max_depth=max_depth, top_b=top_b, device=device
        )

        # Static graph input buffers.
        a0, ids0, lp0 = _make_sorted_draft_inputs(bs, max_depth, top_b, seed=11)
        pred0 = torch.randint(1000, 1500, (bs, budget + 1), dtype=torch.int64)
        a_buf = a0.to(device)
        ids_buf = ids0.to(device)
        lp_buf = lp0.to(device)
        pred_buf = pred0.to(device)

        # Warmup before capture.
        _ = verify_ddtree_greedy(
            npu_tables.build_batch(a_buf, ids_buf, lp_buf),
            pred_buf,
            max_depth=max_depth,
        )
        torch.npu.synchronize()

        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            g_plan = npu_tables.build_batch(a_buf, ids_buf, lp_buf)
            g_res = verify_ddtree_greedy(g_plan, pred_buf, max_depth=max_depth)
        torch.npu.synchronize()

        # Replay with 3 distinct batches and verify exact parity against CPU.
        for seed in (21, 22, 23):
            a_cpu, ids_cpu, lp_cpu = _make_sorted_draft_inputs(
                bs, max_depth, top_b, seed=seed
            )
            if seed == 22:
                lp_cpu[:, -1, -1] = -torch.inf
            cpu_plan = cpu_tables.build_batch(a_cpu, ids_cpu, lp_cpu)
            pred_cpu = cpu_plan.draft_tokens.clone()
            # Force root->child matches on even requests.
            pred_cpu[:, 0] = cpu_plan.draft_tokens[:, 1]
            cpu_res = verify_ddtree_greedy(cpu_plan, pred_cpu, max_depth=max_depth)

            a_buf.copy_(a_cpu.to(device))
            ids_buf.copy_(ids_cpu.to(device))
            lp_buf.copy_(lp_cpu.to(device))
            pred_buf.copy_(pred_cpu.to(device))
            graph.replay()
            torch.npu.synchronize()

            self.assertTrue(
                torch.equal(g_plan.draft_tokens.cpu(), cpu_plan.draft_tokens)
            )
            self.assertTrue(torch.equal(g_plan.anc_mask.cpu(), cpu_plan.anc_mask))
            self.assertTrue(torch.equal(g_res.accept_lens.cpu(), cpu_res.accept_lens))
            self.assertTrue(torch.equal(g_res.bonus_tokens.cpu(), cpu_res.bonus_tokens))
            self.assertTrue(
                torch.equal(
                    g_res.accepted_node_indices.cpu(), cpu_res.accepted_node_indices
                )
            )


if __name__ == "__main__":
    unittest.main()
