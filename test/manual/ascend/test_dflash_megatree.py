"""DFlash2 topology, padded replay and branch selection regressions."""

import argparse
import unittest

import torch

from sglang.srt.speculative.dflash_tree_layout import DFlashTree, accept_state_indices


class TestDFlashTree(unittest.TestCase):
    def test_sibling_positions_and_state_selection(self):
        tree = DFlashTree.allocate(2, 4, "cpu")
        tree.tokens.copy_(torch.tensor([[10, 11, 12, 13], [20, 21, 22, 23]]))
        tree.depths.copy_(torch.tensor([[1, 1, 2, 2], [1, 2, 3, 1]]))
        tokens, positions = tree.verify_rows(
            torch.tensor([3, 4]), torch.tensor([99, 7])
        )
        rows = tree.sampling_rows(tokens, positions.flatten())
        self.assertFalse(rows.is_block)
        self.assertEqual(rows.width, 5)
        self.assertIs(rows.next_child, tree.first_child)
        self.assertIs(rows.next_sibling, tree.next_sibling)
        self.assertEqual(tokens[:, 0].tolist(), [3, 4])
        self.assertEqual(
            positions.tolist(), [[99, 100, 100, 101, 101], [7, 8, 9, 10, 8]]
        )
        path = torch.tensor([[0, 2, 4], [0, 0, 0]])
        self.assertEqual(
            accept_state_indices(path, torch.tensor([2, 0])).tolist(), [4, 0]
        )
        self.assertEqual(
            accept_state_indices(path, torch.tensor([1, -1])).tolist(), [2, -1]
        )

    def _check_verify_cache_locs(self, device):
        page_size = 128
        # Nonconsecutive pages, shuffled request slots and different prefixes.
        pages = torch.arange(1, 33, dtype=torch.int32).view(8, 4).flip(1)
        table = (
            pages[:, :, None] * page_size + torch.arange(page_size, dtype=torch.int32)
        ).reshape(8, -1)
        requests = torch.tensor([6, 2, 7, 0, 5, 3, 1, 4], dtype=torch.int32)
        starts = torch.tensor([127, 0, 128, 255, 113, 129, 64, 254], dtype=torch.int32)
        for batch in (1, 8):
            for width in (2, 15, 16, 17, 32, 33, 129):
                with self.subTest(device=device, batch=batch, width=width):
                    tree = DFlashTree.allocate(batch, width - 1, device)
                    tree.depths.fill_(1)  # All siblings have the same RoPE position.
                    actual = tree.verify_cache_locs(
                        table.to(device),
                        requests[:batch].to(device),
                        starts[:batch].to(device),
                    )
                    expected = []
                    for row, start in zip(requests[:batch], starts[:batch]):
                        for pos in range(int(start), int(start) + width):
                            page, offset = divmod(pos, page_size)
                            expected.append(int(pages[row, page]) * page_size + offset)
                    self.assertEqual(actual.dtype, table.dtype)
                    self.assertEqual(actual.tolist(), expected)

    def test_append_rows_keep_request_strides(self):
        from sglang.srt.speculative.dflash_tree_layout import tree_append_rows

        for block in (8, 12, 16):
            for width in (2, 8, 9, 16, 33, 129):
                with self.subTest(block=block, width=width):
                    n = min(block, width)
                    # Three live requests, plus a padded graph row.
                    hidden = torch.arange(4 * width * 5).reshape(4, width, 5)
                    pos = torch.arange(block) + torch.tensor([[126], [9], [253]])
                    slots = torch.arange(3 * block).reshape(3, block).flip(0)
                    for window in (None, slots + 1000):
                        h, p, loc, swa = tree_append_rows(
                            hidden.flatten(0, 1), pos, slots.flatten(), window, width
                        )
                        self.assertEqual(h.shape, (3 * n, 5))
                        torch.testing.assert_close(h.view(3, n, 5), hidden[:3, :n])
                        torch.testing.assert_close(p.view(3, n), pos[:, :n])
                        torch.testing.assert_close(loc.view(3, n), slots[:, :n])
                        if window is None:
                            self.assertIsNone(swa)
                        else:
                            torch.testing.assert_close(swa.view(3, n), window[:, :n])

    def test_verify_cache_locs_cpu(self):
        self._check_verify_cache_locs("cpu")

    @unittest.skipUnless(
        hasattr(torch, "npu") and torch.npu.is_available(), "Ascend NPU"
    )
    def test_verify_cache_locs_npu(self):
        self._check_verify_cache_locs("npu")

    def test_replay_reuses_storage_and_invalidates_padding(self):
        captured = DFlashTree.allocate(4, 3, "cpu")
        captured.stage_gdn(None)
        parents = captured.parents
        children = captured.first_child
        first = DFlashTree.allocate(4, 3, "cpu")
        first.parents.fill_(1)
        first.num_nodes.fill_(3)
        captured.stage_gdn(first)
        live = first.batch(2)
        live.parents.copy_(torch.tensor([[0, 0, 2], [0, 1, 1]]))
        live.first_child.copy_(torch.tensor([[2, -1, 3, -1], [1, 3, -1, -1]]))
        captured.stage_gdn(live)
        self.assertEqual(children[:2].tolist(), live.first_child.tolist())
        self.assertEqual(parents[:2].tolist(), live.parents.tolist())
        self.assertEqual(captured.num_nodes.tolist(), [3, 3, 0, 0])

    def test_cli_opt_in(self):
        from sglang.srt.arg_groups.arg_utils import add_cli_args_from_dataclass
        from sglang.srt.arg_groups.fields.spec import Spec

        parser = argparse.ArgumentParser()
        add_cli_args_from_dataclass(
            parser, Spec, fields=["speculative_dflash_tree_budget"]
        )
        self.assertIsNone(parser.parse_args([]).speculative_dflash_tree_budget)
        args = parser.parse_args(["--speculative-dflash-tree-budget", "32"])
        self.assertEqual(args.speculative_dflash_tree_budget, 32)

    def test_tree_draft_and_verify_widths(self):
        from unittest.mock import patch

        from sglang.srt.arg_groups import speculative_hook as hook
        from sglang.srt.server_args import ServerArgs
        from sglang.srt.speculative import spec_info

        for block, budget in (
            (8, 7),
            (12, 7),
            (16, 8),
            (16, 15),
            (8, 32),
            (16, 128),
            (10, 8),
            (8, 8),
            (8, None),
        ):
            args = ServerArgs(
                model_path="dummy",
                device="npu",
                speculative_algorithm="DFLASH",
                speculative_draft_model_path="dummy",
                speculative_dflash_tree_budget=budget,
                speculative_use_block_verification=(block, budget) == (8, 8),
                speculative_dflash_block_size=block,
            )
            with (
                patch.object(hook, "_load_draft_hf_config", return_value={}),
                patch.object(hook, "_resolve_dflash_draft_attention_backend"),
                patch.object(hook, "_resolve_dflash_mla_draft_window"),
                patch.object(hook, "_resolve_dflash_draft_kv_ring"),
            ):
                if args.speculative_use_block_verification:
                    with self.assertRaisesRegex(ValueError, "block verification"):
                        hook._handle_dflash(args)
                    continue
                if block == 10:
                    with self.assertRaisesRegex(ValueError, "draft blocks"):
                        hook._handle_dflash(args)
                    continue
                hook._handle_dflash(args)
            cfg = hook.resolving_view(args)
            width = budget + 1 if budget is not None else block
            self.assertEqual(cfg.speculative_num_draft_tokens, width)
            self.assertEqual(cfg.speculative_dflash_block_size, block)
            get_width = spec_info.SpeculativeAlgorithm.DFLASH.get_num_tokens_per_req_for_target_verify
            with patch.object(spec_info, "get_spec_config", return_value=cfg):
                self.assertEqual(get_width(width, True), block)
                self.assertEqual(get_width(width, False), width)
                for draft, expected in ((True, block), (False, width)):
                    dummy = spec_info.create_dummy_verify_input(
                        spec_info.SpeculativeAlgorithm.DFLASH, None, expected, draft
                    )
                    self.assertEqual(dummy.draft_token_num, expected)
            from sglang.srt.mem_cache import allocation_sizing
            from sglang.srt.speculative import verify_progress

            with (
                patch.object(verify_progress, "get_spec", return_value=cfg),
                patch.object(
                    verify_progress,
                    "max_speculative_num_draft_tokens",
                    return_value=width,
                ),
            ):
                self.assertEqual(
                    verify_progress.max_decode_span(
                        spec_info.SpeculativeAlgorithm.DFLASH
                    ),
                    min(block, width),
                )

            with (
                patch.object(allocation_sizing, "get_spec", return_value=cfg),
                patch.object(
                    allocation_sizing,
                    "max_speculative_num_draft_tokens",
                    return_value=width,
                ),
                patch.object(
                    allocation_sizing, "get_alloc_page_size", return_value=128
                ),
            ):
                self.assertEqual(
                    allocation_sizing.get_decode_ahead(), 2 * max(block, width)
                )

    def test_budget_bounds(self):
        for budget in (0, 129):
            with self.assertRaises(ValueError):
                DFlashTree.allocate(1, budget, "cpu")
        for budget in (1, 32, 128):
            tree = DFlashTree.allocate(1, budget, "cpu")
            self.assertEqual(tree.first_child.shape, (1, budget + 1))

    @unittest.skipUnless(
        hasattr(torch, "npu") and torch.npu.is_available(), "Ascend NPU"
    )
    def test_short_block_limits_tree_depth(self):
        from sglang.srt.speculative.dflash_megatree import build_dflash_tree

        for block in (8, 12):
            ids = torch.arange((block - 1) * 64, device="npu").view(1, -1, 64)
            scores = torch.zeros(1, block - 1, 64, 64, device="npu")
            scores[..., 0] = 20
            tree = build_dflash_tree(
                ids, scores, DFlashTree.allocate(1, 15, "npu"), block_size=block
            )
            self.assertEqual(tree.depths.max().item(), block - 1)
            self.assertEqual(tree.num_nodes.item(), 15)

    @unittest.skipUnless(
        hasattr(torch, "npu") and torch.npu.is_available(), "Ascend NPU"
    )
    def test_pruned_lattice_matches_full_tree(self):
        from sglang.srt.speculative.dflash_megatree import build_dflash_tree

        torch.manual_seed(123)
        ids = torch.arange(3 * 15 * 64, device="npu").view(3, 15, 64)
        scores = torch.randn(3, 15, 64, 64).to("npu")
        scores[1].zero_()  # Ties exercise sibling ordering.
        scores[2, :, :, 0] = 100  # A chain reaches the last retained depth.
        for budget in (1, 2, 7, 8, 14, 15, 16, 32):
            with self.subTest(budget=budget):
                full = build_dflash_tree(
                    ids, scores, DFlashTree.allocate(3, budget, "npu")
                )
                short = build_dflash_tree(
                    ids[:, :budget],
                    scores[:, :budget],
                    DFlashTree.allocate(3, budget, "npu"),
                )
                for name in full.__struct_fields__:
                    torch.testing.assert_close(
                        getattr(full, name), getattr(short, name)
                    )
                # Sparse verification uses the most recently prepended child
                # to detect a later non-adjacent read of a parent's snapshot.
                for parents, children in zip(
                    full.parents.tolist(), full.first_child.tolist()
                ):
                    newest = [-1] * (budget + 1)
                    for child, parent in enumerate(parents, 1):
                        newest[parent] = child
                    self.assertEqual(children, newest)
        with self.assertRaises(ValueError):
            build_dflash_tree(
                ids[:, :7], scores[:, :7], DFlashTree.allocate(3, 8, "npu")
            )

    @unittest.skipUnless(
        hasattr(torch, "npu") and torch.npu.is_available(), "Ascend NPU"
    )
    def test_best_first_branches(self):
        from sglang.srt.speculative.dflash_megatree import build_dflash_tree

        ids = torch.arange(15 * 64, device="npu").view(1, 15, 64)
        scores = torch.full((1, 15, 64, 64), -100.0, device="npu")
        # Root probabilities 0.6 and 0.4. A's children split its mass
        # uniformly, so B and B's strongest child both outrank A's children.
        scores[:, 0, :, 0] = 0.405465
        scores[:, 0, :, 1] = 0
        scores[:, 1, 1, 5] = 0
        tree = build_dflash_tree(ids, scores, DFlashTree.allocate(1, 3, "npu"))
        self.assertEqual(tree.tokens.tolist(), [[0, 1, 69]])
        self.assertEqual(tree.parents.tolist(), [[0, 0, 2]])
        self.assertEqual(tree.depths.tolist(), [[1, 1, 2]])
        self.assertEqual(tree.visibility[0, 2].tolist(), [False, True, True])


if __name__ == "__main__":
    unittest.main()
