"""The scheduler's graph admission must reach the DFLASH draft runner."""

import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.speculative import dflash_worker_v2
from sglang.srt.speculative.dflash_info_v2 import DFlashDraftInputV2
from sglang.srt.speculative.dflash_worker_v2 import DFlashWorkerV2
from sglang.srt.speculative.draft_worker_common import make_draft_block_spec_info
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestDFlashDraftGraphEligibility(unittest.TestCase):
    def test_scheduler_admission_reaches_the_draft_forward_batch(self):
        worker = object.__new__(DFlashWorkerV2)
        worker.device = "cpu"
        worker.block_size = 2
        worker.draft_model = SimpleNamespace()
        embedding = torch.nn.Embedding(16, 4)
        target_model = SimpleNamespace(
            get_input_embeddings=lambda: embedding, lm_head=torch.nn.Linear(4, 16)
        )
        iteration_ids = SimpleNamespace(bind=Mock())
        target_translator = SimpleNamespace(plan=Mock(return_value=iteration_ids))
        draft_translator = SimpleNamespace()
        worker.model_runner = SimpleNamespace(
            runner_ids=target_translator,
            model=target_model,
            req_to_token_pool=SimpleNamespace(
                req_to_token=torch.arange(16).view(1, 16)
            ),
        )
        worker._target_worker = SimpleNamespace(model_runner=worker.model_runner)
        # Stop at the actual runner boundary, before target verification.
        worker.draft_model_runner = SimpleNamespace(
            runner_ids=draft_translator,
            forward=Mock(side_effect=StopIteration),
        )
        worker.draft_owns_attention = False
        worker._draft_block_ids_buf = None
        worker._draft_block_spec_info = make_draft_block_spec_info(
            draft_token_num=2, device="cpu"
        )
        worker._block_pos_offsets = torch.arange(2)
        worker._use_triton_prepare_block = False
        worker._mask_token_id = 2
        worker._full_embed_gpu = None
        worker._noise_embed_scale = 1.0
        worker.use_compact_draft_cache = False
        worker.draft_kv_ring = None
        worker.selector = None
        worker.lilicorr = None
        worker._tree = None
        worker._info_dumper = Mock()

        draft_input = DFlashDraftInputV2.create_idle_input(device="cpu")
        draft_input.bonus_tokens = torch.tensor([1])
        batch = SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            is_extend_in_batch=False,
            sampling_info=None,
            spec_info=draft_input,
            seq_lens=torch.tensor([3]),
            seq_lens_cpu=torch.tensor([3]),
            req_pool_indices=torch.tensor([0]),
        )
        # A bound runtime that returns None hands the round to the stock one.
        declining = Mock()
        declining.decode_round.return_value = None
        for allowed, runtime in ((False, None), (True, None), (True, declining)):
            batch.can_run_decode_cuda_graph = allowed
            worker._runtime = runtime
            with (
                self.subTest(allowed=allowed, runtime=runtime),
                patch.object(
                    dflash_worker_v2, "draft_tp_context", return_value=nullcontext()
                ),
                patch.object(torch.Tensor, "record_stream"),
                patch.object(torch, "get_device_module", return_value=Mock()),
                patch.object(
                    dflash_worker_v2,
                    "assign_extend_cache_locs_func",
                    return_value=torch.tensor([3, 4]),
                ),
                patch.object(
                    dflash_worker_v2, "enable_num_token_non_padded", return_value=False
                ),
                self.assertRaises(StopIteration),
            ):
                worker.forward_batch_generation(batch)
            forward_batch = worker.draft_model_runner.forward.call_args.args[0]
            iteration_ids.bind.assert_called_with(forward_batch, draft_translator)
            self.assertIs(forward_batch.can_run_decode_cuda_graph, allowed)
            self.assertEqual(forward_batch.forward_mode, ForwardMode.TARGET_VERIFY)
            torch.testing.assert_close(forward_batch.input_ids, torch.tensor([1, 2]))
        declining.decode_round.assert_called_once_with(
            batch, on_publish=None, grammar_barrier=None
        )
        # Otherwise it runs the whole round: nothing of the stock round launches.
        taking = Mock()
        taking.decode_round.return_value = "the runtime's round"
        worker._runtime = taking
        worker.draft_model_runner.forward.reset_mock()
        self.assertEqual(
            worker.forward_batch_generation(batch, grammar_barrier=print),
            "the runtime's round",
        )
        taking.decode_round.assert_called_once_with(
            batch, on_publish=None, grammar_barrier=print
        )
        worker.draft_model_runner.forward.assert_not_called()

    def test_tree_verify_follows_its_resolved_switch(self):
        """With speculative_dflash_tree_verify off, a target that supports trees
        still verifies chains: the worker makes no tree buffers."""
        worker = object.__new__(DFlashWorkerV2)
        worker.device = "cuda"
        worker.selector = SimpleNamespace(top_k=8)
        worker.block_size = dflash_worker_v2.TREE_NODES
        worker.page_size = 1
        worker._verify_planner = worker._runtime = None
        model = SimpleNamespace(supports_tree_verify=lambda: True)
        worker._target_worker = SimpleNamespace(
            model_runner=SimpleNamespace(model=model)
        )
        graph = SimpleNamespace(
            cuda_graph_config=SimpleNamespace(decode=SimpleNamespace(bs=[1, 8]))
        )
        for enabled in (True, False):
            spec = SimpleNamespace(
                speculative_dflash_tree_verify=enabled,
                speculative_dflash_draft_kv_ring=False,
            )
            with (
                self.subTest(enabled=enabled),
                patch.object(dflash_worker_v2, "get_spec", return_value=spec),
                patch.object(
                    dflash_worker_v2,
                    "get_exec",
                    return_value=SimpleNamespace(graph=graph),
                ),
                patch.object(dflash_worker_v2, "is_cuda", return_value=True),
                patch.object(dflash_worker_v2, "SIMULATE_ACC_LEN", 0),
                patch.object(
                    dflash_worker_v2, "tree_buffers", return_value="tree"
                ) as make,
            ):
                self.assertEqual(
                    worker._maybe_tree_buffers(), "tree" if enabled else None
                )
                if enabled:
                    make.assert_called_once_with("cuda", 8)

    def test_tree_stats_count_trees_that_differ_from_the_chain(self):
        """A tree branches when any node's parent is not the previous node; padded
        rows past the batch are not counted."""
        from sglang.srt.speculative.dflash_tree import TreeBuffers, TreeStats

        tree = TreeBuffers(max_bs=5, device="cpu")
        stats = TreeStats(tree)
        tree.parent[1, 2] = 0  # node 2 hangs off the anchor
        tree.parent[3, 7] = 4
        tree.parent[4, 1] = -1  # past bs
        stats.record(tree=tree, bs=4, commit_lens=torch.tensor([3, 5, 1, 2, 8]))
        self.assertEqual(stats._counts.tolist(), [4, 2, 11, 7])
        stats.log()

    def test_tree_accept_is_chosen_once(self):
        """With stats off the worker holds the plain accept_tree, so a greedy tree
        accept checks nothing per step; with them on, each accept is recorded."""
        from sglang.srt.speculative import dflash_tree

        tree = dflash_tree.TreeBuffers(max_bs=2, device="cpu")
        plain = dflash_tree.select_tree_accept(tree, record_stats=False)
        self.assertIs(plain, dflash_tree.accept_tree)
        recorded = dflash_tree.select_tree_accept(tree, record_stats=True)
        result = ("out", torch.tensor([3, 5]), "bonus")
        with patch.object(dflash_tree, "accept_tree", return_value=result) as accept:
            out, commit_lens, bonus = recorded(tree=tree, kv_move=None)
        self.assertEqual((out, bonus), ("out", "bonus"))
        self.assertIs(commit_lens, result[1])
        accept.assert_called_once_with(tree=tree, kv_move=None)
        self.assertEqual(recorded.__self__._counts.tolist(), [2, 0, 8, 0])

    def test_tree_lookup_skips_cuda_on_other_devices(self):
        """A target decode graph captured on XPU must verify chains without asking
        CUDA for its current device."""
        from sglang.srt.speculative.dflash_tree import tree_buffers, tree_max_batch

        with patch.object(torch.cuda, "current_device", side_effect=RuntimeError):
            self.assertIsNone(tree_buffers("xpu", max_bs=8))
            self.assertEqual(tree_max_batch(SimpleNamespace(device="xpu")), 0)


if __name__ == "__main__":
    unittest.main()
