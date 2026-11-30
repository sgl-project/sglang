"""Which batches DFLASH verifies inside the extend forward, and its tree verify."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.layers.cp import base as cp_base
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo, SamplingFacts
from sglang.srt.speculative import dflash_utils, dflash_worker_v2
from sglang.srt.speculative.dflash_worker_v2 import DFlashWorkerV2
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestDFlashMixedVerifyGate(unittest.TestCase):
    def test_context_parallel_takes_the_plain_mixed_step(self):
        """A context-parallel forward runs the stock attention, which has no tree
        mask, so a mixed batch under CP must not carry verify rows; the running
        requests take the plain mixed step, and the scheduler budgets one row
        each for them instead of a verify block."""
        worker = object.__new__(DFlashWorkerV2)
        worker._target_logits_processor = object()
        worker._is_domino = False
        worker.lilicorr = None
        worker._need_mamba_verify_commit = False
        worker._verify_planner = None
        worker._runtime = None
        worker.draft_kv_ring = None
        worker.model_runner = SimpleNamespace(prefill_cuda_graph_runner=None)
        batch = SimpleNamespace(
            forward_mode=ForwardMode.MIXED,
            decoding_reqs=[object()],
            sampling_info=SamplingBatchInfo.greedy(2, vocab_size=16, device="cpu"),
            has_grammar=False,
            return_logprob=False,
            return_hidden_states=False,
            seq_lens_cpu=torch.tensor([64, 8]),
            hisparse_coordinator=None,
        )
        parallel = SimpleNamespace(
            attn_dp_enabled=False, pp_group=SimpleNamespace(world_size=1)
        )
        spec = SimpleNamespace(
            speculative_dflash_mixed_verify=True, speculative_num_draft_tokens=8
        )
        with (
            patch.object(dflash_utils, "get_parallel", return_value=parallel),
            patch.object(dflash_utils, "get_spec", return_value=spec),
        ):
            for strategy, runs, rows in ((False, True, 8), (object(), False, 1)):
                # The configuration part is read once per process.
                dflash_utils.mixed_verify_configured.cache_clear()
                self.addCleanup(dflash_utils.mixed_verify_configured.cache_clear)
                with (
                    self.subTest(cp=strategy is not False),
                    patch.object(cp_base, "_STRATEGY", strategy),
                ):
                    self.assertEqual(worker._runs_mixed_verify(batch), runs)
                    self.assertEqual(
                        dflash_utils.mixed_decode_tokens_per_request(is_dflash=True),
                        rows,
                    )

    def test_only_plain_greedy_batches_verify_in_the_mixed_step(self):
        """The verify rows of a mixed step take the target argmax with no sampling
        stage, so a batch that samples, has a stage editing the logits (grammar,
        watermark, penalties, logit_bias, custom processor), or returns sampling
        masks must take the plain mixed step."""
        worker = object.__new__(DFlashWorkerV2)
        worker._target_logits_processor = object()
        worker._is_domino = False
        worker.lilicorr = None
        worker._need_mamba_verify_commit = False
        worker._verify_planner = None
        worker._runtime = None
        worker.draft_kv_ring = None
        worker.model_runner = SimpleNamespace(prefill_cuda_graph_runner=None)

        def batch(*, has_grammar=False, mask_rows=None, **facts):
            info = SamplingBatchInfo.greedy(2, vocab_size=16, device="cpu")
            info.facts = SamplingFacts(**{"all_greedy": True, **facts})
            info.sampling_mask_batch_indices = mask_rows
            return SimpleNamespace(
                forward_mode=ForwardMode.MIXED,
                decoding_reqs=[object()],
                sampling_info=info,
                has_grammar=has_grammar,
                return_logprob=False,
                return_hidden_states=False,
                seq_lens_cpu=torch.tensor([64, 8]),
                hisparse_coordinator=None,
            )

        cases = {
            "greedy": (batch(), True),
            "sampled": (batch(all_greedy=False), False),
            "batch grammar": (batch(has_grammar=True), False),
            "sampling masks": (batch(mask_rows=torch.tensor([0])), False),
        }
        for stage in (
            "grammar",
            "watermark",
            "penalties",
            "logit_bias",
            "custom_logit_processor",
        ):
            cases[stage] = (batch(**{stage: True}), False)
        with patch.object(dflash_worker_v2, "mixed_verify_configured", lambda: True):
            for name, (b, runs) in cases.items():
                with self.subTest(name):
                    self.assertEqual(worker._runs_mixed_verify(b), runs)

    def test_decode_batches_skip_the_configuration_check(self):
        """Every DFLASH decode step asks the gate; a non-mixed batch answers from
        its forward mode alone."""
        worker = object.__new__(DFlashWorkerV2)
        configured = Mock(return_value=True)
        with patch.object(dflash_worker_v2, "mixed_verify_configured", configured):
            batch = SimpleNamespace(forward_mode=ForwardMode.DECODE)
            self.assertFalse(worker._runs_mixed_verify(batch))
        configured.assert_not_called()


class TestDFlashTreeVerify(unittest.TestCase):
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
