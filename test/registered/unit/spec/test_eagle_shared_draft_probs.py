"""Capacity and reuse of the draft-probs buffer EAGLE's captured drafts share."""

import unittest
from types import MethodType, SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    CudaGraphConfig,
    PhaseConfig,
)
from sglang.srt.speculative import eagle_worker_v2 as eagle
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.kits.attention_unittest.runner_modes import (
    speculative_draft_runner as draft_kit,
)
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=4, suite="base-a-test-cpu")

VOCAB = 32


def _graphs(max_bs, backend=Backend.FULL):
    decode = PhaseConfig(backend=backend, bs=[max_bs], max_bs=max_bs)
    return SimpleNamespace(
        graph=SimpleNamespace(cuda_graph_config=CudaGraphConfig(decode=decode))
    )


def _probs(bs, steps, seed=0):
    gen = torch.Generator().manual_seed(seed)
    return [torch.rand(bs, VOCAB, generator=gen) for _ in range(steps)]


class _EagerCase(CustomTestCase):
    def setUp(self):
        super().setUp()
        capturing = patch.object(
            torch.cuda, "is_current_stream_capturing", return_value=False
        )
        capturing.start()
        self.addCleanup(capturing.stop)


class TestSharedDraftProbs(_EagerCase):
    def _worker(self, max_bs):
        # The real methods over a stand-in holding only the state they read.
        worker = SimpleNamespace(
            draft_probs_need_vocab_scatter=False,
            _draft_probs_max_bs=max_bs,
            _draft_probs_out=None,
            _draft_probs_aliased=False,
        )
        for name in ("_build_verify_draft_probs", "_stack_draft_probs"):
            setattr(
                worker, name, MethodType(getattr(eagle.EAGLEWorkerV2, name), worker)
            )
        return worker

    def test_only_a_captured_draft_graph_needs_rows(self):
        for hip, steps, exec_config, rows in (
            (True, 3, _graphs(128), 128),
            (True, 2, _graphs(128), 128),
            # A one-step draft has no decode graph even when the target does.
            (True, 1, _graphs(128), 0),
            (True, 3, _graphs(128, Backend.DISABLED), 0),
            (
                True,
                3,
                SimpleNamespace(graph=SimpleNamespace(cuda_graph_config=None)),
                0,
            ),
            (False, 3, _graphs(128), 0),
        ):
            with (
                self.subTest(hip=hip, steps=steps, rows=rows),
                patch.object(eagle, "_is_hip", hip),
                patch.object(eagle, "get_exec", return_value=exec_config),
            ):
                self.assertEqual(eagle._resolve_draft_probs_max_bs(steps), rows)

    def test_no_rows_means_an_ordinary_stack_that_is_not_kept(self):
        worker = self._worker(0)
        for seed in range(2):
            probs = _probs(1, 1, seed)
            out = worker._build_verify_draft_probs(probs, None)
            torch.testing.assert_close(out, torch.stack(probs, dim=1))
            self.assertFalse(worker._draft_probs_aliased)
            self.assertIsNone(worker._draft_probs_out)

    def test_batches_share_one_allocation(self):
        worker = self._worker(8)
        first = worker._build_verify_draft_probs(_probs(8, 3), None)
        probs = _probs(5, 3, seed=1)
        second = worker._build_verify_draft_probs(probs, None)
        torch.testing.assert_close(second, torch.stack(probs, dim=1))
        self.assertTrue(worker._draft_probs_aliased)
        self.assertEqual(first.data_ptr(), second.data_ptr())
        self.assertEqual(worker._draft_probs_out.shape, (8, 3, VOCAB))

    def test_a_batch_over_the_cap_allocates_nothing_shared(self):
        worker = self._worker(4)
        probs = _probs(5, 3)
        out = worker._build_verify_draft_probs(probs, None)
        torch.testing.assert_close(out, torch.stack(probs, dim=1))
        self.assertFalse(worker._draft_probs_aliased)
        self.assertIsNone(worker._draft_probs_out)

    def test_a_raised_cap_replaces_the_smaller_buffer(self):
        # An adaptive-spec capture override can raise it between two drafts.
        worker = self._worker(4)
        captured = worker._build_verify_draft_probs(_probs(4, 3), None)
        kept = captured.clone()
        worker._draft_probs_max_bs = 8
        probs = _probs(8, 3, seed=1)
        out = worker._build_verify_draft_probs(probs, None)
        torch.testing.assert_close(out, torch.stack(probs, dim=1))
        self.assertTrue(worker._draft_probs_aliased)
        # The graph captured over the old buffer still owns it.
        torch.testing.assert_close(captured, kept)


class TestEagleHarness(_EagerCase):
    def test_the_attention_kit_builds_and_drafts_through_the_shared_buffer(self):
        for hip in (False, True):
            for topk, steps in ((1, 1), (1, 3), (2, 3)):
                with (
                    self.subTest(hip=hip, topk=topk, steps=steps),
                    patch.object(eagle, "_is_hip", hip),
                    patch.object(eagle, "get_exec", return_value=_graphs(4)),
                    patch.object(
                        draft_kit.EAGLEWorkerV2, "_init_dsa_index_share_state"
                    ),
                    patch.object(
                        eagle, "build_topk1_chain_buffers", return_value=(None, None)
                    ),
                ):
                    harness = draft_kit._EagleWorkerHarness(
                        fixture=SimpleNamespace(
                            runner=SimpleNamespace(
                                server_args=None,
                                model_config=SimpleNamespace(vocab_size=VOCAB),
                                device="cpu",
                            )
                        ),
                        draft_attn_backend=None,
                        model_forward=None,
                        settings=SimpleNamespace(
                            topk=topk,
                            speculative_num_steps=steps,
                            speculative_num_draft_tokens=steps + 1,
                        ),
                    )
                    shared = hip and steps > 1
                    self.assertEqual(harness._draft_probs_max_bs, 4 if shared else 0)
                    probs = _probs(2, steps)
                    out = harness._build_verify_draft_probs(probs, None)
                    torch.testing.assert_close(out, torch.stack(probs, dim=1))
                    self.assertEqual(harness._draft_probs_aliased, shared)


if __name__ == "__main__":
    unittest.main()
