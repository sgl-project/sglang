"""Equivalence tests for the EagleDraftWorker topk=1 chain fast path.

For topk=1 the draft tree degenerates to a chain, so `draft_forward` skips the
cat/topk/sort/gather of the slow path and returns pre-allocated constants. These
tests check that the pre-allocated `parent_list` / `top_scores_index` match the
slow path (`organize_draft_results`) for num_steps in {1, 2, 3, 4}.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import torch

from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_context, get_spec
from sglang.srt.speculative.adaptive_runtime_state import SpecRuntimeState
from sglang.srt.speculative.eagle_info import EagleDraftInput, EagleVerifyInput
from sglang.srt.speculative.eagle_utils import organize_draft_results
from sglang.srt.speculative.eagle_worker_v2 import EagleDraftWorker, EAGLEWorkerV2
from sglang.test.ci.ci_register import register_amd_ci, register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=20, stage="extra-a", runner_config="1-gpu-small-amd")


register_cpu_ci(est_time=3, suite="base-a-test-cpu")

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def _fake_server_args(**fields):
    """server_args stand-in: carries fields and the override() entry point."""
    ns = SimpleNamespace(**fields)

    def _override(source, **updates):
        for key, value in updates.items():
            setattr(ns, key, value)

    ns.override = _override
    return ns


def _make_chain_lists(num_steps: int, bs: int):
    """Build the (score, token, parents) lists a topk=1 chain produces.

    Shapes/values mirror `select_top_k_tokens` for topk=1: each step yields one
    token; the first step's parents are [-1, 0], later steps' parents are [i].
    """
    score_list, token_list, parents_list = [], [], []
    for i in range(num_steps):
        # Strictly decreasing scores, as a real chain produces (cumulative probs).
        score_list.append(torch.full((bs, 1, 1), float(num_steps - i), device=DEVICE))
        token_list.append(
            torch.arange(i * bs, (i + 1) * bs, device=DEVICE).unsqueeze(1)
        )
        if i == 0:
            parents_list.append(
                torch.tensor([-1, 0], dtype=torch.long, device=DEVICE).repeat(bs, 1)
            )
        else:
            parents_list.append(torch.full((bs, 1), i, dtype=torch.long, device=DEVICE))
    return score_list, token_list, parents_list


def _make_worker(num_steps: int, num_draft_tokens: int):
    worker = object.__new__(EagleDraftWorker)
    worker.topk = 1
    worker.device = DEVICE
    worker.speculative_num_steps = num_steps
    worker.speculative_num_draft_tokens = num_draft_tokens
    worker.server_args = _fake_server_args(
        cuda_graph_config=SimpleNamespace(decode=SimpleNamespace(max_bs=8)),
        max_running_requests=8,
    )
    return worker


class TestEagleWorkerV2Topk1FastPath(CustomTestCase):
    def setUp(self):
        # _rebuild_topk1_chain_buffers sizes its preallocation from the
        # published config: get_exec().graph.cuda_graph_config stays None on
        # the dummy-boundary publish (no resolution), so
        # get_schedule().max_running_requests alone sizes the buffers.
        override = get_context().override_server_args(max_running_requests=8)
        override.install()
        self.addCleanup(override.restore)

    def test_fast_path_matches_slow_path(self):
        bs = 3
        for num_steps in (1, 2, 3, 4):
            with self.subTest(num_steps=num_steps):
                num_draft_tokens = num_steps + 1
                worker = _make_worker(num_steps, num_draft_tokens)
                worker._rebuild_topk1_chain_buffers()

                score_list, token_list, parents_list = _make_chain_lists(num_steps, bs)
                ref_parent, ref_index, ref_tokens = organize_draft_results(
                    score_list, token_list, parents_list, num_draft_tokens
                )

                fast_parent = worker._topk1_parents_prealloc[:bs]
                fast_index = worker._topk1_score_indices_prealloc[:bs]
                fast_tokens = torch.cat(token_list, dim=1)

                self.assertEqual(fast_parent.shape, ref_parent.shape)
                self.assertEqual(fast_parent.tolist(), ref_parent.long().tolist())
                self.assertEqual(fast_index.tolist(), ref_index.long().tolist())
                self.assertEqual(fast_tokens.tolist(), ref_tokens.tolist())

    def test_idle_verify_input_keeps_required_layout_tensors(self):
        verify_input = EagleVerifyInput.create_idle_input(
            topk=1,
            spec_steps=3,
            num_verify_tokens=4,
            device=DEVICE,
        )

        self.assertEqual(verify_input.custom_mask.dtype, torch.bool)
        self.assertEqual(verify_input.custom_mask.shape, (0,))
        self.assertEqual(verify_input.positions.dtype, torch.int64)
        self.assertEqual(verify_input.positions.shape, (0,))


class TestEagleWorkerV2ZeroStepVerifyInput(CustomTestCase):
    def test_zero_step_verify_candidates_are_int64(self):
        """The steps=0 verify input must carry int64 candidates, the only dtype the
        greedy and sampling verify kernels accept."""
        worker = object.__new__(EAGLEWorkerV2)
        worker.device = DEVICE
        worker.topk = 1
        worker._target_worker = SimpleNamespace(
            model_runner=SimpleNamespace(attn_backend=SimpleNamespace(verify_mask=None))
        )
        bonus_tokens = torch.tensor([11, 22, 33], dtype=torch.int32, device=DEVICE)
        batch = SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            spec_info=EagleDraftInput(bonus_tokens=bonus_tokens),
            seq_lens=torch.tensor([5, 6, 7], dtype=torch.int64, device=DEVICE),
            seq_lens_sum=18,
            seq_lens_cpu=None,
        )

        verify_input = worker._build_trivial_verify_input(batch)

        self.assertEqual(verify_input.draft_token.dtype, torch.int64)
        self.assertEqual(verify_input.draft_token.tolist(), [11, 22, 33])


class TestEagleWorkerV2BackendFallback(CustomTestCase):
    def setUp(self):
        # The adaptive state-machine paths write live spec switches through
        # get_context().override, which needs a published config.
        override = get_context().override_server_args()
        override.install()
        self.addCleanup(override.restore)

    def _make_adaptive_worker(self, runner_attn_backend):
        """An EAGLEWorkerV2 with a draft worker whose state-machine fields are
        filled with sentinels, sufficient to drive _override_worker_state /
        apply_runtime_state without touching the GPU."""
        draft_runner = SimpleNamespace(
            draft_attn_backend=object(),
            attn_backend=runner_attn_backend,
        )
        draft_worker = SimpleNamespace(
            speculative_num_steps=2,
            speculative_num_draft_tokens=3,
            draft_attn_backend=object(),
            draft_extend_attn_backend=object(),
            cuda_graph_runner=object(),
            cuda_graph_runner_for_draft_extend=object(),
            draft_runner=draft_runner,
            _topk1_parents_prealloc=None,
            _topk1_score_indices_prealloc=None,
            # _override_worker_state / apply_runtime_state call this hook; the
            # topk=1 buffers are exercised by the fast-path tests above.
            _rebuild_topk1_chain_buffers=lambda: None,
        )
        worker = object.__new__(EAGLEWorkerV2)
        worker._draft_worker = draft_worker
        worker._target_worker = SimpleNamespace(
            model_runner=SimpleNamespace(
                attn_backend=object(), decode_cuda_graph_runner=object()
            )
        )
        worker.speculative_num_steps = 2
        worker.speculative_num_draft_tokens = 3
        worker.server_args = _fake_server_args(
            speculative_num_steps=2,
            speculative_num_draft_tokens=3,
            cuda_graph_bs_decode=None,
            disable_cuda_graph=False,
        )
        return worker, draft_worker

    def test_override_worker_state_restores_runner_attn_backend(self):
        # build_adaptive_runtime_state runs init_attention_backend inside this
        # context for each candidate step; the runner backend it assigns must
        # not leak into the live worker.
        initial_backend = object()
        candidate_backend = object()
        worker, dw = self._make_adaptive_worker(initial_backend)

        with worker._override_worker_state(3, 4):
            dw.draft_runner.attn_backend = candidate_backend
            self.assertIs(dw.draft_runner.attn_backend, candidate_backend)

        self.assertIs(dw.draft_runner.attn_backend, initial_backend)

    def _make_runtime_state(
        self,
        steps: int,
        parents=None,
        score_indices=None,
    ) -> SpecRuntimeState:
        return SpecRuntimeState(
            speculative_num_steps=steps,
            speculative_num_draft_tokens=steps + 1,
            draft_attn_backend=object(),
            cuda_graph_runner=object(),
            target_attn_backend=object(),
            target_graph_runner=object(),
            draft_extend_attn_backend=object(),
            cuda_graph_runner_for_draft_extend=object(),
            topk1_parents_prealloc=parents,
            topk1_score_indices_prealloc=score_indices,
        )

    def test_apply_runtime_state_reuses_cached_topk1_buffers(self):
        # Include empty-width buffers (steps=0 and steps=1 have shape (max_bs, 0))
        # to ensure we check `is not None` rather than tensor truthiness.
        for steps, parent_width in ((0, 0), (1, 0), (3, 3)):
            with self.subTest(steps=steps):
                worker, dw = self._make_adaptive_worker(object())
                dw._rebuild_topk1_chain_buffers = Mock()
                parents = torch.arange(
                    -1, parent_width - 1, dtype=torch.long, device=DEVICE
                ).repeat(4, 1)
                score_indices = torch.arange(
                    steps, dtype=torch.long, device=DEVICE
                ).repeat(4, 1)
                state = self._make_runtime_state(
                    steps=steps, parents=parents, score_indices=score_indices
                )

                worker.apply_runtime_state(state)

                dw._rebuild_topk1_chain_buffers.assert_not_called()
                self.assertIs(dw._topk1_parents_prealloc, parents)
                self.assertIs(dw._topk1_score_indices_prealloc, score_indices)

    def test_apply_runtime_state_falls_back_when_cached_buffers_missing(self):
        worker, dw = self._make_adaptive_worker(object())
        dw._rebuild_topk1_chain_buffers = Mock()
        state = self._make_runtime_state(steps=3, parents=None, score_indices=None)

        worker.apply_runtime_state(state)

        dw._rebuild_topk1_chain_buffers.assert_called_once()

    def test_apply_runtime_state_coalesces_overrides_log(self):
        worker, dw = self._make_adaptive_worker(object())
        dw._rebuild_topk1_chain_buffers = Mock()
        state_1 = self._make_runtime_state(
            steps=1,
            parents=torch.empty((4, 0), dtype=torch.long, device=DEVICE),
            score_indices=torch.zeros((4, 1), dtype=torch.long, device=DEVICE),
        )
        state_3 = self._make_runtime_state(
            steps=3,
            parents=torch.arange(-1, 2, dtype=torch.long, device=DEVICE).repeat(4, 1),
            score_indices=torch.arange(3, dtype=torch.long, device=DEVICE).repeat(4, 1),
        )

        for _ in range(100):
            worker.apply_runtime_state(state_1)
            worker.apply_runtime_state(state_3)

        self.assertEqual(len(get_context().overrides_log()), 1)
        self.assertEqual(get_spec().speculative_num_steps, 3)
        self.assertEqual(get_spec().speculative_num_draft_tokens, 4)

    def test_override_worker_state_restores_cached_topk1_buffers(self):
        worker, dw = self._make_adaptive_worker(object())
        orig_parents = torch.arange(-1, 1, dtype=torch.long, device=DEVICE).repeat(4, 1)
        orig_score_indices = torch.arange(2, dtype=torch.long, device=DEVICE).repeat(
            4, 1
        )
        dw._topk1_parents_prealloc = orig_parents
        dw._topk1_score_indices_prealloc = orig_score_indices
        dw._rebuild_topk1_chain_buffers = Mock()

        with worker._override_worker_state(3, 4):
            # Inside the scope, override still rebuilds for the temporary step.
            dw._rebuild_topk1_chain_buffers.assert_called_once()
            dw._rebuild_topk1_chain_buffers.reset_mock()

        # On exit, original cached buffers are restored directly without rebuilding.
        dw._rebuild_topk1_chain_buffers.assert_not_called()
        self.assertIs(dw._topk1_parents_prealloc, orig_parents)
        self.assertIs(dw._topk1_score_indices_prealloc, orig_score_indices)


if __name__ == "__main__":
    unittest.main()
