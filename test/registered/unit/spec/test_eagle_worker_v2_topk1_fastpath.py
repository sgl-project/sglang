"""Equivalence tests for the EagleDraftWorker topk=1 chain fast path.

For topk=1 the draft tree degenerates to a chain, so `draft_forward` skips the
cat/topk/sort/gather of the slow path and returns pre-allocated constants. These
tests check that the pre-allocated `parent_list` / `top_scores_index` match the
slow path (`organize_draft_results`) for num_steps in {1, 2, 3, 4}.
"""

import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.managers.scheduler_components.batch_result_processor import (
    SchedulerBatchResultProcessor,
)
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_context
from sglang.srt.speculative import eagle_worker_v2 as eagle_mod
from sglang.srt.speculative.adaptive_runtime_state import (
    AdaptiveController,
    SpecRuntimeState,
)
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


class _WarmCatchUpFakePolicy:
    candidate_steps = [0, 3]

    def __init__(self, target_step: int = 0):
        self.target_step = target_step

    def set_cuda_graph_bs(self, cuda_graph_bs):
        pass

    def get_steps_for_batch(self, batch_size: int) -> int:
        return self.target_step

    def on_verify_complete(self, num_correct_drafts_per_req, batch_size):
        return None

    def cuda_graph_bs_for_step(self, step: int):
        return None


def _make_stub_runtime_state(steps: int) -> SpecRuntimeState:
    return SpecRuntimeState(
        speculative_num_steps=steps,
        speculative_num_draft_tokens=steps + 1,
        draft_attn_backend=None,
        cuda_graph_runner=None,
        target_attn_backend=None,
        target_graph_runner=None,
        draft_extend_attn_backend=None,
        cuda_graph_runner_for_draft_extend=None,
    )


class TestZeroStepWarmCatchUp(CustomTestCase):
    def _make_worker(self, initial_steps: int = 0):
        worker = object.__new__(eagle_mod.EAGLEWorkerV2)
        worker.device = DEVICE
        worker.topk = 1
        worker.speculative_num_steps = initial_steps
        worker.speculative_num_draft_tokens = initial_steps + 1
        worker._post_verify_graphs = None
        worker._zero_step_draft_extend_skipped = False
        worker._wait_for_fused_hicache_load = Mock()
        worker.step_history = []

        policy = _WarmCatchUpFakePolicy(target_step=initial_steps)
        controller = AdaptiveController(worker, policy)
        controller.register(_make_stub_runtime_state(0))
        controller.register(_make_stub_runtime_state(3))
        worker.adaptive_controller = controller

        def _apply_state(state: SpecRuntimeState) -> None:
            worker.speculative_num_steps = state.speculative_num_steps
            worker.speculative_num_draft_tokens = state.speculative_num_draft_tokens
            worker.step_history.append(state.speculative_num_steps)

        worker.apply_runtime_state = _apply_state

        verify_input_mock = SimpleNamespace(
            is_verify_input=lambda: True, iteration_ids=None
        )
        worker._draft_worker = SimpleNamespace(
            parallel_layout=SimpleNamespace(tp_group=None),
            draft_runner=SimpleNamespace(),
            draft=Mock(return_value=verify_input_mock),
            _draft_extend_for_decode=Mock(),
        )
        worker._build_trivial_verify_input = Mock(return_value=verify_input_mock)
        worker._stub_skipped_draft_extend = Mock()

        def _verify(batch, pp_proxy_tensors=None):
            return GenerationBatchResult(
                new_seq_lens=batch.seq_lens + 1,
                next_draft_input=EagleDraftInput(
                    bonus_tokens=torch.zeros(
                        batch.seq_lens.shape[0], dtype=torch.int32, device=DEVICE
                    )
                ),
            )

        worker.verify = Mock(side_effect=_verify)
        return worker, policy

    def _make_batch(self, forward_mode: ForwardMode = ForwardMode.DECODE):
        return SimpleNamespace(
            forward_mode=forward_mode,
            is_extend_in_batch=False,
            seq_lens=torch.tensor([5, 6], dtype=torch.int64, device=DEVICE),
            spec_info=EagleDraftInput(
                bonus_tokens=torch.tensor([1, 2], dtype=torch.int32, device=DEVICE)
            ),
        )

    def _patch_env(self, skip_zero_step: bool = True):
        return (
            patch.object(
                eagle_mod.envs.SGLANG_SPEC_SKIP_ZERO_STEP_DRAFT_EXTEND,
                "get",
                return_value=skip_zero_step,
            ),
            patch.object(
                eagle_mod, "get_parallel", return_value=SimpleNamespace(pp_size=1)
            ),
            patch.object(eagle_mod, "draft_tp_context", return_value=nullcontext()),
            patch.object(eagle_mod, "draft_model_scope", return_value=nullcontext()),
            patch.object(eagle_mod, "spec_stage_span", return_value=nullcontext()),
        )

    def test_upshift_after_skipped_zero_step_runs_single_warm_catchup_round(self):
        worker, policy = self._make_worker(initial_steps=0)
        p1, p2, p3, p4, p5 = self._patch_env(skip_zero_step=True)
        with p1, p2, p3, p4, p5:
            # Round 1: steps=0 skips draft_extend and marks state stale.
            res1 = worker.forward_batch_generation(self._make_batch())
            self.assertFalse(res1.skip_adaptive_feedback)
            self.assertTrue(worker._zero_step_draft_extend_skipped)
            worker._stub_skipped_draft_extend.assert_called_once()
            worker._draft_worker._draft_extend_for_decode.assert_not_called()
            worker._draft_worker.draft.assert_not_called()

            # Round 2: upshift to steps=3 runs 1 plain-decode warm catch-up round.
            worker._stub_skipped_draft_extend.reset_mock()
            worker._build_trivial_verify_input.reset_mock()
            policy.target_step = 3
            worker.step_history.clear()
            res2 = worker.forward_batch_generation(self._make_batch())
            self.assertTrue(res2.skip_adaptive_feedback)
            self.assertFalse(worker._zero_step_draft_extend_skipped)
            self.assertEqual(worker.speculative_num_steps, 3)
            self.assertEqual(worker.step_history, [3, 0, 3])
            worker._draft_worker.draft.assert_not_called()
            worker._build_trivial_verify_input.assert_called_once()
            worker._stub_skipped_draft_extend.assert_not_called()
            worker._draft_worker._draft_extend_for_decode.assert_called_once()

            # Round 3: normal speculative drafting resumes at steps=3.
            worker._draft_worker._draft_extend_for_decode.reset_mock()
            res3 = worker.forward_batch_generation(self._make_batch())
            self.assertFalse(res3.skip_adaptive_feedback)
            self.assertFalse(worker._zero_step_draft_extend_skipped)
            worker._draft_worker.draft.assert_called_once()
            worker._draft_worker._draft_extend_for_decode.assert_called_once()

    def test_warm_catchup_restores_resume_step_on_exception(self):
        worker, policy = self._make_worker(initial_steps=0)
        worker._zero_step_draft_extend_skipped = True
        policy.target_step = 3
        worker.verify = Mock(side_effect=RuntimeError("verify boom"))

        p1, p2, p3, p4, p5 = self._patch_env(skip_zero_step=True)
        with p1, p2, p3, p4, p5, self.assertRaisesRegex(RuntimeError, "verify boom"):
            worker.forward_batch_generation(self._make_batch())

        self.assertEqual(worker.speculative_num_steps, 3)
        self.assertTrue(worker._zero_step_draft_extend_skipped)

    def test_idle_batch_does_not_trigger_warm_catchup_or_clear_stale_flag(self):
        worker, policy = self._make_worker(initial_steps=3)
        worker._zero_step_draft_extend_skipped = True
        policy.target_step = 3

        p1, p2, p3, p4, p5 = self._patch_env(skip_zero_step=True)
        with p1, p2, p3, p4, p5:
            worker.forward_batch_generation(self._make_batch(ForwardMode.IDLE))

        self.assertTrue(worker._zero_step_draft_extend_skipped)
        worker._draft_worker.draft.assert_called_once()

    def test_settle_spec_v2_verify_skips_adaptive_feedback_on_warm_catchup(self):
        processor = object.__new__(SchedulerBatchResultProcessor)
        object.__setattr__(
            processor, "model_worker", SimpleNamespace(on_verify_complete_cpu=Mock())
        )
        object.__setattr__(
            processor,
            "metrics_reporter",
            SimpleNamespace(snapshot_spec_decode_metrics=Mock()),
        )
        batch = SimpleNamespace(reqs=[])

        res_skip = GenerationBatchResult(skip_adaptive_feedback=True)
        res_skip.output_emitted = True
        res_skip.accept_lens_cpu = [1]
        res_skip.num_non_draft_tokens_per_req = 1
        res_skip.block_accept_lens = None
        res_skip.cap_lens = None

        processor._settle_spec_v2_verify(res_skip, batch, [], [])
        processor.model_worker.on_verify_complete_cpu.assert_not_called()

        res_normal = GenerationBatchResult(skip_adaptive_feedback=False)
        res_normal.output_emitted = True
        res_normal.accept_lens_cpu = [3]
        res_normal.num_non_draft_tokens_per_req = 1
        res_normal.block_accept_lens = None
        res_normal.cap_lens = None

        processor._settle_spec_v2_verify(res_normal, batch, [], [])
        processor.model_worker.on_verify_complete_cpu.assert_called_once_with(
            [2], batch_size=0
        )


if __name__ == "__main__":
    unittest.main()
