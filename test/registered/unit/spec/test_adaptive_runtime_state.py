import unittest

from sglang.srt.speculative.adaptive_runtime_state import (
    DP_CONSENSUS_ABSTAIN_SENTINEL,
    AdaptiveController,
    SpecRuntimeState,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=0, suite="base-a-test-cpu")


def _make_state(steps: int) -> SpecRuntimeState:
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


class _FakeWorker:
    def __init__(self, initial_steps: int = 3):
        self.speculative_num_steps = initial_steps
        self.build_calls = []
        self.applied_steps = []

    def build_adaptive_runtime_state(
        self,
        speculative_num_steps: int,
        speculative_num_draft_tokens: int,
        cuda_graph_bs: list[int] | None = None,
    ) -> SpecRuntimeState:
        self.build_calls.append(
            (speculative_num_steps, speculative_num_draft_tokens, cuda_graph_bs)
        )
        return _make_state(speculative_num_steps)

    def apply_runtime_state(self, state: SpecRuntimeState) -> None:
        self.speculative_num_steps = state.speculative_num_steps
        self.applied_steps.append(state.speculative_num_steps)


class _FakePolicy:
    def __init__(self):
        self.candidate_steps = [1, 3]
        self.cuda_graph_bs = None
        self.feedback_step = None
        self.observed_calls = []

    def set_cuda_graph_bs(self, cuda_graph_bs: list[int] | None) -> None:
        self.cuda_graph_bs = cuda_graph_bs

    def get_steps_for_batch(self, batch_size: int) -> int:
        return 1 if batch_size >= 8 else 3

    def on_verify_complete(
        self,
        num_correct_drafts_per_req: list[int],
        batch_size: int,
        executed_steps: int | None = None,
    ) -> int | None:
        self.observed_calls.append(
            (num_correct_drafts_per_req, batch_size, executed_steps)
        )
        return self.feedback_step

    def cuda_graph_bs_for_step(self, step: int) -> list[int] | None:
        if self.cuda_graph_bs is None:
            return None
        return [batch_size for batch_size in self.cuda_graph_bs if batch_size <= step]


class TestAdaptiveController(unittest.TestCase):
    def test_batch_activation_is_idempotent(self):
        worker = _FakeWorker(initial_steps=3)
        controller = AdaptiveController(worker, _FakePolicy())
        controller.init_states()

        controller.activate_step_by_batch(batch_size=8)
        controller.activate_step_by_batch(batch_size=8)
        self.assertEqual(worker.applied_steps, [3, 1])

    def test_missing_state_fails_loud(self):
        worker = _FakeWorker(initial_steps=3)
        controller = AdaptiveController(worker, _FakePolicy())
        controller.init_states()
        del controller._states[1]

        with self.assertRaisesRegex(
            ValueError, "Missing adaptive runtime state for steps=1"
        ):
            controller.activate_step_by_batch(batch_size=8)

    def test_activate_step_is_idempotent(self):
        worker = _FakeWorker(initial_steps=3)
        controller = AdaptiveController(worker, _FakePolicy())
        controller.init_states()

        controller.activate_step(1)
        controller.activate_step(1)
        self.assertEqual(worker.applied_steps, [3, 1])

    def test_on_verify_complete_defer_activate_and_executed_steps(self):
        worker = _FakeWorker(initial_steps=3)
        policy = _FakePolicy()
        policy.feedback_step = 1
        controller = AdaptiveController(worker, policy)
        controller.init_states()

        # Under attention DP, verify updates EMA without activating asynchronously.
        controller.on_verify_complete(
            [0, 0], batch_size=8, defer_activate=True, executed_steps=0
        )
        self.assertEqual(worker.applied_steps, [3])
        self.assertEqual(worker.speculative_num_steps, 3)
        self.assertEqual(policy.observed_calls[-1], ([0, 0], 8, 0))

        # Normal (non-DP) path still activates immediately.
        controller.on_verify_complete(
            [0, 0], batch_size=8, defer_activate=False, executed_steps=3
        )
        self.assertEqual(worker.applied_steps, [3, 1])
        self.assertEqual(worker.speculative_num_steps, 1)
        self.assertEqual(policy.observed_calls[-1], ([0, 0], 8, 3))

    def test_sync_dp_step_min_consensus_and_sentinel(self):
        worker = _FakeWorker(initial_steps=3)
        controller = AdaptiveController(worker, _FakePolicy())
        controller.init_states()

        # Case 1: Active local rank (bs=2 -> step 3) vs peer voting step 1 -> MIN=1.
        seen_votes = []

        def _reduce_min_with_peer_1(local_vote: int) -> int:
            seen_votes.append(local_vote)
            return min(local_vote, 1)

        step = controller.sync_dp_step(
            batch_size=2,
            is_active_decode=True,
            all_reduce_min=_reduce_min_with_peer_1,
        )
        self.assertEqual(seen_votes[-1], 3)
        self.assertEqual(step, 1)
        self.assertEqual(worker.speculative_num_steps, 1)

        # Case 2: Local rank idle/prefill abstains with sentinel; peer votes 3 -> MIN=3.
        def _reduce_idle_peer_3(local_vote: int) -> int:
            seen_votes.append(local_vote)
            return min(local_vote, 3)

        step = controller.sync_dp_step(
            batch_size=1,
            is_active_decode=False,
            all_reduce_min=_reduce_idle_peer_3,
        )
        self.assertEqual(seen_votes[-1], DP_CONSENSUS_ABSTAIN_SENTINEL)
        self.assertEqual(step, 3)
        self.assertEqual(worker.speculative_num_steps, 3)

        # Case 3: All ranks prefill/idle -> sentinel preserved -> no tier switch.
        prev_calls = list(worker.applied_steps)
        step = controller.sync_dp_step(
            batch_size=4,
            is_active_decode=False,
            all_reduce_min=lambda v: v,
        )
        self.assertIsNone(step)
        self.assertEqual(worker.applied_steps, prev_calls)


if __name__ == "__main__":
    unittest.main()
