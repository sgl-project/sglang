import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from sglang.srt.arg_groups.cuda_graph_hook import (
    generate_decode_cuda_graph_batch_sizes,
)
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    CudaGraphConfig,
    Phase,
    PhaseConfig,
    check_cuda_graph_backend,
)
from sglang.srt.runtime_context import get_context, get_exec
from sglang.srt.speculative.adaptive_runtime_state import (
    AdaptiveController,
    SpecRuntimeState,
)
from sglang.srt.speculative.adaptive_spec_params import AdaptiveSpeculativeParams
from sglang.srt.speculative.eagle_worker_v2 import EAGLEWorkerV2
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

    def set_cuda_graph_bs(self, cuda_graph_bs: list[int] | None) -> None:
        self.cuda_graph_bs = cuda_graph_bs

    def get_steps_for_batch(self, batch_size: int) -> int:
        return 1 if batch_size >= 8 else 3

    def on_verify_complete(
        self, num_correct_drafts_per_req: list[int], batch_size: int
    ) -> int | None:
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


class TestAdaptiveBucketPruningAndWorkspace(unittest.TestCase):
    def setUp(self):
        self.cg64_bs = generate_decode_cuda_graph_batch_sizes(
            SimpleNamespace(
                disable_cuda_graph_padding=False,
                speculative_algorithm="EAGLE3",
            ),
            max_bs=64,
        )
        self.base_cg_cfg = CudaGraphConfig(
            decode=PhaseConfig(backend=Backend.FULL, bs=list(self.cg64_bs), max_bs=64),
            prefill=PhaseConfig(backend=Backend.BREAKABLE),
        )
        self._override = get_context().override_server_args(
            speculative_algorithm="EAGLE3",
            speculative_eagle_topk=1,
            speculative_num_steps=3,
            speculative_num_draft_tokens=4,
            cuda_graph_bs_decode=None,
            cuda_graph_config=self.base_cg_cfg,
        )
        self._override.install()
        self.addCleanup(self._override.restore)

    def _make_worker(self):
        dw = SimpleNamespace(
            speculative_num_steps=3,
            speculative_num_draft_tokens=4,
            draft_attn_backend=object(),
            draft_extend_attn_backend=object(),
            cuda_graph_runner=object(),
            cuda_graph_runner_for_draft_extend=object(),
            draft_runner=SimpleNamespace(
                draft_attn_backend=object(), attn_backend=object()
            ),
            parallel_layout=SimpleNamespace(tp_group=None),
            _rebuild_topk1_chain_buffers=lambda: None,
            init_attention_backend=MagicMock(),
            _capture_cuda_graphs=MagicMock(),
        )
        target_runner = SimpleNamespace(
            init_new_workspace=False,
            _get_attention_backend=MagicMock(return_value=object()),
            attn_backend=object(),
            decode_cuda_graph_runner=object(),
        )
        worker = object.__new__(EAGLEWorkerV2)
        worker._draft_worker = dw
        worker._target_worker = SimpleNamespace(model_runner=target_runner)
        worker.speculative_num_steps = 3
        worker.speculative_num_draft_tokens = 4
        worker.device = "cpu"
        worker.gpu_id = 0
        worker._additional_graph_memory_usage = {}
        worker._additional_graph_time_usage = {}
        return worker, dw, target_runner

    def test_resolve_adaptive_cuda_graph_bs_uses_cuda_graph_config_when_flat_leaf_none(
        self,
    ):
        """When --cuda-graph-max-bs-decode 64 is used without explicit
        --cuda-graph-bs-decode, adaptive pruning must read resolved
        cuda_graph_config.decode.bs instead of None."""
        self.assertIsNone(get_exec().graph.cuda_graph_bs_decode)
        resolved = EAGLEWorkerV2._resolve_adaptive_cuda_graph_bs()
        self.assertEqual(resolved, self.cg64_bs)
        self.assertEqual(len(resolved), 27)

        # Compute exact pruned cuda_graph_bs table per DEFAULT_ADAPTIVE_CONFIG step
        params = AdaptiveSpeculativeParams(initial_steps=3, cfg_path=None)
        params.set_cuda_graph_bs(resolved)
        pruned_table = {
            step: params.cuda_graph_bs_for_step(step) for step in params.candidate_steps
        }

        # Verify strict pruning shrinkage vs full 27-bucket cg64 list
        self.assertEqual(pruned_table[5], [1, 2, 3, 4, 5, 6, 7])
        self.assertEqual(pruned_table[7], [1, 2, 3, 4, 5, 6, 7])
        self.assertEqual(pruned_table[3], [bs for bs in self.cg64_bs if bs < 32])
        self.assertEqual(pruned_table[1], [bs for bs in self.cg64_bs if bs < 64])
        self.assertEqual(pruned_table[0], [bs for bs in self.cg64_bs if bs >= 8])

    def test_override_worker_state_updates_cuda_graph_config_via_with_phase_and_restores(
        self,
    ):
        """_override_worker_state must update cuda_graph_config.decode via
        with_phase() for nonempty & empty lists and restore cleanly even when
        capture raises."""
        worker, _dw, _tr = self._make_worker()
        pruned = [1, 2, 3, 4, 5, 6, 7]

        # 1. Nonempty pruned bucket list
        with worker._override_worker_state(5, 6, cuda_graph_bs=pruned):
            cfg = get_exec().graph.cuda_graph_config
            self.assertEqual(cfg.decode.backend, Backend.FULL)
            self.assertEqual(cfg.decode.bs, pruned)
            self.assertEqual(cfg.decode.max_bs, 7)
            self.assertEqual(cfg.prefill.backend, Backend.BREAKABLE)
            self.assertFalse(check_cuda_graph_backend(Phase.DECODE, Backend.DISABLED))

        restored = get_exec().graph.cuda_graph_config
        self.assertEqual(restored.decode.bs, self.cg64_bs)
        self.assertEqual(restored.decode.max_bs, 64)
        self.assertEqual(restored.decode.backend, Backend.FULL)

        # 2. Empty pruned bucket list -> Backend.DISABLED
        with worker._override_worker_state(7, 8, cuda_graph_bs=[]):
            cfg = get_exec().graph.cuda_graph_config
            self.assertEqual(cfg.decode.backend, Backend.DISABLED)
            self.assertEqual(cfg.decode.bs, [])
            self.assertTrue(check_cuda_graph_backend(Phase.DECODE, Backend.DISABLED))

        self.assertFalse(check_cuda_graph_backend(Phase.DECODE, Backend.DISABLED))
        self.assertEqual(get_exec().graph.cuda_graph_config.decode.bs, self.cg64_bs)

        # 3. Exception during capture must still restore cuda_graph_config
        with self.assertRaisesRegex(RuntimeError, "boom"):
            with worker._override_worker_state(5, 6, cuda_graph_bs=pruned):
                self.assertEqual(get_exec().graph.cuda_graph_config.decode.bs, pruned)
                raise RuntimeError("boom")

        self.assertEqual(get_exec().graph.cuda_graph_config.decode.bs, self.cg64_bs)
        self.assertEqual(get_exec().graph.cuda_graph_config.decode.max_bs, 64)
        self.assertEqual(worker.speculative_num_steps, 3)

        # 4. Exception inside _rebuild_topk1_chain_buffers() DURING entry must also restore
        orig_rebuild = _dw._rebuild_topk1_chain_buffers
        _dw._rebuild_topk1_chain_buffers = MagicMock(
            side_effect=[RuntimeError("oom_chain"), None]
        )
        with self.assertRaisesRegex(RuntimeError, "oom_chain"):
            with worker._override_worker_state(5, 6, cuda_graph_bs=pruned):
                self.fail("body should not execute when entry fails")
        _dw._rebuild_topk1_chain_buffers = orig_rebuild
        self.assertEqual(get_exec().graph.cuda_graph_config.decode.bs, self.cg64_bs)
        self.assertEqual(get_exec().graph.cuda_graph_config.decode.max_bs, 64)
        self.assertEqual(worker.speculative_num_steps, 3)

    def test_alignment_emptied_pruned_buckets_avoid_capture_assertion(self):
        """Under 8-way gathered-buffer alignment, nonempty pruned buckets [1..7]
        have 0 legal draft buckets (width=1).
        - For steps=7 (draft_tokens=8), target still has legal buckets [1..7]
          while EagleDraftWorker._capture_cuda_graphs() cleanly skips capture.
        - For steps=2 (draft_tokens=3) with [1,2,3], neither draft nor target has
          legal buckets -> _override_worker_state sets Backend.DISABLED."""
        from sglang.srt.speculative.eagle_worker_v2 import EagleDraftWorker

        worker, dw, target_runner = self._make_worker()
        dw.draft_runner.req_to_token_pool = SimpleNamespace(size=64)
        dw.draft_runner.server_args = None
        target_runner.req_to_token_pool = SimpleNamespace(size=64)
        target_runner.server_args = None

        with patch(
            "sglang.srt.speculative.eagle_worker_v2.get_cuda_graph_batch_size_alignment",
            return_value=8,
        ):
            # Case A: steps=7, draft_tokens=8, pruned=[1..7] -> target legal, draft empty
            with worker._override_worker_state(
                7, 8, cuda_graph_bs=[1, 2, 3, 4, 5, 6, 7]
            ):
                cfg = get_exec().graph.cuda_graph_config
                self.assertEqual(cfg.decode.backend, Backend.FULL)
                self.assertEqual(cfg.decode.bs, [1, 2, 3, 4, 5, 6, 7])
                # Real EagleDraftWorker._capture_cuda_graphs skips cleanly (no AssertionError!)
                real_dw = object.__new__(EagleDraftWorker)
                real_dw.draft_runner = dw.draft_runner
                with (
                    patch("sglang.srt.speculative.eagle_worker_v2._is_cpu", False),
                    patch(
                        "sglang.srt.speculative.eagle_worker_v2.get_batch_sizes_to_capture",
                        side_effect=AssertionError("must not reach non-empty assert"),
                    ),
                ):
                    real_dw._capture_cuda_graphs()
                self.assertIsNone(real_dw.cuda_graph_runner)
                self.assertIsNone(real_dw.cuda_graph_runner_for_draft_extend)

            # Case B: steps=2, draft_tokens=3, pruned=[1,2,3] -> both draft & target empty
            with worker._override_worker_state(2, 3, cuda_graph_bs=[1, 2, 3]):
                cfg = get_exec().graph.cuda_graph_config
                self.assertEqual(cfg.decode.backend, Backend.DISABLED)
                self.assertEqual(cfg.decode.bs, [])
                self.assertEqual(cfg.decode.max_bs, 0)
                self.assertTrue(
                    check_cuda_graph_backend(Phase.DECODE, Backend.DISABLED)
                )

        # Fully restored after both cases
        self.assertEqual(get_exec().graph.cuda_graph_config.decode.bs, self.cg64_bs)
        self.assertEqual(
            get_exec().graph.cuda_graph_config.decode.backend, Backend.FULL
        )

    def test_build_adaptive_runtime_state_shares_global_workspace(self):
        """Adaptive target backends must pass init_new_workspace=False when
        TBO is disabled (avoiding 512 MiB duplication per state)."""
        worker, _dw, target_runner = self._make_worker()
        with (
            patch(
                "sglang.srt.speculative.eagle_worker_v2.get_available_gpu_memory",
                return_value=10.0,
            ),
            patch(
                "sglang.srt.speculative.eagle_worker_v2.DecodeCudaGraphRunner",
                return_value=object(),
            ),
        ):
            worker.build_adaptive_runtime_state(
                speculative_num_steps=1,
                speculative_num_draft_tokens=2,
                cuda_graph_bs=[1, 2, 4],
            )
        target_runner._get_attention_backend.assert_called_once_with(
            init_new_workspace=False
        )


if __name__ == "__main__":
    unittest.main()
