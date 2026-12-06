"""Tests for initial adaptive CUDA graph pruning and zero-step draft_extend skip."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from sglang.srt.environ import envs
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    CudaGraphConfig,
    Phase,
    PhaseConfig,
    check_cuda_graph_backend,
)
from sglang.srt.model_executor.graph_shared_output import GraphSharedOutput
from sglang.srt.model_executor.model_runner_components import cuda_graph_setup
from sglang.srt.runtime_context import get_context, get_exec
from sglang.srt.speculative import eagle_worker_v2 as eagle
from sglang.srt.speculative.adaptive_runtime_state import AdaptiveController
from sglang.srt.speculative.adaptive_spec_params import AdaptiveSpeculativeParams
from sglang.srt.speculative.base_spec_worker import BaseSpecWorker
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _make_params(
    initial_steps: int, tier_map: dict[str, dict]
) -> AdaptiveSpeculativeParams:
    with patch(
        "sglang.srt.speculative.adaptive_spec_params._load_adaptive_config",
        return_value=(
            {},
            {int(k): v for k, v in tier_map.items()},
        ),
    ):
        return AdaptiveSpeculativeParams(initial_steps=initial_steps)


class TestAdaptiveInitialGraphPruning(unittest.TestCase):
    def setUp(self):
        self._prev_shared = GraphSharedOutput._process_shared
        GraphSharedOutput._process_shared = None
        self.cfg = CudaGraphConfig(
            decode=PhaseConfig(backend=Backend.FULL, bs=[1, 4, 8, 64, 256]),
            prefill=PhaseConfig(backend=Backend.BREAKABLE, bs=[16]),
        )
        self.scope = get_context().override_server_args(
            speculative_num_steps=3,
            speculative_num_draft_tokens=4,
            cuda_graph_bs_decode=[1, 4, 8, 64, 256],
            cuda_graph_config=self.cfg,
        )
        self.scope.install()
        self.addCleanup(self.scope.restore)
        self.addCleanup(self._restore_shared)

    def _restore_shared(self):
        GraphSharedOutput._process_shared = self._prev_shared

    def _make_worker(
        self,
        *,
        initial_steps: int = 3,
        tier_map: dict[str, dict] | None = None,
    ):
        if tier_map is None:
            tier_map = {
                "1": {"candidate_steps": [1, 3]},
                "64": {"candidate_steps": [0]},
            }
        worker = object.__new__(eagle.EAGLEWorkerV2)
        worker.speculative_num_steps = initial_steps
        worker.speculative_num_draft_tokens = initial_steps + 1
        worker.device = "cpu"
        worker.gpu_id = 0
        draft_runner = SimpleNamespace(
            device="cpu",
            is_draft_worker=True,
            graph_shared_output=None,
            max_shared_logits_buffer_rows=lambda: (
                max(get_exec().graph.cuda_graph_config.decode.bs) * 4
                if get_exec().graph.cuda_graph_config.decode.bs
                else 0
            ),
        )
        worker._draft_worker = SimpleNamespace(
            draft_attn_backend=object(),
            draft_extend_attn_backend=object(),
            draft_runner=draft_runner,
            cuda_graph_runner=None,
            cuda_graph_runner_for_draft_extend=None,
        )
        worker._target_worker = SimpleNamespace(
            model_runner=SimpleNamespace(
                device="cpu",
                is_draft_worker=False,
                attn_backend=object(),
                decode_cuda_graph_runner=None,
                graph_shared_output=None,
                max_shared_logits_buffer_rows=lambda: (
                    max(get_exec().graph.cuda_graph_config.decode.bs) * 4
                    if get_exec().graph.cuda_graph_config.decode.bs
                    else 0
                ),
            )
        )
        params = _make_params(initial_steps, tier_map)
        worker.adaptive_controller = AdaptiveController(worker, params)
        return worker

    def test_scheduler_presizes_shared_output_and_prunes_initial_target_capture(self):
        worker = self._make_worker()
        sched = Scheduler.__new__(Scheduler)
        target_runner = worker._target_worker.model_runner

        seen = {}

        def _fake_tp_init():
            seen["target_decode_bs"] = list(
                get_exec().graph.cuda_graph_config.decode.bs
            )
            seen["target_prefill"] = get_exec().graph.cuda_graph_config.prefill
            seen["target_shared_rows_during_init"] = (
                target_runner.graph_shared_output.max_rows
            )

        def _fake_draft_init():
            seen["decode_bs_at_draft_init"] = list(
                get_exec().graph.cuda_graph_config.decode.bs
            )

        sched.tp_worker = SimpleNamespace(
            model_runner=target_runner,
            model_runner_list=[target_runner],
            init_cuda_graphs=_fake_tp_init,
        )
        sched.draft_worker = worker
        worker.init_cuda_graphs = _fake_draft_init

        sched.init_all_cuda_graphs()

        self.assertEqual(seen["target_decode_bs"], [1, 4, 8])
        self.assertEqual(seen["target_prefill"], self.cfg.prefill)
        self.assertEqual(seen["target_shared_rows_during_init"], 256 * 4)
        self.assertEqual(seen["decode_bs_at_draft_init"], [1, 4, 8, 64, 256])
        self.assertEqual(
            get_exec().graph.cuda_graph_config.decode.bs, [1, 4, 8, 64, 256]
        )

    def test_empty_initial_tier_disables_decode_preserves_prefill_and_restores_on_error(
        self,
    ):
        worker = self._make_worker(
            initial_steps=3,
            tier_map={"1": {"candidate_steps": [0]}},
        )
        sched = Scheduler.__new__(Scheduler)
        target_runner = worker._target_worker.model_runner
        seen = {}

        def _failing_tp_init():
            seen["decode_disabled"] = check_cuda_graph_backend(
                Phase.DECODE, Backend.DISABLED
            )
            seen["prefill_backend"] = get_exec().graph.cuda_graph_config.prefill.backend
            seen["shared_rows"] = target_runner.graph_shared_output.max_rows
            raise RuntimeError("boom")

        sched.tp_worker = SimpleNamespace(
            model_runner=target_runner,
            model_runner_list=[target_runner],
            init_cuda_graphs=_failing_tp_init,
        )
        sched.draft_worker = worker

        with self.assertRaisesRegex(RuntimeError, "boom"):
            sched.init_all_cuda_graphs()

        self.assertTrue(seen["decode_disabled"])
        self.assertEqual(seen["prefill_backend"], Backend.BREAKABLE)
        self.assertEqual(seen["shared_rows"], 256 * 4)
        self.assertFalse(check_cuda_graph_backend(Phase.DECODE, Backend.DISABLED))
        self.assertEqual(
            get_exec().graph.cuda_graph_config.decode.bs, [1, 4, 8, 64, 256]
        )

    def test_eagle_worker_prunes_initial_draft_capture_and_restores_before_init_states(
        self,
    ):
        worker = self._make_worker()
        seen = {}

        def _fake_super_init(self_arg):
            seen["draft_decode_bs"] = list(
                get_exec().graph.cuda_graph_config.decode.bs
            )
            seen["draft_shared_rows"] = (
                self_arg._draft_worker.draft_runner.graph_shared_output.max_rows
            )

        def _fake_init_states(*, cuda_graph_bs=None):
            seen["init_states_decode_bs"] = list(
                get_exec().graph.cuda_graph_config.decode.bs
            )

        with (
            patch.object(BaseSpecWorker, "init_cuda_graphs", _fake_super_init),
            patch.object(
                worker.adaptive_controller, "init_states", side_effect=_fake_init_states
            ),
        ):
            worker.init_cuda_graphs()

        self.assertEqual(seen["draft_decode_bs"], [1, 4, 8])
        self.assertEqual(seen["draft_shared_rows"], 256 * 4)
        self.assertEqual(seen["init_states_decode_bs"], [1, 4, 8, 64, 256])

    def test_capture_cuda_graphs_preserves_presized_graph_shared_output(self):
        presized = GraphSharedOutput(device="cpu", max_rows=1024)
        mr = SimpleNamespace(
            device="cpu",
            is_draft_worker=False,
            graph_shared_output=presized,
        )
        disabled_cfg = CudaGraphConfig(
            decode=PhaseConfig(backend=Backend.DISABLED, bs=[]),
            prefill=PhaseConfig(backend=Backend.DISABLED, bs=[]),
        )
        with (
            get_context().override_server_args(cuda_graph_config=disabled_cfg),
            patch.object(cuda_graph_setup, "EagerRunner", return_value="eager"),
            patch.object(
                cuda_graph_setup, "capture_prefill_graph", return_value="prefill"
            ),
        ):
            cuda_graph_setup.capture_cuda_graphs(
                model_runner=mr,
                capture_decode_cuda_graph=False,
                finalize=False,
                defer_distributed_setup=True,
            )

        self.assertIs(mr.graph_shared_output, presized)

    def test_zero_step_skips_draft_extend_graph_capture_when_env_enabled(self):
        for steps, skip_env, should_capture in (
            (0, True, False),
            (0, False, True),
            (1, True, True),
        ):
            with self.subTest(steps=steps, skip_env=skip_env):
                dw = object.__new__(eagle.EagleDraftWorker)
                dw.speculative_num_steps = steps
                dw.speculative_num_draft_tokens = steps + 1
                dw.topk = 1
                dw.device = "cpu"
                dw.gpu_id = 0
                dw.speculative_algorithm = SpeculativeAlgorithm.EAGLE
                dw.draft_attn_backend = object()
                dw.draft_extend_attn_backend = object()
                dw.draft_runner = SimpleNamespace()
                dw.target_worker = SimpleNamespace(device="cuda")
                dw._specialized_graph_memory_usage = {}
                dw._specialized_graph_time_usage = {}

                extend_cls = MagicMock(return_value="extend_runner")
                with (
                    patch.object(eagle, "_is_cpu", False),
                    patch.object(eagle, "_is_cuda", False),
                    patch.object(eagle, "_is_musa", False),
                    patch.object(eagle, "_is_hip", False),
                    patch.object(eagle, "_is_npu", False),
                    patch.object(eagle, "_is_xpu", False),
                    patch.object(
                        eagle, "get_batch_sizes_to_capture", return_value=([1], [1])
                    ),
                    patch.object(eagle, "get_available_gpu_memory", return_value=10.0),
                    patch.object(
                        eagle, "_select_spec_graph_runner_cls", return_value=extend_cls
                    ),
                    envs.SGLANG_SPEC_SKIP_ZERO_STEP_DRAFT_EXTEND.override(skip_env),
                    envs.SGLANG_DISABLE_DRAFT_EXTEND_CUDA_GRAPH.override(False),
                ):
                    dw._capture_cuda_graphs()

                if should_capture:
                    extend_cls.assert_called_once_with(dw)
                    self.assertEqual(
                        dw.cuda_graph_runner_for_draft_extend, "extend_runner"
                    )
                else:
                    extend_cls.assert_not_called()
                    self.assertIsNone(dw.cuda_graph_runner_for_draft_extend)


if __name__ == "__main__":
    unittest.main()
