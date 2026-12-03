"""CPU unit tests for which ranks join the DeepGEMM layout budget reduction."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest import mock

from sglang.srt.configs import model_execution
from sglang.srt.environ import envs
from sglang.srt.layers.moe.moe_runner import deep_gemm as deep_gemm_runner
from sglang.srt.model_executor.model_runner_components import cuda_graph_setup
from sglang.test.test_utils import CustomTestCase


def _runner(*, is_draft_worker):
    return SimpleNamespace(
        device="cuda",
        gpu_id=0,
        is_draft_worker=is_draft_worker,
        model_config=SimpleNamespace(quantization=None),
    )


class TestDeepGemmBudgetParticipation(CustomTestCase):
    def _world_reductions(self, *, owns_draft, target_runner, draft_runner):
        """WORLD reductions one rank issues across startup: the target's
        pre-capture budget, the draft's graph setup when this pipeline stage
        owns the draft, then the scheduler's refresh after startup."""
        reductions = []

        def available_memory(device, gpu_id, *, distributed, cpu_group):
            if distributed:
                reductions.append("world")
            return 64.0

        with ExitStack() as stack:
            stack.enter_context(envs.SGLANG_DEEPGEMM_STANDARD_LAYOUT.override("auto"))
            stack.enter_context(
                mock.patch.object(
                    cuda_graph_setup,
                    "_deep_gemm_layout_memory_budget_initialized",
                    False,
                )
            )
            stack.enter_context(
                mock.patch.object(
                    cuda_graph_setup,
                    "get_exec",
                    return_value=SimpleNamespace(
                        moe=SimpleNamespace(
                            moe_runner_backend=target_runner,
                            moe_a2a_backend="none",
                            ep_join_mode=None,
                            is_ep_offset_joiner=False,
                        )
                    ),
                )
            )
            stack.enter_context(
                mock.patch.object(
                    cuda_graph_setup,
                    "get_parallel",
                    return_value=SimpleNamespace(
                        world_group=SimpleNamespace(cpu_group=None),
                        launch_world_size=2,
                    ),
                )
            )
            stack.enter_context(
                mock.patch.object(
                    cuda_graph_setup,
                    "get_available_gpu_memory",
                    side_effect=available_memory,
                )
            )
            stack.enter_context(
                mock.patch.object(
                    model_execution,
                    "draft_moe_backend_names",
                    return_value=(draft_runner, "none"),
                )
            )
            stack.enter_context(
                mock.patch.object(
                    deep_gemm_runner,
                    "set_masked_standard_layout_memory_budget",
                    side_effect=lambda available: available,
                )
            )
            cuda_graph_setup.refresh_deep_gemm_layout_memory_budget(
                _runner(is_draft_worker=False)
            )
            if owns_draft:
                cuda_graph_setup.refresh_deep_gemm_layout_memory_budget(
                    _runner(is_draft_worker=True)
                )
            cuda_graph_setup.refresh_deep_gemm_layout_memory_budget(
                _runner(is_draft_worker=False), only_if_initialized=True
            )
        return len(reductions)

    def test_a_last_stage_draft_joins_no_extra_world_reduction(self):
        """With pipeline parallelism a DFlash or DSpark draft lives on the
        last stage only; every stage must issue the same WORLD reductions."""
        per_stage = [
            self._world_reductions(
                owns_draft=owns_draft,
                target_runner="deep_gemm",
                draft_runner="deep_gemm",
            )
            for owns_draft in (False, True)
        ]
        self.assertEqual(per_stage, [2, 2])

    def test_a_target_without_deep_gemm_reduces_nothing(self):
        per_stage = [
            self._world_reductions(
                owns_draft=owns_draft,
                target_runner="triton",
                draft_runner="triton",
            )
            for owns_draft in (False, True)
        ]
        self.assertEqual(per_stage, [0, 0])


if __name__ == "__main__":
    unittest.main()
