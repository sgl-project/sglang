"""CPU unit tests for which ranks join the DeepGEMM layout budget reduction."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest import mock

from sglang.srt.configs.model_execution import (
    ModelExecutionConfig,
    ModelRole,
    build_moe_backends,
)
from sglang.srt.environ import envs
from sglang.srt.layers import deep_gemm_wrapper
from sglang.srt.layers.moe.moe_runner import deep_gemm as deep_gemm_runner
from sglang.srt.layers.moe.utils import initialize_moe_config
from sglang.srt.model_executor.model_runner_components import cuda_graph_setup
from sglang.srt.runtime_context import (
    get_context,
    get_parallel,
    install_model_execution_configs,
)
from sglang.test.test_utils import CustomTestCase


def _runner(*, is_draft_worker, quantization=None):
    return SimpleNamespace(
        device="cuda",
        gpu_id=0,
        is_draft_worker=is_draft_worker,
        model_config=SimpleNamespace(quantization=quantization),
    )


class TestDeepGemmBudgetParticipation(CustomTestCase):
    def _world_reductions(
        self,
        *,
        owns_draft,
        moe_runner_backend,
        moe_a2a_backend="none",
        speculative_moe_runner_backend=None,
        target_quantization=None,
        draft_quantization=None,
    ):
        """WORLD reductions one rank issues across startup: the target's
        pre-capture budget, the draft's graph setup when this pipeline stage
        owns the draft, then the scheduler's refresh after startup.

        The config is a DFlash launch, whose draft keeps the target's MoE
        backends, so its resolved draft entry runs ``moe_runner_backend`` too.
        """
        reductions = []

        def available_memory(device, gpu_id, *, distributed, cpu_group):
            if distributed:
                reductions.append("world")
            return 64.0

        with ExitStack() as stack:
            stack.enter_context(
                get_context().override_server_args(
                    moe_runner_backend=moe_runner_backend,
                    moe_a2a_backend=moe_a2a_backend,
                    speculative_algorithm="DFLASH",
                    speculative_moe_runner_backend=speculative_moe_runner_backend,
                    speculative_moe_a2a_backend=None,
                )
            )
            initialize_moe_config()
            quantization = {
                ModelRole.TARGET: target_quantization,
                ModelRole.DRAFT: draft_quantization,
            }
            install_model_execution_configs(
                {
                    role: ModelExecutionConfig(
                        moe_backends=build_moe_backends(role),
                        quantization=quantization[role],
                    )
                    for role in (ModelRole.TARGET, ModelRole.DRAFT)
                }
            )
            stack.enter_context(
                get_parallel().override(
                    world_group=SimpleNamespace(cpu_group=None),
                    launch_world_size=2,
                )
            )
            stack.enter_context(envs.SGLANG_DEEPGEMM_STANDARD_LAYOUT.override("auto"))
            stack.enter_context(
                mock.patch.object(deep_gemm_wrapper, "ENABLE_JIT_DEEPGEMM", True)
            )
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
                    "get_available_gpu_memory",
                    side_effect=available_memory,
                )
            )
            stack.enter_context(
                mock.patch.object(
                    deep_gemm_runner,
                    "set_masked_standard_layout_memory_budget",
                    side_effect=lambda available: available,
                )
            )
            target = _runner(is_draft_worker=False, quantization=target_quantization)
            cuda_graph_setup.refresh_deep_gemm_layout_memory_budget(target)
            if owns_draft:
                cuda_graph_setup.refresh_deep_gemm_layout_memory_budget(
                    _runner(is_draft_worker=True, quantization=draft_quantization)
                )
            cuda_graph_setup.refresh_deep_gemm_layout_memory_budget(
                target, only_if_initialized=True
            )
        return len(reductions)

    def test_a_last_stage_draft_joins_no_extra_world_reduction(self):
        """With pipeline parallelism a DFlash or DSpark draft lives on the
        last stage only; every stage must issue the same WORLD reductions."""
        per_stage = [
            self._world_reductions(
                owns_draft=owns_draft, moe_runner_backend="deep_gemm"
            )
            for owns_draft in (False, True)
        ]
        self.assertEqual(per_stage, [2, 2])

    def test_a_draft_only_deep_gemm_budget_is_set_by_every_stage(self):
        """A w4afp8 target on the auto runner does not run DeepGEMM, but the
        FP8 DFlash draft on the last stage resolves to it through the target's
        auto runner and DeepEP backend (the speculative runner flag, cutlass,
        does not apply to DFlash). Every stage must still join the same
        reductions."""
        per_stage = [
            self._world_reductions(
                owns_draft=owns_draft,
                moe_runner_backend="auto",
                moe_a2a_backend="deepep",
                speculative_moe_runner_backend="cutlass",
                target_quantization="w4afp8",
                draft_quantization="fp8",
            )
            for owns_draft in (False, True)
        ]
        self.assertEqual(per_stage, [2, 2])

    def test_a_target_without_deep_gemm_reduces_nothing(self):
        per_stage = [
            self._world_reductions(owns_draft=owns_draft, moe_runner_backend="triton")
            for owns_draft in (False, True)
        ]
        self.assertEqual(per_stage, [0, 0])


if __name__ == "__main__":
    unittest.main()
