"""CPU unit tests for which ranks join the DeepGEMM layout budget reduction."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.configs.model_execution import (
    ModelExecutionConfig,
    ModelRole,
    build_moe_backends,
)
from sglang.srt.environ import envs
from sglang.srt.layers import deep_gemm_wrapper
from sglang.srt.layers.moe.moe_runner import deep_gemm as deep_gemm_runner
from sglang.srt.layers.moe.utils import initialize_moe_config
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.model_executor.model_runner_components import cuda_graph_setup
from sglang.srt.runtime_context import (
    get_context,
    get_parallel,
    install_model_execution_configs,
)
from sglang.test.test_utils import CustomTestCase

_FREE_BEFORE_TARGET_CAPTURE_GB = 12.0
_FREE_AFTER_TARGET_CAPTURE_GB = 1.5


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
        """WORLD reductions one rank issues across startup, and the budget the
        draft's graph setup sees: the scheduler captures the target's graphs
        (setting the budget before its capture), then the draft's when this
        pipeline stage owns the draft, then refreshes the budget after startup.
        The target's capture takes most of the free memory.

        The config is a DFlash launch, whose draft keeps the target's MoE
        backends, so its resolved draft entry runs ``moe_runner_backend`` too.
        """
        reductions = []
        free_gb = [_FREE_BEFORE_TARGET_CAPTURE_GB]
        budgets = []
        budget_seen_by_draft = []

        def available_memory(device, gpu_id, *, distributed, cpu_group):
            if distributed:
                reductions.append("world")
            return free_gb[0]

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

            def set_budget(available_bytes, all_rank=False):
                budgets.append(available_bytes)
                return available_bytes

            stack.enter_context(
                mock.patch.object(
                    deep_gemm_runner,
                    "set_masked_standard_layout_memory_budget",
                    side_effect=set_budget,
                )
            )
            target = _runner(is_draft_worker=False, quantization=target_quantization)
            draft = _runner(is_draft_worker=True, quantization=draft_quantization)

            def capture_target():
                cuda_graph_setup.refresh_deep_gemm_layout_memory_budget(target)
                free_gb[0] = _FREE_AFTER_TARGET_CAPTURE_GB

            def capture_draft():
                cuda_graph_setup.refresh_deep_gemm_layout_memory_budget(draft)
                budget_seen_by_draft.append(budgets[-1] if budgets else None)

            scheduler = SimpleNamespace(
                tp_worker=SimpleNamespace(
                    model_runner=target, init_cuda_graphs=capture_target
                ),
                draft_worker=(
                    SimpleNamespace(init_cuda_graphs=capture_draft)
                    if owns_draft
                    else None
                ),
            )
            Scheduler.init_all_cuda_graphs(scheduler)
            cuda_graph_setup.refresh_deep_gemm_layout_memory_budget(
                target, only_if_initialized=True
            )
        return len(reductions), budget_seen_by_draft

    def test_a_last_stage_draft_joins_no_extra_world_reduction(self):
        """With pipeline parallelism a DFlash or DSpark draft lives on the
        last stage only; every stage must issue the same WORLD reductions."""
        per_stage = [
            self._world_reductions(
                owns_draft=owns_draft, moe_runner_backend="deep_gemm"
            )[0]
            for owns_draft in (False, True)
        ]
        # Before the target's capture, before the draft's, after startup.
        self.assertEqual(per_stage, [3, 3])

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
            )[0]
            for owns_draft in (False, True)
        ]
        self.assertEqual(per_stage, [3, 3])

    def test_a_target_without_deep_gemm_reduces_nothing(self):
        per_stage = [
            self._world_reductions(owns_draft=owns_draft, moe_runner_backend="triton")[
                0
            ]
            for owns_draft in (False, True)
        ]
        self.assertEqual(per_stage, [0, 0])

    def test_the_draft_captures_with_the_memory_left_by_the_target(self):
        """The target's graphs take most of the free memory; the draft's
        layout must be chosen from what is left, not from the budget measured
        before the target's capture."""
        _, budget_seen_by_draft = self._world_reductions(
            owns_draft=True, moe_runner_backend="deep_gemm"
        )
        self.assertEqual(
            budget_seen_by_draft, [int(_FREE_AFTER_TARGET_CAPTURE_GB * (1 << 30))]
        )


class TestDeepGemmBudgetProvenance(CustomTestCase):
    """Only an all-rank budget may drive the rank-uniform layout choice."""

    def test_rank_local_budget_is_not_rank_uniform(self):
        hidden_states = torch.empty(4, 16)
        saved = (
            deep_gemm_runner._masked_standard_layout_memory_budget_bytes,
            deep_gemm_runner._masked_standard_layout_budget_is_all_rank,
        )

        def uniform_choice():
            return deep_gemm_runner.rank_uniform_masked_layout_choice(
                None, None, hidden_states.shape[0], hidden_states.shape[1]
            )

        try:
            deep_gemm_runner._masked_standard_layout_memory_budget_bytes = None
            deep_gemm_runner._masked_standard_layout_budget_is_all_rank = False
            with ExitStack() as stack:
                stack.enter_context(
                    mock.patch.object(
                        deep_gemm_runner,
                        "_masked_activation_unsupported_reason",
                        return_value=None,
                    )
                )
                stack.enter_context(
                    mock.patch.object(
                        deep_gemm_runner,
                        "_estimate_masked_standard_layout_peak_bytes",
                        return_value=1,
                    )
                )
                stack.enter_context(
                    mock.patch.object(
                        torch.cuda, "mem_get_info", return_value=(1 << 30, 1 << 30)
                    )
                )
                # The eager fallback writes this rank's budget, not an all-rank one.
                deep_gemm_runner._should_use_masked_standard_layout(
                    None, None, hidden_states
                )
                self.assertIsNotNone(
                    deep_gemm_runner._masked_standard_layout_memory_budget_bytes
                )
                self.assertIsNone(uniform_choice())

                deep_gemm_runner.set_masked_standard_layout_memory_budget(
                    1 << 30, all_rank=True
                )
                self.assertIsInstance(uniform_choice(), bool)
        finally:
            (
                deep_gemm_runner._masked_standard_layout_memory_budget_bytes,
                deep_gemm_runner._masked_standard_layout_budget_is_all_rank,
            ) = saved


if __name__ == "__main__":
    unittest.main()
