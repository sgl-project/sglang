import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import sglang.srt.model_executor.model_runner_components.cuda_graph_setup as graph_setup
from sglang.srt.model_executor.model_runner_components.cuda_graph_setup import (
    GraphCapture,
)
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class TestElasticCudaGraphSetup(CustomTestCase):
    def test_memory_probe_uses_launch_pp_even_in_single_stage_draft_scope(self):
        for launch_pp, tp_size in ((2, 4), (2, 1), (1, 4), (1, 1)):
            with (
                self.subTest(launch_pp=launch_pp, tp_size=tp_size),
                get_context().override_server_args(tp_size=tp_size, pp_size=launch_pp),
                get_parallel().override(
                    pp_size=1,
                    tp_group=SimpleNamespace(world_size=tp_size, cpu_group="tp-cpu"),
                    world_group=SimpleNamespace(cpu_group="world-cpu"),
                ),
                graph_setup.envs.SGLANG_DEEPGEMM_STANDARD_LAYOUT.override("auto"),
                patch.object(
                    graph_setup, "_deep_gemm_layout_memory_budget_initialized", True
                ),
                patch.object(
                    graph_setup, "get_available_gpu_memory", return_value=2
                ) as memory,
                patch(
                    "sglang.srt.layers.moe.moe_runner.deep_gemm.set_masked_standard_layout_memory_budget",
                    return_value=1 << 30,
                ) as budget,
            ):
                self.assertEqual(get_parallel().pp_size, 1)
                self.assertEqual(get_parallel().launch_pp_size, launch_pp)
                graph_setup.refresh_deep_gemm_layout_memory_budget(
                    SimpleNamespace(device="cuda", gpu_id=0), only_if_initialized=True
                )
                memory.assert_called_once_with(
                    "cuda",
                    0,
                    distributed=tp_size > 1,
                    cpu_group="tp-cpu" if launch_pp > 1 else "world-cpu",
                )
                budget.assert_called_once_with(2 << 30)

    def test_recapture_repeats_warmup_after_rendezvous(self):
        model_runner = SimpleNamespace(_kernel_warmed_up=True)
        eager_runner = Mock()
        decode_runner = Mock()
        replacement = Mock()
        capture = GraphCapture(
            runner=replacement,
            memory_phase="decode",
            memory_usage_gb=1,
            capture_time=2,
        )

        def capture_decode_graph(*, model_runner):
            self.assertFalse(model_runner._kernel_warmed_up)
            return capture

        with (
            patch.object(graph_setup.current_platform, "synchronize"),
            patch.object(graph_setup.current_platform, "empty_cache"),
            patch.object(graph_setup, "set_global_graph_memory_pool"),
            patch.object(graph_setup.gc, "collect"),
            patch.object(graph_setup, "refresh_deep_gemm_layout_memory_budget"),
            patch.object(
                graph_setup,
                "capture_decode_graph",
                side_effect=capture_decode_graph,
            ),
        ):
            graph_setup.drop_elastic_cuda_graph_state(
                decode_runner=decode_runner,
                eager_runner=eager_runner,
            )
            result = graph_setup.recapture_elastic_cuda_graph(
                model_runner=model_runner,
            )

        decode_runner.backend.cleanup.assert_called_once_with()
        self.assertIs(result, capture)

    def test_post_start_budget_refresh_skips_scale_joiner(self):
        model_runner = SimpleNamespace(device="cuda")
        exec_config = SimpleNamespace(moe=SimpleNamespace(ep_join_mode="scale"))

        with (
            patch.object(
                graph_setup.envs.SGLANG_DEEPGEMM_STANDARD_LAYOUT,
                "get",
                return_value="auto",
            ),
            patch.object(graph_setup, "get_exec", return_value=exec_config),
            patch.object(graph_setup, "get_available_gpu_memory") as get_memory,
        ):
            graph_setup.refresh_deep_gemm_layout_memory_budget(
                model_runner, only_if_initialized=True
            )

        get_memory.assert_not_called()


if __name__ == "__main__":
    unittest.main()
