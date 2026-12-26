import unittest
from unittest.mock import Mock, call, patch

from sglang.srt.managers.scheduler_components import internal_state
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestSchedulerAllocatorMemory(unittest.TestCase):
    def setUp(self):
        scheduler = Mock()
        self.runner = scheduler.tp_worker.model_runner
        self.runner.gpu_id = 3
        self.runner.weight_load_mem_usage = 1.5
        scheduler.token_to_kv_pool_allocator.get_kvcache.return_value.mem_usage = 0.5
        scheduler.startup_available_gpu_memory_gb = 12
        scheduler.max_total_num_tokens = 8192
        scheduler.swa_tokens_per_layer = None
        scheduler.window_token_capacities.return_value = {}
        scheduler.tp_worker.graph_memory_usage = None
        scheduler.draft_worker = None
        self.controller = internal_state.SchedulerInternalStateController(
            scheduler, record_step_time=False
        )

    @patch.object(internal_state.torch, "cuda")
    def test_cuda_reports_current_bytes_on_worker_device(self, cuda):
        self.runner.device = "cuda"
        cuda.memory_allocated.side_effect = [5_000_000_512, 512]
        cuda.memory_reserved.return_value = 6_000_001_024
        for expected in (5_000_000_512, 512):
            state = {}
            self.controller._add_memory_usage(state)
            usage = state["memory_usage"]
            self.assertEqual(usage["torch_allocated_bytes"], expected)
            self.assertEqual(usage["torch_reserved_bytes"], 6_000_001_024)
            self.assertEqual(usage["token_capacity"], 8192)
        self.assertEqual(cuda.memory_allocated.call_args_list, [call(3), call(3)])
        self.assertEqual(cuda.memory_reserved.call_args_list, [call(3), call(3)])
        cuda.synchronize.assert_not_called()

    @patch.object(internal_state.torch, "cuda")
    def test_non_cuda_omits_allocator_fields(self, cuda):
        for device in ("cpu", "xpu", "npu"):
            with self.subTest(device=device):
                self.runner.device = device
                state = {}
                self.controller._add_memory_usage(state)
                usage = state["memory_usage"]
                self.assertNotIn("torch_allocated_bytes", usage)
                self.assertNotIn("torch_reserved_bytes", usage)
                self.assertEqual(usage["weight"], 1.5)
        self.assertEqual(cuda.mock_calls, [])


if __name__ == "__main__":
    unittest.main()
