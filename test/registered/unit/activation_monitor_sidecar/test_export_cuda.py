"""CUDA graph coverage for engine-side probe feature export."""

import unittest
from types import SimpleNamespace

import torch
from sglang.srt.activation_monitors.sidecar_binding import SidecarBinding
from sglang.srt.model_executor.forward_batch_info import ForwardMode

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=15, stage="base-b", runner_config="1-gpu-small")


@unittest.skipUnless(torch.cuda.is_available(), "CUDA is required")
class TestSidecarExportCuda(unittest.TestCase):
    def test_unified_history_graph_follows_remapped_pages(self):
        binding = object.__new__(SidecarBinding)
        binding.input_scores, binding.publisher = True, object()
        binding.history_window, binding.page_size = 2, 4
        binding.cache_owner = SimpleNamespace(layer_transfer_counter=None)
        binding.req_to_token = torch.tensor([[4, 5, 6]], device="cuda")
        binding.history_v2p = torch.tensor([0, 3, 2, 1], device="cuda")
        binding.token_origins = torch.arange(32, device="cuda").reshape(16, 2)
        binding.token_origins[0].zero_()
        batch = SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            input_ids=torch.tensor([42], device="cuda"),
            req_pool_indices=torch.tensor([0], device="cuda"),
            positions=torch.tensor([2], device="cuda"),
        )
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                binding.prepare(batch)
        torch.cuda.current_stream().wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            binding.prepare(batch)
        history = binding.history
        for physical_page in (3, 2, 1, -1):
            binding.history_v2p[1] = physical_page
            graph.replay()
            if physical_page < 0:
                self.assertEqual(torch.count_nonzero(history).item(), 0)
                continue
            torch.testing.assert_close(
                history[0],
                binding.token_origins[physical_page * 4 : physical_page * 4 + 2],
            )


if __name__ == "__main__":
    unittest.main()
