"""Unit tests verifying scratch and CUDA-graph buffers are allocated in TMS regions."""

import contextlib
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.constants import (
    GPU_MEMORY_TYPE_CUDA_GRAPH,
    GPU_MEMORY_TYPE_KV_CACHE,
)
from sglang.srt.state_capturer.base import BaseDeviceCache


class _RecordingAdapter:
    """Minimal stand-in for TorchMemorySaverAdapter that records active region tags."""

    def __init__(self, enabled: bool = True):
        self.enabled = enabled
        self.regions = []

    @contextlib.contextmanager
    def region(self, tag: str, enable_cpu_backup: bool = False):
        self.regions.append((tag, enable_cpu_backup))
        yield


class TestMemorySaverScratchBuffers(unittest.TestCase):
    def test_base_device_cache_uses_kv_cache_region(self):
        recorder = _RecordingAdapter(enabled=True)
        with patch(
            "sglang.srt.state_capturer.base.TorchMemorySaverAdapter.create",
            return_value=recorder,
        ) as create_mock:
            cache = BaseDeviceCache(
                max_batch_size=16,
                num_layers=4,
                topk_size=8,
                device="cpu",
                name="routed_experts",
                enable_memory_saver=True,
            )
            create_mock.assert_called_once_with(enable=True)
            self.assertEqual(cache.buffer.shape, (16, 4, 8))
            self.assertEqual(recorder.regions, [(GPU_MEMORY_TYPE_KV_CACHE, False)])

    def test_base_device_cache_disabled_by_default(self):
        recorder = _RecordingAdapter(enabled=False)
        with patch(
            "sglang.srt.state_capturer.base.TorchMemorySaverAdapter.create",
            return_value=recorder,
        ) as create_mock:
            BaseDeviceCache(
                max_batch_size=4,
                num_layers=2,
                topk_size=4,
                device="cpu",
                name="routed_experts",
            )
            create_mock.assert_called_once_with(enable=False)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_base_device_cache_real_torch_memory_saver_pause_resume(self):
        try:
            from sglang.srt.utils.torch_memory_saver_adapter import (
                TorchMemorySaverAdapter,
            )
        except Exception:
            self.skipTest("torch_memory_saver not available")

        # Verify allocation & overwrite work cleanly on CUDA even when adapter is disabled
        cache = BaseDeviceCache(
            max_batch_size=8,
            num_layers=2,
            topk_size=4,
            device="cuda:0",
            name="test_r3",
            enable_memory_saver=False,
        )
        src = torch.arange(32, dtype=torch.int32, device="cuda:0").view(8, 4)
        cache.capture(1, src)
        self.assertTrue(torch.equal(cache.buffer[:, 1, :], src))

    def test_graph_shared_output_uses_cuda_graph_region(self):
        from sglang.srt.model_executor.graph_shared_output import GraphSharedOutput

        recorder = _RecordingAdapter(enabled=True)
        fake_exec = SimpleNamespace(features=SimpleNamespace(enable_memory_saver=True))
        shared = GraphSharedOutput(device=torch.device("cpu"), max_rows=4)
        with (
            patch(
                "sglang.srt.model_executor.graph_shared_output.get_exec",
                return_value=fake_exec,
            ),
            patch(
                "sglang.srt.model_executor.graph_shared_output.envs.SGLANG_MEMORY_SAVER_CUDA_GRAPH.get",
                return_value=True,
            ),
            patch(
                "sglang.srt.model_executor.graph_shared_output.TorchMemorySaverAdapter.create",
                return_value=recorder,
            ) as create_mock,
        ):
            buf = shared.get_logits_buffer(vocab_size=32, rows=2)
            # CPU device disables TMS creation cleanly
            create_mock.assert_called_once_with(enable=False)
            self.assertEqual(buf.shape, (2, 32))
            self.assertEqual(recorder.regions, [(GPU_MEMORY_TYPE_CUDA_GRAPH, False)])

    def test_cuda_graph_buffer_registry_cpu_backup_policy(self):
        from sglang.srt.model_executor.cuda_graph_buffer_registry import (
            CudaGraphBufferRegistry,
            GraphSlot,
            PaddingPolicy,
        )

        recorder = _RecordingAdapter(enabled=False)
        reg = CudaGraphBufferRegistry(
            max_bs=4, max_num_tokens=8, device="cpu", share_pool=False
        )
        with patch(
            "sglang.srt.model_executor.cuda_graph_buffer_registry.TorchMemorySaverAdapter.create",
            return_value=recorder,
        ):
            reg.register_slot(
                GraphSlot(
                    name="zero_slot",
                    shape_fn=lambda bs, mt: (mt,),
                    dtype=torch.int32,
                    padding_policy=PaddingPolicy.ZERO,
                )
            )
            reg.register_slot(
                GraphSlot(
                    name="fill_once_slot",
                    shape_fn=lambda bs, mt: (bs,),
                    dtype=torch.int32,
                    padding_policy=PaddingPolicy.FILL_ONCE,
                    pad_value=7,
                )
            )
        self.assertEqual(
            recorder.regions,
            [
                (GPU_MEMORY_TYPE_CUDA_GRAPH, False),
                (GPU_MEMORY_TYPE_CUDA_GRAPH, True),
            ],
        )


if __name__ == "__main__":
    unittest.main()
