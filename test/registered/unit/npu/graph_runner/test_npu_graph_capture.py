"""Minimal real-device capture/replay coverage for ``torch.npu.NPUGraph``."""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

# These tests capture real NPUGraphs on one Ascend device.
register_npu_ci(est_time=15, suite="extra-b-test-1-npu-a3")
register_npu_ci(est_time=15, suite="nightly-test-1-npu-a3", nightly=True)


@unittest.skipUnless(
    hasattr(torch, "npu") and torch.npu.is_available(), "requires an Ascend NPU"
)
class TestNPUGraphCapture(CustomTestCase):
    def test_replay_reads_updated_static_input(self):
        static_input = torch.tensor([1.0, 2.0], device="npu")
        torch.npu.synchronize()
        for _ in range(2):
            static_output = static_input * 2
        torch.npu.synchronize()

        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            static_output = static_input * 2

        static_input.copy_(torch.tensor([3.0, 4.0], device="npu"))
        graph.replay()
        torch.npu.synchronize()

        torch.testing.assert_close(
            static_output.cpu(), torch.tensor([6.0, 8.0]), rtol=0, atol=0
        )

    def test_pingpong_fia_matches_eager_with_changing_kv_lengths(self):
        from sglang.srt.hardware_backend.npu.graph_runner import (
            npu_cudagraph_backend as mod,
        )
        from sglang.srt.model_executor.runner.shape_key import ShapeKey
        from sglang.srt.runtime_context import get_parallel

        # Distinct KV lengths must change the output, not just the host payload.
        q = torch.randn(1, 8, 128, dtype=torch.float16, device="npu")
        k = torch.randn(2, 128, 1024, dtype=q.dtype, device="npu")
        v = torch.randn_like(k)
        table = torch.tensor([[0, 1]], dtype=torch.int32, device="npu")

        def attention(length):
            return torch.ops.npu.npu_fused_infer_attention_score(
                q,
                k,
                v,
                block_table=table,
                block_size=128,
                num_heads=8,
                num_key_value_heads=8,
                input_layout="TND",
                scale=128**-0.5,
                actual_seq_lengths=[1],
                actual_seq_lengths_kv=[length],
            )[0]

        lengths = [17, 135, 53, 211, 98, 253, 64, 129, 33]
        expected = torch.stack([attention(n) for n in lengths]).cpu()
        key = ShapeKey(size=1)
        runner = SimpleNamespace(
            device_module=torch.npu,
            model_runner=SimpleNamespace(
                model_config=SimpleNamespace(
                    hf_config=SimpleNamespace(architectures=["Qwen3ForCausalLM"])
                )
            ),
        )
        for pingpong, async_update in ((False, False), (True, False), (True, True)):
            with (
                self.subTest(pingpong=pingpong, async_update=async_update),
                get_parallel().override(
                    tp_group=SimpleNamespace(world_size=1, barrier=mock.Mock())
                ),
                mod.envs.SGLANG_NPU_GRAPH_PINGPONG.override(pingpong),
                mod.envs.SGLANG_NPU_GRAPH_ASYNC_UPDATE.override(async_update),
            ):
                backend = mod.NPUCudaGraphBackend(runner)
                try:
                    with backend.capture_session(torch.npu.Stream()):
                        backend._capture_one(key, lambda: attention(128))
                    self.assertEqual(
                        len(backend._entries[key].slots), 2 if pingpong else 1
                    )
                    # Snapshot on the replay stream before the slot wraps around.
                    actual = [
                        backend.replay_with_input_update(
                            key, [n], attr_name="actual_seq_lengths_kv"
                        ).clone()
                        for n in lengths
                    ]
                    torch.testing.assert_close(
                        torch.stack(actual).cpu(), expected, rtol=0, atol=0
                    )
                finally:
                    backend.cleanup()


if __name__ == "__main__":
    unittest.main()
