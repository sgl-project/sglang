import unittest
from types import SimpleNamespace

import torch

from sglang.srt.eplb.expert_distribution import (
    _DetailSinglePassGatherer,
    _InfiniteBuffer,
)
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    CudaGraphConfig,
    PhaseConfig,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestPerTokenRecorder(unittest.TestCase):
    def test_unchunked_prefill(self):
        """Record a full context even when chunking is disabled."""
        self._check_batch(64, ForwardMode.EXTEND, chunked_prefill_size=-1)

    def test_large_decode(self):
        """Decode can exceed eight times the prefill chunk size."""
        self._check_batch(48, ForwardMode.DECODE)

    def test_decode_with_unresolved_request_limit(self):
        """Record a full decode batch before the request limit is resolved."""
        self._check_batch(4096, ForwardMode.DECODE, max_running_requests=None)

    def test_speculative_verification(self):
        """Each request contributes five verification rows."""
        self._check_batch(
            80,
            ForwardMode.TARGET_VERIFY,
            max_running_requests=16,
            speculative_num_draft_tokens=5,
        )

    def test_mixed_batch(self):
        """Record four prefill tokens alongside 48 decode tokens."""
        self._check_batch(52, ForwardMode.MIXED, enable_mixed_chunk=True)

    def test_graph_padding(self):
        """Capture buckets can exceed the live batch limit in either phase."""
        bucket = PhaseConfig(backend=Backend.FULL, max_bs=64)
        for mode, graph in [
            (ForwardMode.DECODE, CudaGraphConfig(decode=bucket, prefill=PhaseConfig())),
            (ForwardMode.EXTEND, CudaGraphConfig(prefill=bucket)),
        ]:
            with self.subTest(mode=mode):
                self._check_batch(64, mode, cuda_graph_config=graph)

    def test_padded_attention_parallel_batch(self):
        """Two DP ranks each round 23 tokens up to 24 for two-way attention TP."""
        self._check_batch(
            48,
            ForwardMode.DECODE,
            max_running_requests=46,
            tp_size=4,
            attn_dp_size=2,
        )

    def _check_batch(self, num_tokens, mode, **overrides):
        config = dict(
            device="cpu",
            chunked_prefill_size=4,
            max_running_requests=48,
            max_prefill_tokens=16,
            cuda_graph_config=CudaGraphConfig(prefill=PhaseConfig()),
            _model_config=SimpleNamespace(context_len=64),
        )
        config.update(overrides)
        with get_context().override_server_args(**config):
            gatherer = _DetailSinglePassGatherer(
                SimpleNamespace(num_layers=1, num_physical_experts=8), rank=0
            )
            tokens = torch.arange(num_tokens)
            ids = (tokens % 8).int().unsqueeze(1)
            gatherer.reset()
            gatherer.on_forward_pass_start(
                SimpleNamespace(
                    input_ids=tokens,
                    positions=tokens,
                    extend_seq_lens_cpu=None,
                    forward_mode=mode,
                )
            )
            gatherer.on_select_experts(0, ids)
            recorded = gatherer.collect()["topk_ids_of_layer"]
            torch.testing.assert_close(recorded[0, :, :1], ids)


class TestInfiniteBuffer(unittest.TestCase):
    def test_growth_inside_inference_mode_accepts_later_appends(self):
        """A buffer grown under inference_mode must still accept appends outside it."""
        buffer = _InfiniteBuffer(item_shape=(2,), dtype=torch.int32, device="cpu")
        with torch.inference_mode():
            for i in range(129):
                buffer.append(torch.full((2,), i, dtype=torch.int32))
        with torch.no_grad():
            buffer.append(torch.full((2,), 129, dtype=torch.int32))
        self.assertEqual(buffer.get_all()[:, 0].tolist(), list(range(130)))


if __name__ == "__main__":
    unittest.main()
