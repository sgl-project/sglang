"""TRTLLM MHA prefill reuses the backend's persistent multi-CTAs KV counter.

FlashInfer's trtllm-gen context attention allocates and zero-fills a counter
buffer per call when the caller passes none. The backend hands it the buffer it
already owns for decode; these cases pin when that buffer is reused, when a
temporary replaces it, and that a captured address is never rebound.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.attention import trtllm_mla_backend as mla
from sglang.srt.layers.attention.trtllm_mha_backend import TRTLLMHAAttnBackend
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

_NUM_Q_HEADS = 64
_BYTES_PER_REQUEST_HEAD = 16


def _fake_flashinfer():
    # Stand-in sizing: the real one also scales with batch and head count.
    return SimpleNamespace(
        utils=SimpleNamespace(
            get_device_sm_count=lambda device: 148,
            get_trtllm_gen_multi_ctas_kv_counter_bytes=lambda batch, heads, sms: (
                batch * heads * _BYTES_PER_REQUEST_HEAD
            ),
        )
    )


def _make_backend(max_batch_size: int):
    backend = object.__new__(TRTLLMHAAttnBackend)
    backend.device = "cpu"
    backend._multi_ctas_kv_counter_num_q_heads = _NUM_Q_HEADS
    backend._multi_ctas_kv_counter_buffer = torch.zeros(
        max_batch_size * _NUM_Q_HEADS * _BYTES_PER_REQUEST_HEAD, dtype=torch.uint8
    )
    return backend


class TestContextKvCounter(CustomTestCase):
    def setUp(self):
        for patcher in (
            patch.object(mla, "flashinfer", _fake_flashinfer(), create=True),
            # Eager unless a case says otherwise; CPU builds cannot query it.
            patch.object(torch.cuda, "is_current_stream_capturing", lambda: False),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_batch_within_capacity_reuses_the_persistent_buffer(self):
        backend = _make_backend(max_batch_size=32)
        for batch in (1, 31, 32):
            self.assertIs(
                backend._multi_ctas_kv_counter_for(batch),
                backend._multi_ctas_kv_counter_buffer,
            )

    def test_wider_eager_batch_takes_a_zeroed_temporary(self):
        """A rebind would free the address the decode graphs replay."""
        backend = _make_backend(max_batch_size=32)
        persistent = backend._multi_ctas_kv_counter_buffer
        ptr = persistent.data_ptr()

        counter = backend._multi_ctas_kv_counter_for(33)

        self.assertIsNot(counter, persistent)
        self.assertEqual(counter.numel(), 33 * _NUM_Q_HEADS * _BYTES_PER_REQUEST_HEAD)
        self.assertEqual(int(counter.count_nonzero()), 0)
        self.assertIs(backend._multi_ctas_kv_counter_buffer, persistent)
        self.assertEqual(backend._multi_ctas_kv_counter_buffer.data_ptr(), ptr)

    def test_wider_batch_during_capture_leaves_allocation_to_flashinfer(self):
        backend = _make_backend(max_batch_size=32)
        with patch.object(torch.cuda, "is_current_stream_capturing", lambda: True):
            self.assertIsNone(backend._multi_ctas_kv_counter_for(33))
            self.assertIs(
                backend._multi_ctas_kv_counter_for(32),
                backend._multi_ctas_kv_counter_buffer,
            )


if __name__ == "__main__":
    unittest.main()
