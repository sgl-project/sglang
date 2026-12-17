"""Decode graph capture must start without an eager prefill's SWA window."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import torch

from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestSWARecapture(CustomTestCase):
    def test_target_verify_capture_after_eager_prefill(self):
        from sglang.srt.layers.attention.deepseek_v4_backend import (
            DeepseekV4AttnBackend,
        )

        # Only the host-side metadata setup is needed. Do not allocate a KV pool.
        backend = SimpleNamespace(
            _resolve_verify_layout=Mock(return_value=None),
            _target_verify_graph_key=lambda bs, ragged_layout: (bs, bs * 6),
        )
        backend.cuda_int32_kwargs = dict(dtype=torch.int32, device="cpu")
        backend.max_kv_len = 4096
        backend.needs_cpu_seq_lens = False
        backend.is_dspark_draft = False
        backend.speculative_num_draft_tokens = 6
        backend.online_c128_mtp = Mock()
        backend.online_c128_mtp.enabled.return_value = False
        backend.init_forward_metadata_target_verify = Mock()
        backend.replay_cuda_graph_metadata_from = Mock()
        backend.forward_metadata = None
        for rows, replay in ((1203, False), (2, False), (24, False), (0, True)):
            with self.subTest(rows=rows, replay=replay):
                backend.encoder_row_floor = torch.arange(rows) if rows else None
                backend.encoder_replay = replay
                for bs in (4, 3, 2, 1):
                    batch = SimpleNamespace(
                        forward_mode=ForwardMode.TARGET_VERIFY,
                        batch_size=bs,
                        req_pool_indices=torch.arange(bs),
                        seq_lens=torch.ones(bs, dtype=torch.int32),
                        positions=torch.arange(bs * 6),
                        ragged_verify_layout=None,
                    )
                    DeepseekV4AttnBackend.init_forward_metadata_out_graph(
                        backend, batch, in_capture=True
                    )
                    self.assertIsNone(backend.encoder_row_floor)
                    self.assertFalse(backend.encoder_replay)


if __name__ == "__main__":
    unittest.main()
