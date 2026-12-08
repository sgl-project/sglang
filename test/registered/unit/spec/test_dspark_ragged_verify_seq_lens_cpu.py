"""Unit tests for the seq_lens_cpu gate in TargetVerifyExecutor._run_ragged."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.speculative.dspark_components import dspark_verify as verify_mod
from sglang.srt.speculative.dspark_components.dspark_verify import TargetVerifyExecutor
from sglang.srt.speculative.ragged_verify import RaggedVerifyLayout
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class _NoCpuSyncTensor:
    """Proxy wrapping verify_lens that fails if .cpu() is called."""

    def __init__(self, inner: torch.Tensor):
        self._inner = inner

    def cpu(self):
        raise AssertionError("Unexpected D2H sync via layout.verify_lens.cpu()")

    def tolist(self):
        return self._inner.tolist()


def _make_executor(attn_backend) -> TargetVerifyExecutor:
    executor = TargetVerifyExecutor.__new__(TargetVerifyExecutor)
    executor.verify_num_draft_tokens = 8
    executor._target_is_dsv41 = False
    executor._verify_backend_self_adds_seq_lens_cache = None
    executor.target_worker = SimpleNamespace(
        model_runner=SimpleNamespace(attn_backend=attn_backend),
        forward_batch_generation=lambda **kwargs: SimpleNamespace(
            logits_output="ok_logits",
            can_run_cuda_graph=True,
        ),
    )
    return executor


def _make_device_only_layout() -> RaggedVerifyLayout:
    raw = RaggedVerifyLayout.from_verify_lens_device(
        verify_lens=torch.tensor([8, 1, 3], dtype=torch.int32),
        graph_num_tokens=16,
    )
    return RaggedVerifyLayout(
        verify_lens=_NoCpuSyncTensor(raw.verify_lens),
        graph_num_tokens=raw.graph_num_tokens,
        extend_start_loc=raw.extend_start_loc,
        qo_indptr_device=raw.qo_indptr_device,
        verify_lens_cpu=None,
    )


def _make_ragged_window() -> SimpleNamespace:
    return SimpleNamespace(
        verify_ids=torch.zeros((16,), dtype=torch.int64),
        positions=torch.zeros((16,), dtype=torch.int64),
        window_index=None,
        verify_cache_loc=torch.zeros((16,), dtype=torch.int64),
    )


class TestRaggedVerifySeqLensCpuGate(CustomTestCase):
    def test_skips_d2h_sync_when_needs_cpu_seq_lens_false(self):
        executor = _make_executor(SimpleNamespace(needs_cpu_seq_lens=False))
        layout = _make_device_only_layout()
        batch = SimpleNamespace(
            seq_lens_cpu=torch.tensor([10, 20, 30], dtype=torch.int64),
            seq_lens_sum=60,
            out_cache_loc=None,
            reqs=[],
        )
        observed = {}

        class _FakeVerifyInput:
            def __init__(self, **kwargs):
                self.live_seq_lens_cpu = kwargs.get("live_seq_lens_cpu")

            def prepare_for_verify(self, b, _tw):
                observed["seq_lens_cpu"] = b.seq_lens_cpu.tolist()
                observed["seq_lens_sum"] = b.seq_lens_sum
                return SimpleNamespace(mark_forward_metadata_ready=lambda: None), True

        with patch.object(verify_mod, "DFlashVerifyInput", _FakeVerifyInput):
            res = executor._run_ragged(
                batch=batch,
                layout=layout,
                ragged_window=_make_ragged_window(),
                iteration_ids=None,
            )

        self.assertTrue(res.can_run_cuda_graph)
        self.assertEqual(observed["seq_lens_cpu"], [10, 20, 30])
        self.assertEqual(observed["seq_lens_sum"], 60)
        self.assertEqual(batch.seq_lens_cpu.tolist(), [10, 20, 30])
        self.assertEqual(batch.seq_lens_sum, 60)

    def test_skips_d2h_sync_when_backend_self_adds_seq_lens(self):
        executor = _make_executor(
            SimpleNamespace(
                needs_cpu_seq_lens=True,
                make_forward_metadata_from_raw_verify=lambda *a, **k: None,
            )
        )
        layout = _make_device_only_layout()
        batch = SimpleNamespace(
            seq_lens_cpu=torch.tensor([10, 20, 30], dtype=torch.int64),
            seq_lens_sum=60,
            out_cache_loc=None,
            reqs=[],
        )

        class _FakeVerifyInput:
            def __init__(self, **kwargs):
                self.live_seq_lens_cpu = kwargs.get("live_seq_lens_cpu")

            def prepare_for_verify(self, _b, _tw):
                return SimpleNamespace(mark_forward_metadata_ready=lambda: None), True

        with patch.object(verify_mod, "DFlashVerifyInput", _FakeVerifyInput):
            res = executor._run_ragged(
                batch=batch,
                layout=layout,
                ragged_window=_make_ragged_window(),
                iteration_ids=None,
            )

        self.assertTrue(res.can_run_cuda_graph)

    def test_widens_seq_lens_cpu_when_backend_requires_it(self):
        executor = _make_executor(SimpleNamespace(needs_cpu_seq_lens=True))
        layout = RaggedVerifyLayout.from_verify_lens_device(
            verify_lens=torch.tensor([8, 1, 3], dtype=torch.int32),
            graph_num_tokens=16,
        )
        batch = SimpleNamespace(
            seq_lens_cpu=torch.tensor([10, 20, 30], dtype=torch.int64),
            seq_lens_sum=60,
            out_cache_loc=None,
            reqs=[],
        )
        observed = {}

        class _FakeVerifyInput:
            def __init__(self, **kwargs):
                self.live_seq_lens_cpu = kwargs.get("live_seq_lens_cpu")

            def prepare_for_verify(self, b, _tw):
                observed["seq_lens_cpu"] = b.seq_lens_cpu.tolist()
                observed["seq_lens_sum"] = b.seq_lens_sum
                return SimpleNamespace(mark_forward_metadata_ready=lambda: None), False

        with patch.object(verify_mod, "DFlashVerifyInput", _FakeVerifyInput):
            executor._run_ragged(
                batch=batch,
                layout=layout,
                ragged_window=_make_ragged_window(),
                iteration_ids=None,
            )

        self.assertEqual(observed["seq_lens_cpu"], [18, 21, 33])
        self.assertEqual(observed["seq_lens_sum"], 72)
        self.assertEqual(batch.seq_lens_cpu.tolist(), [10, 20, 30])
        self.assertEqual(batch.seq_lens_sum, 60)


if __name__ == "__main__":
    unittest.main()
