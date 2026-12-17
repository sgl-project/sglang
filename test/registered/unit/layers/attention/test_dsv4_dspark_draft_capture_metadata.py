"""The DSV4 backend's DSpark draft verify metadata: an eager draft forward does not
ask torch.cuda whether it is capturing on a torch build without CUDA, and once a
batch size's draft graph is captured, its replays keep the capture's metadata."""

import types
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.layers.attention import deepseek_v4_backend as dsv4
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

Backend = dsv4.DeepseekV4AttnBackend


class _Metadata:
    """Stands in for DSV4Metadata: one object per metadata build."""


def _draft_backend():
    backend = SimpleNamespace(
        is_dspark_draft=True,
        token_to_kv_pool=SimpleNamespace(request_window=None),
        _dspark_draft_full_metadata={},
        _dspark_draft_swa_only_bs=set(),
        forward_metadata=None,
        tail_forward_metadata=None,
    )
    for method in (
        Backend.init_forward_metadata_in_graph,
        Backend.dspark_draft_swa_only_prep,
        Backend.dspark_draft_replay_skips_prep,
    ):
        setattr(backend, method.__name__, types.MethodType(method, backend))

    def build(forward_batch):
        backend.forward_metadata = _Metadata()

    def capture(forward_batch):
        # the capture records only the SWA metadata, on the warmup's full metadata
        backend._dspark_draft_swa_only_bs.add(forward_batch.batch_size)
        backend.forward_metadata = backend._dspark_draft_full_metadata[
            forward_batch.batch_size
        ]

    backend._init_forward_metadata_in_graph = build
    backend._init_dspark_draft_swa_metadata_in_graph = capture
    return backend


def _draft_verify(bs=2):
    return SimpleNamespace(
        forward_mode=ForwardMode.TARGET_VERIFY,
        batch_size=bs,
        out_cache_loc=object(),
    )


class TestDSparkDraftCaptureMetadata(CustomTestCase):
    def setUp(self):
        patcher = patch.object(dsv4, "DSV4Metadata", _Metadata)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _capturing(self, value):
        return patch.object(
            dsv4.torch.cuda, "is_current_stream_capturing", return_value=value
        )

    def test_an_eager_draft_verify_without_cuda_does_not_ask_about_capture(self):
        """On a torch build without CUDA (XPU), torch.cuda's capture query raises;
        the draft's first eager verify forward asked it."""
        backend = _draft_backend()
        with (
            patch.object(dsv4, "_is_cuda", False),
            patch.object(
                dsv4.torch.cuda,
                "is_current_stream_capturing",
                side_effect=RuntimeError("no CUDA"),
            ),
        ):
            backend.init_forward_metadata_in_graph(_draft_verify())
        self.assertIsInstance(backend.forward_metadata, _Metadata)
        self.assertEqual(backend._dspark_draft_full_metadata, {})

    def test_an_eager_draft_verify_after_the_capture_keeps_the_captures_metadata(
        self,
    ):
        """The replay installs the metadata the capture recorded into, which an
        eager draft verify at the same batch size must not replace."""
        backend = _draft_backend()
        with patch.object(dsv4, "_is_cuda", True):
            with self._capturing(False):
                backend.init_forward_metadata_in_graph(_draft_verify())  # warmup
            warmup = backend.forward_metadata
            with self._capturing(True):
                backend.init_forward_metadata_in_graph(_draft_verify())  # capture
            self.assertIs(backend.forward_metadata, warmup)
            with self._capturing(False):
                backend.init_forward_metadata_in_graph(_draft_verify())  # eager
            self.assertIsNot(backend.forward_metadata, warmup)
            self.assertTrue(backend.dspark_draft_replay_skips_prep(2))
        self.assertIs(backend.forward_metadata, warmup)


if __name__ == "__main__":
    unittest.main()
