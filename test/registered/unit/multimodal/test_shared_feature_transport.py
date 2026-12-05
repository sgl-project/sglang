"""Cached features sent by linking one shared file instead of copying it per request."""

import asyncio
import errno
import gc
import os
import pickle
import signal
import subprocess
import sys
import unittest
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Optional
from unittest.mock import patch

import torch

from sglang.srt.managers.mm_utils import ShmPointerMMData
from sglang.srt.multimodal.cache import MultimodalPreprocessCache
from sglang.srt.multimodal.media_artifacts import (
    MediaArtifactCacheMixin,
    MediaArtifactInput,
)
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.transport import shared_feature
from sglang.srt.multimodal.transport.feature_transport import (
    MultimodalFeatureTransport,
)
from sglang.srt.multimodal.transport.shared_feature import (
    link_shared_feature,
    share_feature,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _segments() -> set[str]:
    prefix = f"sgl_shm_mm_{os.getpid()}_"
    return {name for name in os.listdir("/dev/shm") if name.startswith(prefix)}


def _receive(pointer: ShmPointerMMData) -> torch.Tensor:
    """What a scheduler rank does with a dispatched pointer."""
    return pickle.loads(pickle.dumps(pointer)).materialize()


@dataclass(frozen=True)
class _Artifact:
    content_digest: str
    artifact_key: str
    feature_hash: int
    feature: Optional[torch.Tensor]

    @property
    def has_feature(self) -> bool:
        return self.feature is not None

    def cache_value(self):
        return self

    def cache_size_items(self):
        return (self.feature,)


class _Processor(MediaArtifactCacheMixin):
    artifact_modality = Modality.IMAGE

    def __init__(self):
        self.processor_fingerprint = "processor"
        self.trust_mm_content_hashes = False
        self.mm_preprocess_cache = MultimodalPreprocessCache(1 << 20)
        self.mm_processor_executor = None
        self.io_executor = ThreadPoolExecutor(max_workers=2)
        self._feature_transport = SimpleNamespace(share_cached_feature=share_feature)

    def decode_media_snapshot(self, snapshot, modality):
        return snapshot.data

    def prepare_artifact_batch(self, entries: list[MediaArtifactInput]):
        return [
            _Artifact(
                entry.content_digest,
                entry.artifact_key,
                0,
                torch.full((256,), entry.media[0], dtype=torch.float32),
            )
            for entry in entries
        ]


@unittest.skipUnless(shared_feature._linking_works(), "needs linkable /dev/shm files")
class TestSharedFeatureTransport(CustomTestCase):
    def test_in_flight_dispatch_survives_the_cache_dropping_its_feature(self):
        """A dispatched name must keep the bytes until its receiver unlinks it."""
        before = _segments()
        source = torch.arange(1024, dtype=torch.float32)
        shared = share_feature(source)
        pointer = ShmPointerMMData(shared)
        del shared
        gc.collect()

        self.assertTrue(torch.equal(_receive(pointer), source))
        self.assertEqual(_segments(), before)

    def test_dropped_and_reshared_features_never_cross(self):
        """Evicting a feature and sharing another before a receiver opens the first
        dispatch must not hand that receiver the second feature's bytes.

        The second share can reuse the first one's descriptor number and object id,
        the way a recycled pool slot let a reader see another request's image.
        """
        first = share_feature(torch.zeros(4096))
        first_pointer = ShmPointerMMData(first)
        del first
        gc.collect()
        second = share_feature(torch.ones(4096))
        second_pointer = ShmPointerMMData(second)

        self.assertTrue(torch.equal(_receive(first_pointer), torch.zeros(4096)))
        self.assertTrue(torch.equal(_receive(second_pointer), torch.ones(4096)))

    def test_dispatches_share_one_file_but_receivers_get_private_copies(self):
        """A receiver writing its tensor must not change what other dispatches read."""
        source = torch.arange(1024, dtype=torch.float32)
        shared = share_feature(source)
        first, second = ShmPointerMMData(shared), ShmPointerMMData(shared)
        # Both dispatches name the one shared file; neither copied it.
        self.assertEqual(
            os.stat(f"/dev/shm/{first.shm_name}").st_ino,
            os.stat(f"/dev/shm/{second.shm_name}").st_ino,
        )

        _receive(first).zero_()

        self.assertTrue(torch.equal(_receive(second), source))
        self.assertTrue(torch.equal(_receive(ShmPointerMMData(shared)), source))
        self.assertTrue(torch.equal(shared, source))

    def test_writing_a_shared_feature_faults(self):
        """An in-place write by the tokenizer must not change what dispatches read."""
        code = (
            "import torch\n"
            "from sglang.srt.multimodal.transport.shared_feature import share_feature\n"
            "share_feature(torch.zeros(16)).add_(1)\n"
        )
        result = subprocess.run([sys.executable, "-c", code], capture_output=True)
        self.assertEqual(result.returncode, -signal.SIGSEGV, result.stderr[-2000:])

    def test_full_shm_keeps_the_copying_path(self):
        """Without room in /dev/shm the cache keeps its own tensor, and dispatch copies it."""
        before = shared_feature._shared_bytes
        with patch.object(
            shared_feature.os,
            "posix_fallocate",
            side_effect=OSError(errno.ENOSPC, "No space left on device"),
        ):
            self.assertIsNone(share_feature(torch.ones(16)))
        self.assertEqual(shared_feature._shared_bytes, before)

    def test_share_limit_counts_only_live_shared_features(self):
        """Sharing stops at the limit and resumes once a shared feature is freed.

        Only shared files count: segments copied for features that were not
        shared, which also fill /dev/shm, must not keep later ones unshared.
        """
        gc.collect()
        feature_bytes = 1024 * 4
        limit = shared_feature._shared_bytes + 2 * feature_bytes
        with (
            patch.object(shared_feature, "_share_limit", return_value=limit),
            patch.object(
                shared_feature.os,
                "statvfs",
                return_value=os.statvfs_result(
                    (4096, 4096, 100, 1, 1, 0, 0, 0, 0, 255)
                ),
            ),
        ):
            first = share_feature(torch.zeros(1024))
            second = share_feature(torch.zeros(1024))
            self.assertIsNotNone(first)
            self.assertIsNotNone(second)
            self.assertIsNone(share_feature(torch.zeros(1)))

            del first
            gc.collect()
            self.assertIsNotNone(share_feature(torch.zeros(1024)))

    def test_cache_hit_dispatches_by_link(self):
        """The miss that fills the cache and later hits send the shared tensor."""
        processor = _Processor()
        image = b"\x07image"
        try:
            miss = asyncio.run(processor.prepare_media_artifacts([image]))[0]
            hit = asyncio.run(processor.prepare_media_artifacts([image]))[0]
        finally:
            processor.io_executor.shutdown()

        self.assertIs(hit, miss)
        name = link_shared_feature(hit.feature)
        self.assertIsNotNone(name)
        os.unlink(f"/dev/shm/{name}")

    def test_only_the_shm_transport_shares(self):
        """Sharing for a transport that never links the file only pins /dev/shm."""
        cases = {
            "single-node cpu": ("cpu", True, True),
            "multi-node cpu": ("cpu", False, False),
            "cuda_ipc": ("cuda_ipc", True, False),
        }
        for name, (mode, shm, expected) in cases.items():
            transport = MultimodalFeatureTransport.__new__(MultimodalFeatureTransport)
            transport.keep_mm_features_on_device = mode != "cpu"
            with (
                self.subTest(name),
                patch(
                    "sglang.srt.managers.mm_utils.sends_features_through_shm",
                    return_value=shm,
                ),
                patch(
                    "sglang.srt.multimodal.transport.feature_transport.get_serving",
                    return_value=SimpleNamespace(tokenizer_worker_num=1),
                ),
            ):
                shared = transport.share_cached_feature(torch.ones(16))
                self.assertEqual(shared is not None, expected)


if __name__ == "__main__":
    unittest.main()
