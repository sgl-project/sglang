"""Tests for opt-in GPU placement across tokenizer worker lifetimes."""

import os
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from sglang.srt.multimodal import tokenizer_gpu_placement as placement


class VideoWorkerGPUPlacementTests(unittest.TestCase):
    def setUp(self):
        placement.release_video_worker_device()
        self.addCleanup(placement.release_video_worker_device)

    def test_default_is_unchanged(self):
        cuda = Mock()
        self.assertIsNone(placement.assign_video_worker_device(None, cuda))
        cuda.set_device.assert_not_called()

    def test_resolve_device_prefers_lease_including_zero(self):
        for lease, default, expected in [(None, 3, 3), (2, 0, 2), (0, 3, 0)]:
            with self.subTest(lease=lease, default=default):
                with patch.object(placement, "get_video_worker_device", return_value=lease):
                    self.assertEqual(placement.resolve_video_worker_device(default), expected)

    def test_validation_rejects_invalid_device_mappings(self):
        cases = [
            ([], 2),
            ([0], 2),
            ([0, -1], 2),
            ([0, True], 2),
            (["0", 1], 2),
            ([0, 1], 1),
        ]
        for devices, workers in cases:
            with self.subTest(devices=devices, workers=workers):
                with self.assertRaises(ValueError):
                    placement.validate_video_worker_devices(devices, workers)
        with self.assertRaises(ValueError):
            placement.validate_video_worker_devices([0, 1], 2, http2=True)
        self.assertEqual(
            placement.validate_video_worker_devices([0, 1], 2), [0, 1]
        )

    @unittest.skipIf(placement.fcntl is None, "POSIX file locks required")
    def test_lease_falls_back_to_free_slot_and_reuses_released_one(self):
        cuda = Mock()
        cuda.device_count.return_value = 4

        previous_lease_dir = os.environ.get(placement._LEASE_DIR_ENV)
        with placement.video_worker_gpu_lease_scope([0, 1]):
            directory = os.environ[placement._LEASE_DIR_ENV]
            held = os.open(str(Path(directory) / "slot-0.lock"), os.O_CREAT | os.O_RDWR, 0o600)
            try:
                placement.fcntl.flock(
                    held, placement.fcntl.LOCK_EX | placement.fcntl.LOCK_NB
                )
                self.assertEqual(placement.assign_video_worker_device([0, 1], cuda), 1)
                self.assertEqual(placement.get_video_worker_device(), 1)
                placement.release_video_worker_device()
                self.assertIsNone(placement.get_video_worker_device())
            finally:
                os.close(held)

            # Restart after only slot 0 becomes free.
            self.assertEqual(placement.assign_video_worker_device([0, 1], cuda), 0)
            self.assertEqual(cuda.set_device.call_args_list[-1].args, (0,))
        self.assertEqual(
            os.environ.get(placement._LEASE_DIR_ENV), previous_lease_dir
        )

    @unittest.skipIf(placement.fcntl is None, "POSIX file locks required")
    def test_invalid_visible_gpu_fails_before_acquiring_slot(self):
        cuda = Mock()
        cuda.device_count.return_value = 2
        with placement.video_worker_gpu_lease_scope([0, 2]):
            with self.assertRaisesRegex(ValueError, "visible CUDA"):
                placement.assign_video_worker_device([0, 2], cuda)
        cuda.set_device.assert_not_called()

    @unittest.skipIf(placement.fcntl is None, "POSIX file locks required")
    def test_failed_cuda_initialization_releases_lease(self):
        cuda = Mock()
        cuda.device_count.return_value = 2
        cuda.set_device.side_effect = RuntimeError("CUDA unavailable")
        with placement.video_worker_gpu_lease_scope([0, 1]):
            with self.assertRaisesRegex(RuntimeError, "CUDA unavailable"):
                placement.assign_video_worker_device([0, 1], cuda)
            cuda.set_device.side_effect = None
            self.assertEqual(placement.assign_video_worker_device([0, 1], cuda), 0)
