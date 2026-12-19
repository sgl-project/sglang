"""
Unit tests for coordinated checkpoint prefetch.

Verifies that weights loaded with prefetch enabled are bit-identical
to weights loaded without prefetch.
"""

import os
import tempfile
import threading
import unittest
from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import mock_open, patch

import safetensors.torch
import torch

from sglang.srt.configs.load_config import LoadConfig, LoadFormat
from sglang.srt.model_loader.loader import DefaultModelLoader
from sglang.srt.model_loader.weight_utils import (
    _get_fs_type,
    _prefetch_all_checkpoints,
    buffered_multi_thread_safetensors_weights_iterator,
    fastsafetensors_weights_iterator,
    safetensors_weights_iterator,
    should_auto_prefetch_checkpoints,
)
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=9, suite="base-a-test-cpu")


class _InlineThread:
    def __init__(self, target, daemon=None):
        self.target = target
        self.daemon = daemon

    def start(self):
        self.target()

    def join(self, timeout=None):
        pass

    def is_alive(self):
        return False


class _InlineExecutor:
    def __init__(self, max_workers):
        self.max_workers = max_workers

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc, tb):
        return False

    def submit(self, fn, *args, **kwargs):
        future = Future()
        try:
            future.set_result(fn(*args, **kwargs))
        except Exception as exc:
            future.set_exception(exc)
        return future


def _wait_all(fs, return_when):
    return set(fs), set()


class TestPrefetchCheckpoints(CustomTestCase):
    """Verify coordinated checkpoint prefetch behavior."""

    def setUp(self):
        # The fastsafetensors iterator asks for the current CUDA device; keep CPU runners off CUDA.
        current_device = patch("torch.cuda.current_device", return_value=0)
        current_device.start()
        self.addCleanup(current_device.stop)

    def _create_safetensors_files(self, tmpdir, num_shards=3):
        """Create real safetensors files with known tensor content."""
        paths = []
        for i in range(num_shards):
            tensors = {
                f"layer{i}.weight": torch.randn(32, 32),
                f"layer{i}.bias": torch.randn(32),
            }
            path = os.path.join(tmpdir, f"model-{i:05d}.safetensors")
            safetensors.torch.save_file(tensors, path)
            paths.append(path)
        return paths

    @patch("torch.distributed.is_initialized", return_value=False)
    def test_weights_match_with_and_without_prefetch(self, _):
        """Tensors yielded must be bit-identical regardless of prefetch flag."""
        with tempfile.TemporaryDirectory() as tmpdir:
            paths = self._create_safetensors_files(tmpdir)

            without = dict(safetensors_weights_iterator(paths, prefetch=False))
            with (
                patch("threading.Thread", _InlineThread),
                patch("concurrent.futures.ThreadPoolExecutor", _InlineExecutor),
                patch("concurrent.futures.wait", side_effect=_wait_all),
            ):
                with_pf = dict(safetensors_weights_iterator(paths, prefetch=True))

            self.assertEqual(set(without.keys()), set(with_pf.keys()))
            for name in without:
                torch.testing.assert_close(without[name], with_pf[name])

    @patch("torch.distributed.is_initialized", return_value=False)
    def test_wait_returns_after_worker_thread_failure(self, _):
        worker_errors = []
        with (
            patch(
                "concurrent.futures.ThreadPoolExecutor",
                side_effect=RuntimeError("worker failed"),
            ),
            patch(
                "threading.excepthook",
                side_effect=lambda args: worker_errors.append(args.exc_value),
            ),
        ):
            handle = _prefetch_all_checkpoints(["dummy.safetensors"], num_threads=1)
            handle.wait(timeout=5)

        self.assertTrue(handle.done)
        self.assertTrue(handle.failed)
        self.assertEqual(handle.errors, ())
        self.assertEqual(len(worker_errors), 1)
        self.assertIsInstance(worker_errors[0], RuntimeError)

    @patch("torch.distributed.is_initialized", return_value=False)
    def test_prefetch_keeps_bounded_pending_window(self, _):
        paths = [f"model-{i:05d}.safetensors" for i in range(20)]
        pending_sizes = []
        submitted_paths = []

        class RecordingExecutor(_InlineExecutor):
            def submit(self, fn, path, *args):
                submitted_paths.append(path)
                return super().submit(fn, path, *args)

        def record_pending_size(fs, return_when):
            pending_sizes.append(len(fs))
            return _wait_all(fs, return_when)

        with (
            patch("threading.Thread", _InlineThread),
            patch("concurrent.futures.ThreadPoolExecutor", RecordingExecutor),
            patch("concurrent.futures.wait", side_effect=record_pending_size),
            patch("sglang.srt.model_loader.weight_utils._prefetch_checkpoint_file"),
        ):
            _prefetch_all_checkpoints(paths, num_threads=4)

        self.assertEqual(submitted_paths, paths)
        self.assertLessEqual(max(pending_sizes), 4)

    @patch("torch.distributed.is_initialized", return_value=True)
    def test_prefetch_uses_node_local_rank_partitioning(self, _):
        paths = [f"model-{i:05d}.safetensors" for i in range(10)]
        loaded_paths = []

        # Rank 9 of 4 nodes x 4 ranks, with LOCAL_SIZE unset as on GPU.
        class FakeWorldGroup:
            rank = 9
            local_rank = 1
            local_size = 0

        with (
            patch("threading.Thread", _InlineThread),
            patch("concurrent.futures.ThreadPoolExecutor", _InlineExecutor),
            patch("concurrent.futures.wait", side_effect=_wait_all),
            get_parallel().override(
                world_group=FakeWorldGroup(), nnodes=4, launch_world_size=16
            ),
            patch(
                "sglang.srt.model_loader.weight_utils._prefetch_checkpoint_file",
                side_effect=lambda path, cancel_event: loaded_paths.append(path),
            ),
        ):
            _prefetch_all_checkpoints(paths, num_threads=2)

        self.assertEqual(sorted(loaded_paths), paths[1::4])

    @patch("torch.distributed.is_initialized", return_value=False)
    def test_prefetch_handle_cancels_before_scheduling_next_shard(self, _):
        paths = [f"model-{i:05d}.safetensors" for i in range(3)]
        started = threading.Event()
        release = threading.Event()
        loaded_paths = []

        def block_first_prefetch(path, cancel_event):
            loaded_paths.append(path)
            started.set()
            self.assertTrue(release.wait(timeout=5))

        with patch(
            "sglang.srt.model_loader.weight_utils._prefetch_checkpoint_file",
            side_effect=block_first_prefetch,
        ):
            handle = _prefetch_all_checkpoints(paths, num_threads=1)
            self.assertTrue(started.wait(timeout=5))
            with self.assertRaisesRegex(TimeoutError, "checkpoint prefetching"):
                handle.wait(timeout=0)
            handle.cancel()
            release.set()
            handle.wait(timeout=5)

        self.assertTrue(handle.cancelled)
        self.assertEqual(loaded_paths, paths[:1])

    @patch("torch.distributed.is_initialized", return_value=False)
    def test_buffered_loader_drops_cache_after_each_loaded_shard(self, _):
        with tempfile.TemporaryDirectory() as tmpdir:
            paths = self._create_safetensors_files(tmpdir, num_shards=3)

            with patch(
                "sglang.srt.model_loader.weight_utils._drop_file_cache_after_load"
            ) as drop_cache:
                loaded = list(
                    buffered_multi_thread_safetensors_weights_iterator(
                        paths,
                        max_workers=2,
                        drop_cache_after_load=True,
                    )
                )

            self.assertEqual(len(loaded), 6)
            self.assertEqual(
                [call.args[0] for call in drop_cache.call_args_list],
                paths,
            )

    @patch("torch.distributed.is_initialized", return_value=False)
    def test_buffered_loader_caps_inflight_bytes(self, _):
        with tempfile.TemporaryDirectory() as tmpdir:
            paths = self._create_safetensors_files(tmpdir, num_shards=5)
            shard_bytes = os.path.getsize(paths[0])
            reference = dict(safetensors_weights_iterator(paths))
            # max_workers=3: a window of 4 shards unless the byte cap is lower;
            # one shard is always admitted.
            for cap, window in ((None, 4), (2 * shard_bytes, 2), (1, 1)):
                submitted = []

                class _RecordingExecutor(_InlineExecutor):
                    def submit(self, fn, path):
                        submitted.append(path)
                        return super().submit(fn, path)

                loaded, peak = {}, 0
                weights = buffered_multi_thread_safetensors_weights_iterator(
                    paths, max_workers=3, disable_mmap=True, max_inflight_bytes=cap
                )
                with patch("concurrent.futures.ThreadPoolExecutor", _RecordingExecutor):
                    for name, tensor in weights:
                        shard = int(name.split(".")[0].removeprefix("layer"))
                        peak = max(peak, len(submitted) - (shard + 1))
                        loaded[name] = tensor
                self.assertEqual(peak, window, f"max_inflight_bytes={cap}")
                self.assertEqual(loaded.keys(), reference.keys())
                for name, tensor in reference.items():
                    self.assertTrue(torch.equal(loaded[name], tensor))

    @patch("torch.distributed.is_initialized", return_value=False)
    def test_fastsafetensors_drops_only_the_rank_owned_file(self, _):
        events = []
        test_case = self

        class FakeGroup:
            def rank(self):
                return 0

            def size(self):
                return 1

        class FakeBuffer:
            key_to_rank_lidx = {"weight": (0, 0)}

            def get_tensor(self, name):
                test_case.assertEqual(name, "weight")
                return torch.tensor([1.0])

        class FakeLoader:
            def __init__(self, group, device, nogds):
                test_case.assertIsInstance(group, FakeGroup)
                test_case.assertEqual(device.type, "cuda")
                test_case.assertFalse(nogds)

            def add_filenames(self, rank_file_map):
                test_case.assertEqual(
                    rank_file_map,
                    {0: ["model.safetensors"]},
                )

            def copy_files_to_device(self):
                return FakeBuffer()

            def close(self):
                events.append("close")

        with (
            patch(
                "sglang.srt.model_loader.weight_utils.SingleGroup",
                FakeGroup,
            ),
            patch(
                "sglang.srt.model_loader.weight_utils.SafeTensorsFileLoader",
                FakeLoader,
            ),
            patch(
                "sglang.srt.model_loader.weight_utils._drop_file_cache_after_load",
                side_effect=lambda path: events.append(f"drop:{path}"),
            ),
        ):
            loaded = list(
                fastsafetensors_weights_iterator(
                    ["model.safetensors"],
                    drop_cache_after_load=True,
                )
            )

        torch.testing.assert_close(loaded[0][1], torch.tensor([1.0]))
        self.assertEqual(events, ["close", "drop:model.safetensors"])

    @patch("torch.distributed.is_initialized", return_value=False)
    def test_fastsafetensors_uses_local_device_not_group_rank(self, _):
        """On multi-node TP the group rank exceeds the node's GPU count;
        the loader must copy to this process's current device, not cuda:{rank}."""
        devices = []

        class FakeGroup:
            def rank(self):
                return 3

            def size(self):
                return 1

        class FakeBuffer:
            key_to_rank_lidx = {}

        class FakeLoader:
            def __init__(self, group, device, nogds):
                devices.append(device)

            def add_filenames(self, rank_file_map):
                pass

            def copy_files_to_device(self):
                return FakeBuffer()

            def close(self):
                pass

        with (
            patch("sglang.srt.model_loader.weight_utils.SingleGroup", FakeGroup),
            patch(
                "sglang.srt.model_loader.weight_utils.SafeTensorsFileLoader",
                FakeLoader,
            ),
            patch("torch.cuda.current_device", return_value=1),
        ):
            list(fastsafetensors_weights_iterator(["model.safetensors"]))

        self.assertEqual(devices, [torch.device("cuda", 1)])


class TestAutoPrefetchDetection(CustomTestCase):
    """Verify the filesystem detection behind the ``auto`` prefetch default.

    Prefetch turns the loader's scattered mmap faults into sequential reads,
    which only pays off when a fault costs a network round trip and the
    checkpoint can stay resident in the page cache.
    """

    _MOUNTS = (
        "rootfs / ext4 rw 0 0\n"
        "10.0.0.1:/vol /data lustre rw 0 0\n"
        "/dev/nvme0n1 /data/local ext4 rw 0 0\n"
    )

    def _patch_mounts(self, contents=None):
        return patch("builtins.open", mock_open(read_data=contents or self._MOUNTS))

    def test_fs_type_picks_longest_matching_mount(self):
        """Nested mounts must resolve like the kernel does: longest prefix
        wins, so /data/local is ext4 even though /data is lustre."""
        with self._patch_mounts():
            self.assertEqual(_get_fs_type(["/data/model/f.safetensors"]), "lustre")
        with self._patch_mounts():
            self.assertEqual(_get_fs_type(["/data/local/model/f.safetensors"]), "ext4")
        with self._patch_mounts():
            self.assertEqual(_get_fs_type(["/opt/model/f.safetensors"]), "ext4")

    def test_fs_type_does_not_match_sibling_prefix(self):
        """/database must not match the /data mount by string prefix alone."""
        with self._patch_mounts():
            self.assertEqual(_get_fs_type(["/database/f.safetensors"]), "ext4")

    def test_fs_type_returns_empty_without_proc_mounts(self):
        """/proc/mounts is Linux-only; an unreadable file means "unknown"."""
        with patch("builtins.open", side_effect=OSError):
            self.assertEqual(_get_fs_type(["/data/f.safetensors"]), "")
        self.assertEqual(_get_fs_type([]), "")

    def _patch_sizing(self, total_bytes, avail_bytes):
        return (
            patch("os.path.getsize", return_value=total_bytes),
            patch(
                "psutil.virtual_memory",
                return_value=SimpleNamespace(available=avail_bytes),
            ),
        )

    def test_auto_enables_on_network_fs_that_fits_in_ram(self):
        p_size, p_mem = self._patch_sizing(10 * 1024**3, 100 * 1024**3)
        with self._patch_mounts(), p_size, p_mem:
            self.assertTrue(
                should_auto_prefetch_checkpoints(["/data/model/f.safetensors"])
            )

    def test_auto_stays_off_on_local_fs(self):
        """Local storage has no round-trip cost to amortize."""
        p_size, p_mem = self._patch_sizing(10 * 1024**3, 100 * 1024**3)
        with self._patch_mounts(), p_size, p_mem:
            self.assertFalse(
                should_auto_prefetch_checkpoints(["/data/local/model/f.safetensors"])
            )

    def test_auto_stays_off_when_checkpoint_exceeds_ram(self):
        """Prefetching a checkpoint larger than RAM would evict its own
        earlier pages, so the read is paid for twice."""
        p_size, p_mem = self._patch_sizing(95 * 1024**3, 100 * 1024**3)
        with self._patch_mounts(), p_size, p_mem:
            self.assertFalse(
                should_auto_prefetch_checkpoints(["/data/model/f.safetensors"])
            )

    def test_auto_stays_off_when_sizing_fails(self):
        with self._patch_mounts(), patch("os.path.getsize", side_effect=OSError):
            self.assertFalse(
                should_auto_prefetch_checkpoints(["/data/model/f.safetensors"])
            )

    def test_auto_requires_files(self):
        self.assertFalse(should_auto_prefetch_checkpoints([]))


class TestAutoPrefetchDispatch(CustomTestCase):
    """The ``auto`` default must consult detection only when left unset.

    Self-contained after #53964 pruned TestPrefetchDispatch: only the
    detection-consulting pair of the dispatch contract lives here, with
    the loader/patch scaffolding it needs inlined below.
    """

    def _make_loader(self, extra_config, load_format=LoadFormat.SAFETENSORS):
        load_config = LoadConfig(
            load_format=load_format,
            model_loader_extra_config=extra_config,
        )
        return DefaultModelLoader(load_config)

    def _make_source(self):
        # model_config=None skips maybe_add_mtp_safetensors. A real Source
        # (not a stand-in) so new fields with defaults are picked up.
        return DefaultModelLoader.Source(
            model_or_path="/dummy",
            revision=None,
            fall_back_to_pt=False,
        )

    def _server_args(self, prefetch, disable_mmap=False, drop_cache=False):
        return SimpleNamespace(
            weight_loader_disable_mmap=disable_mmap,
            weight_loader_prefetch_checkpoints=prefetch,
            weight_loader_prefetch_num_threads=4,
            weight_loader_drop_cache_after_load=drop_cache,
        )

    def _run(self, loader, **iterator_kwargs):
        # _get_weights_iterator returns a generator wrapping the chosen
        # iterator; consuming it forces the eager dispatch (the if/elif/else
        # that calls the iterator factory) to execute.
        list(
            loader._get_weights_iterator(
                self._make_source(),
                **iterator_kwargs,
            )
        )

    def _patch_dispatch(self, prefetch, disable_mmap=False, drop_cache=False):
        return (
            patch.object(
                DefaultModelLoader,
                "_prepare_weights",
                return_value=("/dummy", ["f.safetensors"], True),
            ),
            patch(
                "sglang.srt.model_loader.loader.get_model",
                return_value=self._server_args(prefetch, disable_mmap, drop_cache),
            ),
            patch(
                "sglang.srt.model_loader.loader."
                "buffered_multi_thread_safetensors_weights_iterator",
                return_value=iter([]),
            ),
            patch(
                "sglang.srt.model_loader.loader.safetensors_weights_iterator",
                return_value=iter([]),
            ),
            patch("sglang.srt.model_loader.loader.logger.debug"),
        )

    def test_unset_prefetch_consults_auto_detection(self):
        loader = self._make_loader({})
        p_prep, p_model, p_buffered, p_single, p_log = self._patch_dispatch(
            prefetch=None
        )
        with (
            p_prep,
            p_model,
            p_buffered as mock_buffered,
            p_single as mock_single,
            p_log,
            patch(
                "sglang.srt.model_loader.loader.should_auto_prefetch_checkpoints",
                return_value=True,
            ) as mock_auto,
        ):
            self._run(loader)
        mock_auto.assert_called_once_with(["f.safetensors"])
        mock_single.assert_called_once()
        mock_buffered.assert_not_called()

    def test_explicit_prefetch_skips_auto_detection(self):
        """An explicit True/False from the user is authoritative."""
        for explicit in (True, False):
            loader = self._make_loader({})
            p_prep, p_model, p_buffered, p_single, p_log = self._patch_dispatch(
                prefetch=explicit
            )
            with (
                p_prep,
                p_model,
                p_buffered,
                p_single,
                p_log,
                patch(
                    "sglang.srt.model_loader.loader.should_auto_prefetch_checkpoints",
                ) as mock_auto,
            ):
                self._run(loader)
            mock_auto.assert_not_called()


if __name__ == "__main__":
    unittest.main()
