"""
Unit tests for coordinated checkpoint prefetch.

Verifies that weights loaded with prefetch enabled are bit-identical
to weights loaded without prefetch.
"""

import functools
import json
import os
import tempfile
import threading
import time
import unittest
from concurrent.futures import Future
from unittest.mock import patch

import safetensors.torch
import torch

from sglang.srt.model_loader.weight_utils import (
    SelectedPrefetch,
    _prefetch_all_checkpoints,
    _prefetch_selected_tensors,
    _selected_read_ranges,
    buffered_multi_thread_safetensors_weights_iterator,
    fastsafetensors_weights_iterator,
    safetensors_weights_iterator,
)
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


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

    def test_selected_read_ranges_cover_only_kept_tensors(self):
        """Kept tensors merge across small gaps; dropped tensors are read only
        inside such a gap."""
        sizes = {"a": 3000, "b": 3000, "c": 4, "d": 2500, "e": 4000, "f": 50, "g": 9}
        keep = {"a", "c", "d", "g"}
        gap = 100
        with tempfile.TemporaryDirectory() as tmpdir:
            path = os.path.join(tmpdir, "model.safetensors")
            safetensors.torch.save_file(
                {k: torch.zeros(n, dtype=torch.uint8) for k, n in sizes.items()}, path
            )
            with open(path, "rb") as f:
                header_len = int.from_bytes(f.read(8), "little")
                header = json.loads(f.read(header_len))
            with patch(
                "sglang.srt.model_loader.weight_utils._SELECTED_PREFETCH_MERGE_GAP",
                gap,
            ):
                ranges = _selected_read_ranges(path, lambda n, _: n in keep)

        base = 8 + header_len
        kept_bytes = set()
        for name in keep:
            begin, end = header[name]["data_offsets"]
            kept_bytes.update(range(base + begin, base + end))
        self.assertTrue(all(a[1] < b[0] for a, b in zip(ranges, ranges[1:])))
        read = set().union(*(range(start, end) for start, end in ranges))
        self.assertTrue(kept_bytes <= read)
        extra = sorted(read - kept_bytes)
        runs = []
        for pos in extra:
            if runs and pos == runs[-1][1]:
                runs[-1][1] = pos + 1
            else:
                runs.append([pos, pos + 1])
        for start, end in runs:
            self.assertLessEqual(end - start, gap)
            self.assertIn(start - 1, kept_bytes)
            self.assertIn(end, kept_bytes)

    @patch("torch.distributed.is_initialized", return_value=False)
    def test_selected_prefetch_yields_identical_weights(self, _):
        """A prefetch selection changes what is read ahead, never what is loaded."""
        with tempfile.TemporaryDirectory() as tmpdir:
            paths = self._create_safetensors_files(tmpdir, num_shards=12)
            expected = dict(safetensors_weights_iterator(paths, prefetch=False))
            selection = SelectedPrefetch(
                keep=lambda name, nbytes: name.endswith(".bias"),
                node_rank=0,
                node_size=1,
            )
            for iterator in (
                safetensors_weights_iterator,
                functools.partial(
                    buffered_multi_thread_safetensors_weights_iterator, max_workers=2
                ),
            ):
                loaded = list(
                    iterator(paths, prefetch=True, prefetch_selection=selection)
                )
                self.assertEqual([n for n, _ in loaded], list(expected))
                for name, tensor in loaded:
                    torch.testing.assert_close(tensor, expected[name])

    @patch("torch.distributed.is_initialized", return_value=False)
    def test_selected_prefetch_partitions_files_across_the_node(self, _):
        """The node's ranks together prefetch every file exactly once."""
        paths = [f"model-{i:05d}.safetensors" for i in range(11)]
        read = []
        with (
            patch(
                "sglang.srt.model_loader.weight_utils._selected_read_ranges",
                return_value=[(0, 64)],
            ),
            patch(
                "sglang.srt.model_loader.weight_utils._read_ranges",
                side_effect=lambda path, ranges, cancel: read.append(path) or 0,
            ),
        ):
            for node_rank in range(3):
                handle = _prefetch_selected_tensors(
                    paths,
                    selection=SelectedPrefetch(
                        keep=lambda name, nbytes: True,
                        node_rank=node_rank,
                        node_size=3,
                    ),
                    num_threads=2,
                )
                handle.begin_file(len(paths))
                handle.wait(timeout=30)
        self.assertEqual(sorted(read), paths)

    @patch("torch.distributed.is_initialized", return_value=False)
    def test_selected_prefetch_stays_within_lookahead(self, _):
        """The prefetch starts no file more than its lookahead past the loader,
        so a selection larger than the page cache is not read and evicted
        before the loader reaches it."""
        paths = [f"model-{i:05d}.safetensors" for i in range(40)]
        started = []
        with (
            patch(
                "sglang.srt.model_loader.weight_utils._selected_read_ranges",
                side_effect=lambda path, keep: started.append(path) or [(0, 64)],
            ),
            patch(
                "sglang.srt.model_loader.weight_utils._read_ranges",
                return_value=0,
            ),
        ):
            handle = _prefetch_selected_tensors(
                paths,
                selection=SelectedPrefetch(
                    keep=lambda name, nbytes: True,
                    node_rank=0,
                    node_size=1,
                ),
                num_threads=2,
            )
            lookahead = handle._lookahead
            deadline = time.monotonic() + 30
            while len(started) < lookahead and time.monotonic() < deadline:
                time.sleep(0.01)
            time.sleep(0.5)
            self.assertEqual(sorted(started), paths[:lookahead])

            handle.begin_file(5)
            deadline = time.monotonic() + 30
            while len(started) < lookahead + 6 and time.monotonic() < deadline:
                time.sleep(0.01)
            time.sleep(0.5)
            self.assertEqual(sorted(started), paths[: lookahead + 6])

            handle.stop(timeout=30)
            self.assertTrue(handle.done)


if __name__ == "__main__":
    unittest.main()
