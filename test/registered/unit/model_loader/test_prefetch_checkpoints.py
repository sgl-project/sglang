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
from unittest.mock import patch

import safetensors.torch
import torch

from sglang.srt.model_loader.weight_utils import (
    _prefetch_all_checkpoints,
    buffered_multi_thread_safetensors_weights_iterator,
    fastsafetensors_weights_iterator,
    safetensors_weights_iterator,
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

    def test_engram_files_defer_only_row_payloads(self):

        from sglang.srt.mem_cache.engram.checkpoint import SafetensorRows
        from sglang.srt.mem_cache.engram.table import EngramCheckpoint

        path = os.path.join(
            self.enterContext(tempfile.TemporaryDirectory()), "mixed.safetensors"
        )
        name = "model.layers.1.ple.ngram_embedding.shard_0.weight"
        matrix = torch.arange(88, dtype=torch.float32).reshape(11, 8)
        safetensors.torch.save_file({name: matrix, "bias": matrix[0].clone()}, path)

        for disable_mmap in (False, True):
            for iterator, options in (
                (safetensors_weights_iterator, {}),
                (
                    buffered_multi_thread_safetensors_weights_iterator,
                    {"max_workers": 2},
                ),
            ):
                with patch(
                    "sglang.srt.model_loader.weight_utils._prefetch_checkpoint_file"
                ) as prefetch_file:
                    weights = dict(
                        iterator(
                            [path],
                            disable_mmap=disable_mmap,
                            prefetch=True,
                            defer_engram=True,
                            **options,
                        )
                    )
                prefetch_file.assert_not_called()
                self.assertIsInstance(weights[name], SafetensorRows)
                torch.testing.assert_close(weights["bias"], matrix[0])
                for publish in (True, False):
                    checkpoint = EngramCheckpoint(
                        11, {"weight": (8, torch.float16)}, needs_population=publish
                    )
                    checkpoint.load("weight", weights[name], start=0)
                    assert checkpoint.rows is None
                    if publish:
                        out = torch.empty(4, 16, dtype=torch.uint8)
                        with checkpoint.open_rows() as (rows, fill):
                            self.assertIsNone(rows)
                            fill(5, out.numpy())
                        torch.testing.assert_close(
                            out.view(torch.float16), matrix[5:9].half()
                        )
                    else:
                        with patch.object(
                            SafetensorRows,
                            "copy_into",
                            side_effect=AssertionError("read payload"),
                        ):
                            with checkpoint.open_rows() as result:
                                self.assertEqual(result, (None, None))

    def test_engram_rows_reuse_bounded_read_buffer(self):
        """Whole-table requests reuse one bounded buffer for striding or conversion."""
        import weakref

        from sglang.srt.mem_cache.engram.checkpoint import engram_row_sources

        budget = 32 << 20
        width, start = 257, 3
        count = budget // (width * 4) + 7
        matrix = (
            (torch.arange((count + start) * width) % 1021)
            .reshape(count + start, width)
            .float()
        )
        name = "model.layers.1.engram.embed.weight"
        path = os.path.join(
            self.enterContext(tempfile.TemporaryDirectory()), "chunked.safetensors"
        )
        safetensors.torch.save_file({name: matrix}, path)
        with safetensors.safe_open(path, framework="pt", device="cpu") as file:
            source = engram_row_sources(path, file)[name]

        preadv, empty = os.preadv, torch.empty
        for dtype in (torch.float32, torch.float16):
            for strided in (False, True):
                with self.subTest(dtype=dtype, strided=strided):
                    backing = torch.full(
                        (count, width + 2 if strided else width), -1, dtype=dtype
                    )
                    target = backing[:, 1:-1] if strided else backing
                    reads, allocations, live = [], [], []

                    def read(fd, buffers, offset):
                        size = sum(len(buf) for buf in buffers)
                        self.assertLessEqual(size, budget)
                        reads.append(size)
                        # Exercise partial reads, including offsets inside a row.
                        return preadv(fd, [buffers[0][: (5 << 20) + 1]], offset)

                    def allocate(*args, **kwargs):
                        result = empty(*args, **kwargs)
                        size = result.numel() * result.element_size()
                        self.assertLessEqual(size, budget)
                        allocations.append(size)
                        live.append(weakref.ref(result))
                        return result

                    with (
                        open(path, "rb", buffering=0) as file,
                        patch("os.preadv", side_effect=read),
                        patch("torch.empty", side_effect=allocate),
                    ):
                        source.copy_into(file.fileno(), start, target)
                    torch.testing.assert_close(
                        target, matrix[start:].to(dtype), rtol=0, atol=0
                    )
                    self.assertGreater(len(reads), 1)
                    self.assertTrue(all(ref() is None for ref in live))
                    if strided or dtype != matrix.dtype:
                        self.assertEqual(len(allocations), 1)
                    else:
                        self.assertEqual(allocations, [])
                    if strided:
                        self.assertTrue(torch.all(backing[:, 0] == -1))
                        self.assertTrue(torch.all(backing[:, -1] == -1))

    def test_engram_rows_wide_row_and_truncated_tail(self):
        from sglang.srt.mem_cache.engram.checkpoint import SafetensorRows

        matrix = torch.arange(51, dtype=torch.float32).reshape(3, 17)
        with tempfile.TemporaryFile() as file:
            file.write(matrix.numpy().tobytes())
            file.flush()
            source = SafetensorRows("truncated", matrix.shape, matrix.dtype, 0)
            target = torch.empty(3, 17, dtype=torch.float16)
            preadv = os.preadv
            sizes = []

            def read(fd, buffers, offset):
                sizes.append(sum(len(buf) for buf in buffers))
                return preadv(fd, buffers, offset)

            with (
                patch("sglang.srt.mem_cache.engram.checkpoint._READ_CHUNK_BYTES", 16),
                patch("os.preadv", side_effect=read),
            ):
                # One row exceeds the budget: still make progress a row at a time.
                source.copy_into(file.fileno(), 0, target)
                torch.testing.assert_close(target, matrix.half(), rtol=0, atol=0)
                self.assertEqual(sizes, [68, 68, 68])
                sizes.clear()
                with patch("torch.empty", side_effect=AssertionError("empty read")):
                    source.copy_into(file.fileno(), 0, target[:0])
                self.assertEqual(sizes, [])
                file.truncate(matrix.numel() * matrix.element_size() - 1)
                with self.assertRaisesRegex(EOFError, "Short Engram row range"):
                    source.copy_into(file.fileno(), 0, target)

    @unittest.skipUnless(hasattr(os, "posix_fadvise"), "needs posix_fadvise")
    def test_engram_rows_drop_only_whole_consumed_pages(self):
        import mmap

        from sglang.srt.mem_cache.engram.table import EngramCheckpoint

        path = os.path.join(
            self.enterContext(tempfile.TemporaryDirectory()), "rows.safetensors"
        )
        name = "model.layers.1.ple.ngram_embedding.shard_0.weight"
        width = 16
        count = 6 * mmap.PAGESIZE // width + 5
        chunk = 2 * mmap.PAGESIZE // width + 3
        matrix = torch.randint(0, 255, (count, width), dtype=torch.uint8)
        safetensors.torch.save_file({name: matrix}, path)

        def source(drop):
            (rows,) = dict(
                safetensors_weights_iterator(
                    [path], drop_cache_after_load=drop, defer_engram=True
                )
            ).values()
            return rows

        def read(source):
            checkpoint = EngramCheckpoint(
                count, {"weight": (width, torch.uint8)}, needs_population=True
            )
            checkpoint.load("weight", source, start=0)
            out = torch.empty_like(matrix)
            with checkpoint.open_rows() as (_, fill):
                for start in range(0, count, chunk):
                    fill(start, out[start : start + chunk].numpy())
                # Two rows hold no whole page.
                fill(1, out[1:3].numpy())
            torch.testing.assert_close(out, matrix)

        kept, source = source(False), source(True)
        with patch("os.posix_fadvise") as advise:
            read(kept)
        advise.assert_not_called()

        # Three chunk reads, then the pages straddling them when the rows close.
        with patch(
            "os.posix_fadvise", side_effect=[None, OSError("unsupported"), None, None]
        ) as advise:
            read(source)

        def whole_pages(start, stop):
            begin = -(-(source.offset + start * width) // mmap.PAGESIZE)
            end = (source.offset + stop * width) // mmap.PAGESIZE
            return (
                begin * mmap.PAGESIZE,
                (end - begin) * mmap.PAGESIZE,
                os.POSIX_FADV_DONTNEED,
            )

        self.assertEqual(
            [call.args[1:] for call in advise.call_args_list],
            [
                *(
                    whole_pages(start, min(start + chunk, count))
                    for start in range(0, count, chunk)
                ),
                whole_pages(0, count),
            ],
        )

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


if __name__ == "__main__":
    unittest.main()
