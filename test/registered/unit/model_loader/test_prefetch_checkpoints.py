"""
Unit tests for coordinated checkpoint prefetch.

Verifies that weights loaded with prefetch enabled are bit-identical
to weights loaded without prefetch.
"""

import argparse
import os
import tempfile
import threading
import time
import unittest
from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import safetensors.torch
import torch

from sglang.srt.environ import envs
from sglang.srt.model_loader.loader import _checkpoint_tensor_readers
from sglang.srt.model_loader.weight_utils import (
    _LUSTRE_SUPER_MAGIC,
    _prefetch_all_checkpoints,
    _PrefetchPacer,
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

    @patch("torch.distributed.is_initialized", return_value=True)
    def test_rank_reads_only_its_experts(self, _):
        class FakeMoE(torch.nn.Module):
            layer_id = 1
            moe_ep_size = 2
            moe_ep_rank = _expert_storage_rank = 0
            _num_global_routed, _num_local_routed = 4, 2

            def loads_checkpoint_expert(self, expert_id):
                return expert_id < 2  # Experts 0 and 1 are local.

        model = torch.nn.ModuleDict(
            {"layers": torch.nn.ModuleList([torch.nn.Module(), FakeMoE()])}
        )
        group = SimpleNamespace(rank=0, ranks=[0], local_size=1, cpu_group=None)
        expert = "layers.1.experts.{}.{}"
        tensors = {
            "layers.1.attn.weight": torch.randn(4096),
            "layers.1.experts.w13_weight": torch.randn(4, 64),  # stacked: every rank
            expert.format(1, "weight"): torch.randn(4096),
            expert.format(3, "weight"): torch.randn(4096),
            expert.format(4, "weight"): torch.randn(4096),  # not routed: every rank
            expert.format(3, "input_scale"): torch.tensor(0.5),  # scalar: every rank
            expert.format(3, "weight_scale_inv"): torch.randn(1024),  # block scales
        }
        selects = []
        with (
            tempfile.TemporaryDirectory() as tmpdir,
            patch("sglang.srt.layers.moe.fused_moe_triton.layer.FusedMoE", FakeMoE),
            patch("threading.Thread", _InlineThread),
            patch("concurrent.futures.ThreadPoolExecutor", _InlineExecutor),
            patch("psutil.virtual_memory", return_value=SimpleNamespace(available=0)),
            patch("torch.distributed.get_rank", return_value=0),
            patch("torch.distributed.all_reduce"),
            get_parallel().override(
                world_group=group, moe_tp_group=group, moe_ep_group=group
            ),
        ):
            path = os.path.join(tmpdir, "model.safetensors")
            safetensors.torch.save_file(tensors, path)
            readers = _checkpoint_tensor_readers(model)
            with patch(
                "sglang.srt.model_loader.weight_utils._prefetch_checkpoint_file",
                side_effect=lambda path, cancel_event, select: selects.append(select),
            ):
                _prefetch_all_checkpoints([path], readers=readers)
            loaded = dict(safetensors_weights_iterator([path], readers=readers))
            # Two MoE modules in one layer (e.g. text and vision experts): no skip.
            model.layers[1] = torch.nn.ModuleDict({"t": FakeMoE(), "v": FakeMoE()})
            self.assertIsNone(_checkpoint_tensor_readers(model))

        read = set(tensors) - {
            expert.format(3, n) for n in ("weight", "weight_scale_inv")
        }
        self.assertEqual(
            {k for k, v in tensors.items() if selects[0](k, v.nbytes)}, read
        )
        self.assertEqual(set(loaded), read)
        for name in read:
            torch.testing.assert_close(loaded[name], tensors[name])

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

            def close(self):
                events.append("buffer_close")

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
        self.assertEqual(events, ["buffer_close", "close", "drop:model.safetensors"])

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

            def close(self):
                pass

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


_WU = "sglang.srt.model_loader.weight_utils"


def _wait_until(condition, timeout=5.0):
    deadline = time.monotonic() + timeout
    while not condition():
        if time.monotonic() > deadline:
            return False
        time.sleep(0.01)
    return True


class TestPrefetchPacing(CustomTestCase):
    """Paced prefetch keeps each rank's prefetch a fixed window ahead of its
    loader on Lustre, and leaves other filesystems unpaced."""

    def _pacer(self, sizes, window_bytes, min_files=1):
        files = [f"model-{i:05d}.safetensors" for i in range(len(sizes))]
        return files, _PrefetchPacer(files, sizes, window_bytes, min_files)

    def test_files_beyond_the_window_wait_for_the_loader(self):
        files, pacer = self._pacer([10] * 4, window_bytes=20)
        self.assertTrue(pacer._allowed(1))  # Files 0-1 are 20 bytes.
        self.assertFalse(pacer._allowed(2))
        pacer.advance(files[1])
        self.assertTrue(pacer._allowed(2))
        self.assertFalse(pacer._allowed(3))

    def test_a_file_per_prefetch_thread_is_always_allowed(self):
        files, pacer = self._pacer([100] * 5, window_bytes=10, min_files=2)
        self.assertTrue(pacer._allowed(1))
        self.assertFalse(pacer._allowed(2))
        pacer.advance(files[2])
        self.assertTrue(pacer._allowed(3))
        self.assertFalse(pacer._allowed(4))

    def test_files_the_loader_passed_are_not_prefetched(self):
        files, pacer = self._pacer([10] * 4, window_bytes=40)
        pacer.advance(files[2])
        self.assertFalse(pacer.wait(files[1], threading.Event()))
        self.assertTrue(pacer.wait(files[2], threading.Event()))
        self.assertTrue(pacer.wait(files[3], threading.Event()))

    def test_waiting_threads_are_released_when_loading_ends(self):
        files, pacer = self._pacer([10] * 4, window_bytes=10)
        results = []
        thread = threading.Thread(
            target=lambda: results.append(pacer.wait(files[3], threading.Event()))
        )
        thread.start()
        time.sleep(0.05)
        self.assertEqual(results, [])
        pacer.finish()
        thread.join(timeout=5)
        self.assertEqual(results, [False])  # Not read after loading ended.

    @patch("torch.distributed.is_initialized", return_value=False)
    def test_prefetch_follows_the_loader_and_stops_with_it(self, _):
        with tempfile.TemporaryDirectory() as tmpdir:
            paths = []
            for i in range(6):
                paths.append(os.path.join(tmpdir, f"model-{i:05d}.safetensors"))
                with open(paths[-1], "wb") as f:
                    f.write(b"\0" * 1000)
            for stop in (
                lambda handle: handle.stop(timeout=5),
                lambda handle: (handle.cancel(), handle.wait(timeout=5)),
            ):
                read = []
                with (
                    patch(f"{_WU}._statfs_type", return_value=_LUSTRE_SUPER_MAGIC),
                    envs.SGLANG_PREFETCH_PACE_LEAD_GB.override(3000 / (1 << 30)),
                    patch(
                        f"{_WU}._prefetch_checkpoint_file",
                        side_effect=lambda path, cancel_event: read.append(path),
                    ),
                ):
                    handle = _prefetch_all_checkpoints(paths, num_threads=2, pace=True)
                    # Release waiting prefetch threads even if an assertion fails.
                    self.addCleanup(handle.cancel)
                    # Two threads read concurrently, so compare without order.
                    self.assertTrue(_wait_until(lambda: len(read) == 3))
                    time.sleep(0.05)
                    self.assertEqual(sorted(read), paths[:3])  # 3000 bytes ahead.
                    handle.advance(paths[2])
                    self.assertTrue(_wait_until(lambda: len(read) == 5))
                    self.assertEqual(sorted(read), paths[:5])
                    stop(handle)

                self.assertTrue(handle.done)
                self.assertEqual(sorted(read), paths[:5])

    @patch("torch.distributed.is_initialized", return_value=False)
    def test_pacing_follows_an_unsorted_loader_order(self, _):
        # SGLANG_SORT_WEIGHT_FILES=-1 keeps glob order, and k>0 staggers the
        # files by TP rank: the loader then reads them out of sorted order.
        with tempfile.TemporaryDirectory() as tmpdir:
            paths = []
            for i in range(6):
                paths.append(os.path.join(tmpdir, f"model-{i:05d}.safetensors"))
                with open(paths[-1], "wb") as f:
                    f.write(b"\0" * 1000)
            order = [paths[i] for i in (4, 1, 5, 0, 3, 2)]
            read = []
            with (
                patch(f"{_WU}._statfs_type", return_value=_LUSTRE_SUPER_MAGIC),
                envs.SGLANG_PREFETCH_PACE_LEAD_GB.override(2000 / (1 << 30)),
                patch(
                    f"{_WU}._prefetch_checkpoint_file",
                    side_effect=lambda path, cancel_event: read.append(path),
                ),
            ):
                handle = _prefetch_all_checkpoints(
                    paths, num_threads=1, pace=True, loader_files=order
                )
                self.addCleanup(handle.cancel)
                self.assertTrue(_wait_until(lambda: len(read) == 2))
                time.sleep(0.05)
                self.assertEqual(read, order[:2])  # 2000 bytes ahead.
                handle.advance(order[1])
                self.assertTrue(_wait_until(lambda: len(read) == 3))
                handle.advance(order[3])
                self.assertTrue(_wait_until(lambda: len(read) == 5))
                time.sleep(0.05)
                self.assertEqual(read, order[:5])
                handle.advance(order[5])
                self.assertTrue(_wait_until(lambda: len(read) == 6))
                handle.stop(timeout=5)
            self.assertEqual(read, order)  # Every file, in the loader's order.

    @patch("torch.distributed.is_initialized", return_value=False)
    def test_paced_on_lustre_unless_disabled(self, _):
        def pacer(fs_type):
            with (
                tempfile.NamedTemporaryFile() as f,
                patch(f"{_WU}._statfs_type", return_value=fs_type),
                patch(f"{_WU}._prefetch_checkpoint_file"),
            ):
                handle = _prefetch_all_checkpoints([f.name], num_threads=3, pace=True)
                handle.stop(timeout=5)
            return handle._pacer

        paced = pacer(_LUSTRE_SUPER_MAGIC)
        self.assertEqual((paced.window_bytes, paced.min_files), (64 << 30, 3))
        self.assertIsNone(pacer(0xEF53))  # ext4
        with envs.SGLANG_PREFETCH_PACE_LEAD_GB.override(0):
            self.assertIsNone(pacer(_LUSTRE_SUPER_MAGIC))

    @patch("torch.distributed.is_initialized", return_value=False)
    def test_iterators_report_each_file_and_release_prefetch(self, _):
        with tempfile.TemporaryDirectory() as tmpdir:
            paths = []
            for i in range(3):
                paths.append(os.path.join(tmpdir, f"model-{i:05d}.safetensors"))
                safetensors.torch.save_file({f"w{i}": torch.zeros(4)}, paths[-1])
            for iterator, kwargs in (
                (safetensors_weights_iterator, {}),
                (
                    buffered_multi_thread_safetensors_weights_iterator,
                    {"max_workers": 2},
                ),
            ):
                handle = MagicMock()
                with patch(f"{_WU}._prefetch_all_checkpoints", return_value=handle):
                    list(iterator(paths, prefetch=True, **kwargs))
                self.assertEqual(
                    [c.args[0] for c in handle.advance.call_args_list], paths
                )
                handle.stop.assert_called_once()

                handle = MagicMock()
                with patch(f"{_WU}._prefetch_all_checkpoints", return_value=handle):
                    weights = iterator(paths, prefetch=True, **kwargs)
                    next(weights)
                    weights.close()  # The caller stops early.
                handle.cancel.assert_called_once()


class TestAutoPrefetch(CustomTestCase):
    _MOUNTS = [("/data/local", "ext4"), ("/data", "lustre"), ("/", "ext4")]

    def _patch_env(self, total_bytes, avail_bytes):
        return (
            patch(
                "sglang.srt.utils.weight_page_cache_prefetch._mount_table",
                return_value=self._MOUNTS,
            ),
            patch("os.path.getsize", return_value=total_bytes),
            patch(
                "sglang.srt.mem_cache.host_memory.host_memory_headroom_bytes",
                return_value=avail_bytes,
            ),
        )

    def test_auto_enables_only_on_shared_fs_fitting_headroom(self):
        p_mounts, p_size, p_mem = self._patch_env(10 * 1024**3, 100 * 1024**3)
        with p_mounts, p_size, p_mem:
            self.assertTrue(
                should_auto_prefetch_checkpoints(["/data/model/f.safetensors"])
            )
            self.assertFalse(
                should_auto_prefetch_checkpoints(["/data/local/model/f.safetensors"])
            )

        p_mounts, p_size, p_mem = self._patch_env(95 * 1024**3, 100 * 1024**3)
        with p_mounts, p_size, p_mem:
            self.assertFalse(
                should_auto_prefetch_checkpoints(["/data/model/f.safetensors"])
            )

    def test_cli_flag_supports_unset_enable_and_disable(self):
        from sglang.srt.server_args import ServerArgs

        parser = argparse.ArgumentParser()
        ServerArgs.add_cli_args(parser)
        base = ["--model-path", "dummy"]
        self.assertIsNone(parser.parse_args(base).weight_loader_prefetch_checkpoints)
        self.assertTrue(
            parser.parse_args(
                base + ["--weight-loader-prefetch-checkpoints"]
            ).weight_loader_prefetch_checkpoints
        )
        self.assertFalse(
            parser.parse_args(
                base + ["--no-weight-loader-prefetch-checkpoints"]
            ).weight_loader_prefetch_checkpoints
        )


if __name__ == "__main__":
    unittest.main()
