"""CPU tests for custom all-reduce P2P cache publication and device mapping."""

import errno
import json
import multiprocessing
import os
import pickle
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import call, patch

import torch

import sglang.srt.distributed.device_communicators.custom_all_reduce_utils as caru
from sglang.srt.environ import envs
from sglang.srt.utils import cuda_vmm_utils
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=6, suite="base-a-test-cpu")

_UUIDS = [f"GPU-{i:08x}-1234-4321-9876-0123456789ab" for i in range(8)]


def _fake_probe_run(cmd, input, capture_output):
    """Stand in for CUDA IPC, keeping the actual probe's file protocol."""
    src, tgt, output = pickle.loads(input)
    # Only 2 <-> 3 has peer access. A stale all-True matrix is observable.
    results = [i == j or {i, j} == {2, 3} for i, j in zip(src, tgt)]
    Path(output).write_bytes(pickle.dumps(results))
    return subprocess.CompletedProcess(cmd, 0)


def _cache_worker(cache_dir, ready, src, tgt, expected):
    acquire = caru.filelock.FileLock.acquire

    def acquire_after_both_miss(lock, *args, **kwargs):
        # Neither worker may publish until both have missed the disk cache.
        ready.wait()
        return acquire(lock, *args, **kwargs)

    def probe(*args, **kwargs):
        with (cache_dir / "probes").open("a") as f:
            f.write("probe\n")
        return _fake_probe_run(*args, **kwargs)

    with (
        envs.SGLANG_CACHE_DIR.override(str(cache_dir)),
        patch.dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(_UUIDS)),
        patch.object(torch.cuda, "device_count", return_value=8),
        patch.object(caru.filelock.FileLock, "acquire", acquire_after_both_miss),
        patch.object(caru.subprocess, "run", side_effect=probe),
    ):
        if caru.gpu_p2p_access_check(src, tgt) is not expected:
            raise AssertionError(f"Wrong cache result for {src}->{tgt}")


class TestGpuP2pAccessCache(CustomTestCase):
    def setUp(self):
        self.cache_dir = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(envs.SGLANG_CACHE_DIR.override(str(self.cache_dir)))
        self.enterContext(patch.dict(os.environ))
        os.environ.pop("CUDA_VISIBLE_DEVICES", None)
        self.device_count = self.enterContext(
            patch.object(torch.cuda, "device_count", return_value=2)
        )
        self.cache_path = self.cache_dir / "gpu_p2p_access_cache_for_0,1.json"
        self.addCleanup(caru._get_p2p_cache.cache_clear)

    def test_generates_cache_without_local_rank_zero(self):
        """A DP replica without local rank zero can populate the cache."""
        self.device_count.return_value = 4
        with (
            patch.object(caru.dist, "is_initialized", return_value=True),
            patch(
                "sglang.srt.distributed.parallel_state.get_world_group",
                return_value=SimpleNamespace(local_rank=2, barrier=lambda: None),
            ),
            patch.object(caru.subprocess, "run", side_effect=_fake_probe_run) as probe,
        ):
            self.assertTrue(caru.gpu_p2p_access_check(2, 3))
            self.assertFalse(caru.gpu_p2p_access_check(0, 1))
            self.assertEqual(probe.call_count, 1)

        path = self.cache_dir / "gpu_p2p_access_cache_for_0,1,2,3.json"
        self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o644)
        data = json.loads(path.read_text())
        self.assertTrue(data["2->3"])
        self.assertFalse(data["0->1"])

    def test_concurrent_processes_probe_once_and_publish_atomically(self):
        """Two ranks with the same eight UUIDs must lock and read the same path."""
        ctx = multiprocessing.get_context("spawn")
        ready = ctx.Barrier(2, timeout=30)
        workers = [
            ctx.Process(target=_cache_worker, args=(self.cache_dir, ready, *case))
            for case in [(0, 1, False), (2, 3, True)]
        ]
        try:
            for worker in workers:
                worker.start()
            for worker in workers:
                worker.join(timeout=45)
                self.assertEqual(worker.exitcode, 0)
        finally:
            for worker in workers:
                if worker.is_alive():
                    worker.kill()
                    worker.join()

        self.assertEqual((self.cache_dir / "probes").read_text(), "probe\n")
        (cache,) = self.cache_dir.glob("*.json")
        self.assertLess(len(os.fsencode(cache.name + ".lock")), 255)
        self.assertEqual(len(json.loads(cache.read_text())), 8 * 8)
        self.assertFalse(list(self.cache_dir.glob("*.tmp")))

    def test_eight_uuids_preserve_order_and_reuse_disk_cache(self):
        self.device_count.return_value = 8
        with patch.object(caru.subprocess, "run", side_effect=_fake_probe_run) as probe:
            for order in (_UUIDS, reversed(_UUIDS), _UUIDS):
                os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(order)
                self.assertTrue(caru.gpu_p2p_access_check(2, 3))
            self.assertEqual(probe.call_count, 2)
        files = list(self.cache_dir.glob("*.json"))
        self.assertEqual(len(files), 2)
        for path in files:
            self.assertLess(len(os.fsencode(path.name + ".lock")), 255)

    def test_corrupt_and_stale_cache_files_are_regenerated(self):
        """An oversized matrix can have every expected pair but the wrong topology."""
        oversized = {f"{i}->{j}": True for i in range(4) for j in range(4)}
        for invalid in (
            b"{truncated",
            b"\xff\xfe\xfd",
            b"[]",
            b'{"0->0":true}',
            json.dumps(oversized).encode(),
            b'{"0->0":true,"0->1":true,"1->0":false,"2->2":true}',
            b'{"0->0":true,"0->1":true,"1->0":false,"1->1":1}',
        ):
            with (
                self.subTest(invalid=invalid),
                patch.object(caru.subprocess, "run", side_effect=_fake_probe_run),
            ):
                caru._get_p2p_cache.cache_clear()
                self.cache_path.write_bytes(invalid)
                self.assertFalse(caru.gpu_p2p_access_check(0, 1))
                self.assertEqual(
                    json.loads(self.cache_path.read_text()),
                    {"0->0": True, "0->1": False, "1->0": False, "1->1": True},
                )

    def test_bounds_before_probe_and_after_visible_count_changes(self):
        os.environ["CUDA_VISIBLE_DEVICES"] = "0,1,2,3"
        with patch.object(caru.subprocess, "run", side_effect=_fake_probe_run) as probe:
            for pair in [(-1, 0), (0, -1), (0, 2), (2, 0)]:
                self.assertFalse(caru.gpu_p2p_access_check(*pair))
            probe.assert_not_called()
            self.device_count.return_value = 4
            self.assertTrue(caru.gpu_p2p_access_check(2, 3))
            self.device_count.return_value = 2
            self.assertFalse(caru.gpu_p2p_access_check(2, 3))
            self.assertTrue(caru.gpu_p2p_access_check(1, 1))
            self.assertEqual(probe.call_count, 2)

    def test_unsupported_lock_and_read_only_cache(self):
        for error in (errno.ENOSYS, errno.ENOTSUP, errno.EOPNOTSUPP, errno.EROFS):
            with (
                self.subTest(error=error),
                patch.object(
                    caru.filelock.FileLock,
                    "acquire",
                    side_effect=OSError(error, "unavailable"),
                ),
                patch.object(
                    caru.subprocess, "run", side_effect=_fake_probe_run
                ) as probe,
            ):
                caru._get_p2p_cache.cache_clear()
                self.cache_path.unlink(missing_ok=True)
                self.assertFalse(caru.gpu_p2p_access_check(0, 1))
                self.assertTrue(caru.gpu_p2p_access_check(1, 1))
                self.assertEqual(probe.call_count, 1)
                self.assertEqual(self.cache_path.exists(), error != errno.EROFS)

    def test_unexpected_lock_failure_does_not_publish_unlocked(self):
        for error in (errno.EIO, errno.EMFILE, errno.EACCES):
            with (
                self.subTest(error=error),
                patch.object(
                    caru.filelock.FileLock,
                    "acquire",
                    side_effect=OSError(error, "failed"),
                ),
                patch.object(
                    caru.subprocess, "run", side_effect=_fake_probe_run
                ) as probe,
            ):
                with self.assertRaises(OSError) as exc:
                    caru.gpu_p2p_access_check(0, 1)
                if error == errno.EACCES:
                    self.assertIn("SGLANG_CACHE_DIR", str(exc.exception))
                else:
                    self.assertEqual(exc.exception.errno, error)
                probe.assert_not_called()
                self.assertFalse(self.cache_path.exists())

    def test_atomic_write_json_cleans_up_temp_file_on_error(self):
        self.cache_path.write_text('{"0->0": true}')
        with patch.object(os, "replace", side_effect=OSError("disk full")):
            with self.assertRaises(OSError):
                caru._atomic_write_json(str(self.cache_path), {"0->0": False})
        self.assertFalse(list(self.cache_dir.glob("*.tmp")))
        self.assertEqual(json.loads(self.cache_path.read_text()), {"0->0": True})

    def test_probe_failure_leaves_no_partial_cache_or_tmp_files(self):
        def incomplete_probe(cmd, input, capture_output):
            _, _, output = pickle.loads(input)
            Path(output).write_bytes(pickle.dumps([True]))
            return subprocess.CompletedProcess(cmd, 0)

        with patch.object(caru.subprocess, "run") as probe:
            probe.return_value = subprocess.CompletedProcess(
                [], 1, stderr=b"probe failed"
            )
            with self.assertRaisesRegex(RuntimeError, "probe failed"):
                caru.gpu_p2p_access_check(0, 1)
            probe.side_effect = incomplete_probe
            with self.assertRaises(ValueError):
                caru.gpu_p2p_access_check(0, 1)
        self.assertFalse(self.cache_path.exists())
        self.assertFalse(list(self.cache_dir.glob("*.tmp")))


class TestCanP2pAndDeviceIds(CustomTestCase):
    def setUp(self):
        self.enterContext(patch.object(torch.cuda, "device_count", return_value=4))
        self.enterContext(envs.SGLANG_SKIP_P2P_CHECK.override(False))

    def test_can_p2p_checks_actual_device_ids_and_both_directions(self):
        with patch.object(
            caru, "gpu_p2p_access_check", side_effect=[True, False]
        ) as check:
            self.assertFalse(caru.can_p2p(rank=0, world_size=2, device_ids=[2, 3]))
            self.assertEqual(check.call_args_list, [call(2, 3), call(3, 2)])

    def test_can_p2p_rejects_invalid_ids_before_driver_or_probe(self):
        for skip in (False, True):
            with (
                self.subTest(skip=skip),
                envs.SGLANG_SKIP_P2P_CHECK.override(skip),
                patch.object(caru, "gpu_p2p_access_check", return_value=True) as probe,
                patch.object(
                    torch.cuda, "can_device_access_peer", return_value=True
                ) as driver,
            ):
                for ids in ([0, 0], [0], [-1, 1], [0, 4], [4, 0]):
                    self.assertFalse(caru.can_p2p(0, 2, device_ids=ids))
                self.assertFalse(caru.can_p2p(2, 2))
                probe.assert_not_called()
                driver.assert_not_called()

    def test_skip_p2p_check_checks_every_peer_not_only_first(self):
        """A successful first peer must not hide a later failure."""
        for ids in (None, [0, 1, 2, 3]):
            with (
                self.subTest(ids=ids),
                envs.SGLANG_SKIP_P2P_CHECK.override(True),
                patch.object(
                    torch.cuda, "can_device_access_peer", side_effect=[True, False]
                ) as driver,
            ):
                self.assertFalse(caru.can_p2p(rank=0, world_size=4, device_ids=ids))
                self.assertEqual(driver.call_args_list, [call(0, 1), call(0, 2)])

    def test_gather_uuid_and_unindexed_device(self):
        """Gather the current GPU's NVML index and ordinal, even for bare cuda."""

        def gather(outputs, tensor, group):
            outputs[0].copy_(tensor)
            outputs[1].copy_(torch.tensor([6, 0]))

        group = object()
        with (
            patch.dict(os.environ, CUDA_VISIBLE_DEVICES=f"{_UUIDS[6]},{_UUIDS[4]}"),
            patch.object(cuda_vmm_utils, "pynvml") as nvml,
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(torch.cuda, "current_device", return_value=1),
            patch.object(caru.dist, "get_world_size", return_value=2),
            patch.object(caru.dist, "all_gather", side_effect=gather),
        ):
            nvml.nvmlDeviceGetHandleByUUID.side_effect = _UUIDS.index
            nvml.nvmlDeviceGetIndex.side_effect = int
            self.assertEqual(
                caru.gather_device_ids(group, torch.device("cuda")), ([4, 6], [1, 0])
            )
            self.assertEqual(
                caru.gather_physical_device_ids(group, torch.device("cuda:1")), [4, 6]
            )
            with patch.object(torch.cuda, "is_available", return_value=False):
                self.assertEqual(
                    caru.gather_device_ids(group, torch.device("cuda")),
                    ([6, 6], [0, 0]),
                )

    def _custom_ar(
        self, visible, local, peer, *, rank=0, peer_ok=True, peer_nvlink=True
    ):
        """Run one side of a two-rank group with a remote (physical, local) pair."""
        cpu_group = object()

        def gather(outputs, tensor, group):
            outputs[rank].copy_(tensor)
            outputs[1 - rank].copy_(torch.tensor(peer))

        def agree(tensor, op, group):
            self.assertIs(group, cpu_group)
            self.assertEqual(op, torch.distributed.ReduceOp.MIN)
            tensor[0] &= int(peer_nvlink)
            tensor[1] &= int(peer_ok)

        with (
            patch.dict(os.environ, CUDA_VISIBLE_DEVICES=visible),
            patch.object(
                torch.cuda, "device_count", return_value=len(visible.split(","))
            ),
            patch.object(caru, "_is_hip", False),
            patch.object(caru.dist, "get_backend", return_value="gloo"),
            patch.object(caru.dist, "get_rank", return_value=rank),
            patch.object(caru.dist, "get_world_size", return_value=2),
            patch.object(caru.dist, "all_gather", side_effect=gather),
            patch.object(caru.dist, "all_reduce", side_effect=agree) as reduce,
            patch.object(caru, "in_the_same_node_as", return_value=[True, True]),
            patch.object(caru, "is_full_nvlink", return_value=True),
        ):
            result = caru.can_use_custom_all_reduce_with_nvlink(
                cpu_group, torch.device("cuda", local), [2, 4, 8], "CustomAllReduceV2"
            )
            # An early return on a local failure would strand the other rank.
            self.assertEqual(reduce.call_count, 1)
            return result

    def test_reordered_visibility_maps_each_peer_before_driver_and_probe(self):
        # Ranks use physical GPUs 7 and 5. Each sees the other at a different
        # ordinal from the one the other rank reported.
        for skip in (False, True):
            with (
                self.subTest(skip=skip),
                envs.SGLANG_SKIP_P2P_CHECK.override(skip),
                patch.object(caru, "gpu_p2p_access_check", return_value=True) as probe,
                patch.object(
                    torch.cuda, "can_device_access_peer", return_value=True
                ) as driver,
            ):
                self.assertTrue(self._custom_ar("1,5,7", 2, (5, 0)))
                self.assertTrue(self._custom_ar("5,7,1", 0, (7, 2), rank=1))
                check = driver if skip else probe
                self.assertEqual(
                    check.call_args_list,
                    [call(2, 1), call(1, 2), call(1, 0), call(0, 1)],
                )
                (probe if skip else driver).assert_not_called()

    def test_uuid_peers_with_same_local_ordinal_are_distinct(self):
        with (
            patch.object(cuda_vmm_utils, "pynvml") as nvml,
            envs.SGLANG_SKIP_P2P_CHECK.override(True),
            patch.object(
                torch.cuda, "can_device_access_peer", return_value=True
            ) as driver,
        ):
            nvml.nvmlDeviceGetHandleByUUID.side_effect = _UUIDS.index
            nvml.nvmlDeviceGetIndex.side_effect = int
            self.assertTrue(self._custom_ar(f"{_UUIDS[6]},{_UUIDS[4]}", 0, (4, 0)))
            self.assertEqual(driver.call_args_list, [call(0, 1), call(1, 0)])

    def test_disjoint_visibility_disables_custom_ar_on_both_ranks(self):
        for skip in (False, True):
            with (
                self.subTest(skip=skip),
                envs.SGLANG_SKIP_P2P_CHECK.override(skip),
                patch.object(caru, "gpu_p2p_access_check", return_value=True) as probe,
                patch.object(
                    torch.cuda, "can_device_access_peer", return_value=True
                ) as driver,
            ):
                self.assertIsNone(self._custom_ar("2,3", 0, (5, 1)))
                self.assertIsNone(self._custom_ar("4,5", 1, (2, 0), rank=1))
                self.assertIsNone(self._custom_ar("2,3", 0, (2, 1)))
                probe.assert_not_called()
                driver.assert_not_called()

    def test_asymmetric_visibility_respects_remote_failure(self):
        with patch.object(caru, "gpu_p2p_access_check", return_value=True):
            self.assertIsNone(self._custom_ar("2,3", 0, (3, 0), peer_ok=False))
            # A two-GPU PCIe group may still use v1, but cannot select v2.
            self.assertIs(self._custom_ar("2,3", 0, (3, 0), peer_nvlink=False), False)

    def test_missing_nvlink_still_participates_in_group_decision(self):
        with (
            patch.object(caru, "_is_hip", False),
            patch.object(caru.dist, "get_backend", return_value="gloo"),
            patch.object(caru.dist, "get_rank", return_value=0),
            patch.object(caru.dist, "get_world_size", return_value=4),
            patch.object(caru.dist, "all_reduce") as reduce,
            patch.object(caru, "in_the_same_node_as", return_value=[True] * 4),
            patch.object(
                caru, "gather_device_ids", return_value=([0, 1, 2, 3], [0, 1, 2, 3])
            ),
            patch.object(caru, "is_full_nvlink", return_value=False),
            patch.object(caru, "gpu_p2p_access_check") as probe,
        ):
            self.assertIsNone(
                caru.can_use_custom_all_reduce_with_nvlink(
                    object(), torch.device("cuda:0"), [2, 4, 8], "CustomAllReduceV2"
                )
            )
            probe.assert_not_called()
            self.assertEqual(reduce.call_count, 1)

    def test_single_visible_device_never_sends_group_ranks_to_cuda(self):
        for flag in (False, True):
            with (
                self.subTest(flag=flag),
                envs.SGLANG_ONE_VISIBLE_DEVICE_PER_PROCESS.override(flag),
                envs.SGLANG_SKIP_P2P_CHECK.override(True),
                patch.object(
                    torch.cuda, "can_device_access_peer", return_value=True
                ) as driver,
                patch.object(caru, "gpu_p2p_access_check", return_value=True) as probe,
            ):
                self.assertIsNone(self._custom_ar("5", 0, (2, 0), rank=1))
                self.assertIsNone(self._custom_ar("2", 0, (5, 0)))
                driver.assert_not_called()
                probe.assert_not_called()

    def test_single_visible_device_allows_only_the_default_bypass(self):
        for flag in (False, True):
            with (
                self.subTest(flag=flag),
                envs.SGLANG_ONE_VISIBLE_DEVICE_PER_PROCESS.override(flag),
                patch.object(caru.subprocess, "run") as probe,
            ):
                self.assertIsNone(self._custom_ar("2", 0, (5, 0)))
                probe.assert_not_called()
                with patch.object(caru, "gpu_p2p_access_check", return_value=True):
                    self.assertTrue(self._custom_ar("2", 0, (5, 0)))


if __name__ == "__main__":
    unittest.main()
