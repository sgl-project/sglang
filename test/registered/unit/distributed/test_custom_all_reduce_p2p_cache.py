"""Unit tests for P2P access cache locking/atomicity and device-index checks."""

import errno
import json
import os
import pickle
import stat
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

import sglang.srt.distributed.device_communicators.custom_all_reduce_utils as caru
from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=20, suite="base-a-test-cpu")


def _fake_probe_run(results_map, call_counter=None, delay_s=0.0):
    """Fake subprocess.run for gpu_p2p_access_check's batched P2P probe."""

    def _run(cmd, input, capture_output):
        del cmd, capture_output
        if call_counter is not None:
            with call_counter["lock"]:
                call_counter["count"] += 1
        if delay_s > 0:
            time.sleep(delay_s)
        batch_src, batch_tgt, output_file = pickle.loads(input)
        out = [results_map[(s, t)] for s, t in zip(batch_src, batch_tgt)]
        with open(output_file, "wb") as f:
            pickle.dump(out, f)
        return SimpleNamespace(
            returncode=0,
            stderr=b"",
            check_returncode=lambda: None,
        )

    return _run


_MP_WORKER_SCRIPT = """
import os, pickle, sys, time
from types import SimpleNamespace
from unittest.mock import patch
import torch
import sglang.srt.distributed.device_communicators.custom_all_reduce_utils as mod
from sglang.srt.environ import envs as child_envs

cache_dir, counter_file, ready_file, go_file = sys.argv[1:5]
src, tgt = int(sys.argv[5]), int(sys.argv[6])
mod._gpu_p2p_access_cache = None

def _fake_run(cmd, input, capture_output):
    del cmd, capture_output
    with open(counter_file, "a") as cf:
        cf.write("1\\n")
    time.sleep(0.25)
    batch_src, batch_tgt, output_file = pickle.loads(input)
    with open(output_file, "wb") as f:
        pickle.dump([True] * len(batch_src), f)
    return SimpleNamespace(returncode=0, stderr=b"", check_returncode=lambda: None)

with open(ready_file, "w") as rf:
    rf.write("ready")
deadline = time.monotonic() + 20.0
while not os.path.exists(go_file):
    if time.monotonic() > deadline:
        raise TimeoutError("timed out waiting for start barrier")
    time.sleep(0.01)

with (
    child_envs.SGLANG_CACHE_DIR.override(cache_dir),
    patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": ""}, clear=False),
    patch.object(torch.cuda, "device_count", return_value=4),
    patch.object(mod.subprocess, "run", side_effect=_fake_run),
):
    assert mod.gpu_p2p_access_check(src, tgt) is True
"""


class TestGpuP2pAccessCache(CustomTestCase):
    def setUp(self):
        self._orig_cache = caru._gpu_p2p_access_cache
        caru._gpu_p2p_access_cache = None
        self.addCleanup(setattr, caru, "_gpu_p2p_access_cache", self._orig_cache)

    def test_generates_cache_without_local_rank_zero(self):
        """A group with no local_rank == 0 (e.g. DP replica >= 1) populates cache."""
        results = {
            (i, j): (i == j or (i >= 2 and j >= 2)) for i in range(4) for j in range(4)
        }
        counter = {"count": 0, "lock": threading.Lock()}
        with (
            tempfile.TemporaryDirectory() as cache_dir,
            envs.SGLANG_CACHE_DIR.override(cache_dir),
            patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": ""}, clear=False),
            patch.object(torch.cuda, "device_count", return_value=4),
            patch.object(caru.dist, "is_initialized", return_value=True),
            patch(
                "sglang.srt.distributed.parallel_state.get_world_group",
                return_value=SimpleNamespace(local_rank=2, barrier=lambda: None),
            ),
            patch.object(
                caru.subprocess,
                "run",
                side_effect=_fake_probe_run(results, counter),
            ),
        ):
            self.assertTrue(caru.gpu_p2p_access_check(2, 3))
            self.assertFalse(caru.gpu_p2p_access_check(0, 1))
            self.assertEqual(counter["count"], 1)

            cache_path = os.path.join(
                cache_dir, "gpu_p2p_access_cache_for_0,1,2,3.json"
            )
            self.assertTrue(os.path.exists(cache_path))
            self.assertEqual(stat.S_IMODE(os.stat(cache_path).st_mode), 0o644)
            with open(cache_path) as f:
                data = json.load(f)
            self.assertTrue(data["2->3"])
            self.assertFalse(data["0->1"])

    def test_concurrent_processes_probe_once_and_publish_atomically(self):
        """Separate processes racing on a fresh cache dir serialize via FileLock."""
        with tempfile.TemporaryDirectory() as cache_dir:
            counter_file = os.path.join(cache_dir, "probe_calls.txt")
            go_file = os.path.join(cache_dir, "go")
            pairs = ((0, 1), (2, 3))
            ready_files = [
                os.path.join(cache_dir, f"ready_{i}") for i in range(len(pairs))
            ]
            procs = [
                subprocess.Popen(
                    [
                        sys.executable,
                        "-c",
                        _MP_WORKER_SCRIPT,
                        cache_dir,
                        counter_file,
                        ready_files[i],
                        go_file,
                        str(src),
                        str(tgt),
                    ],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.PIPE,
                    text=True,
                )
                for i, (src, tgt) in enumerate(pairs)
            ]
            try:
                deadline = time.monotonic() + 20.0
                while not all(os.path.exists(rf) for rf in ready_files):
                    if any(p.poll() is not None for p in procs):
                        break
                    if time.monotonic() > deadline:
                        self.fail("Workers did not reach start barrier in time")
                    time.sleep(0.02)
                with open(go_file, "w") as gf:
                    gf.write("go")
                for p in procs:
                    out, err = p.communicate(timeout=30)
                    self.assertEqual(p.returncode, 0, msg=f"stdout={out}\nstderr={err}")
            finally:
                for p in procs:
                    if p.poll() is None:
                        p.kill()
                        p.wait()

            with open(counter_file) as cf:
                self.assertEqual(len(cf.readlines()), 1)

    def test_corrupt_and_stale_cache_files_are_regenerated(self):
        results = {(i, j): True for i in range(4) for j in range(4)}
        counter = {"count": 0, "lock": threading.Lock()}
        with (
            tempfile.TemporaryDirectory() as cache_dir,
            envs.SGLANG_CACHE_DIR.override(cache_dir),
            patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": ""}, clear=False),
            patch.object(torch.cuda, "device_count", return_value=4),
            patch.object(
                caru.subprocess,
                "run",
                side_effect=_fake_probe_run(results, counter),
            ),
        ):
            cache_path = os.path.join(
                cache_dir, "gpu_p2p_access_cache_for_0,1,2,3.json"
            )

            # 1) Truncated JSON is regenerated cleanly.
            with open(cache_path, "w") as f:
                f.write("{truncated")
            self.assertTrue(caru.gpu_p2p_access_check(0, 1))
            self.assertEqual(counter["count"], 1)

            # 2) Valid JSON missing higher device pairs (wrong shape) is regenerated.
            caru._gpu_p2p_access_cache = None
            with open(cache_path, "w") as f:
                json.dump({"0->0": True, "0->1": True, "1->0": True, "1->1": True}, f)
            self.assertTrue(caru.gpu_p2p_access_check(2, 3))
            self.assertEqual(counter["count"], 2)
            with open(cache_path) as f:
                self.assertTrue(json.load(f)["2->3"])

            # 3) Non-UTF-8 corrupt bytes are also regenerated cleanly.
            caru._gpu_p2p_access_cache = None
            with open(cache_path, "wb") as f:
                f.write(b"\xff\xfe\xfd")
            self.assertTrue(caru.gpu_p2p_access_check(0, 1))
            self.assertEqual(counter["count"], 3)

    def test_flock_enosys_falls_back_without_hanging(self):
        """Filesystems where FileLock.acquire raises ENOSYS proceed unlocked."""
        results = {(i, j): True for i in range(2) for j in range(2)}
        with (
            tempfile.TemporaryDirectory() as cache_dir,
            envs.SGLANG_CACHE_DIR.override(cache_dir),
            patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": ""}, clear=False),
            patch.object(torch.cuda, "device_count", return_value=2),
            patch.object(
                caru.filelock.FileLock,
                "acquire",
                side_effect=OSError(errno.ENOSYS, "Function not implemented"),
            ),
            patch.object(caru.subprocess, "run", side_effect=_fake_probe_run(results)),
        ):
            self.assertTrue(caru.gpu_p2p_access_check(0, 1))
            cache_path = os.path.join(cache_dir, "gpu_p2p_access_cache_for_0,1.json")
            self.assertTrue(os.path.exists(cache_path))

    def test_atomic_write_json_cleans_up_temp_file_on_error(self):
        with tempfile.TemporaryDirectory() as cache_dir:
            cache_path = os.path.join(cache_dir, "cache.json")
            with open(cache_path, "w") as f:
                json.dump({"0->0": True}, f)
            with patch.object(os, "replace", side_effect=OSError("disk full")):
                with self.assertRaises(OSError):
                    caru._atomic_write_json(cache_path, {"0->0": False})
            tmp_files = [f for f in os.listdir(cache_dir) if f.endswith(".tmp")]
            self.assertEqual(tmp_files, [])
            with open(cache_path) as f:
                self.assertEqual(json.load(f), {"0->0": True})

    def test_probe_failure_leaves_no_partial_cache_or_tmp_files(self):
        def _failing_run(cmd, input, capture_output):
            del cmd, input, capture_output

            def _raise():
                raise RuntimeError("boom")

            return SimpleNamespace(
                returncode=1,
                stderr=b"probe failed",
                check_returncode=_raise,
            )

        with (
            tempfile.TemporaryDirectory() as cache_dir,
            envs.SGLANG_CACHE_DIR.override(cache_dir),
            patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": ""}, clear=False),
            patch.object(torch.cuda, "device_count", return_value=2),
            patch.object(caru.subprocess, "run", side_effect=_failing_run),
        ):
            with self.assertRaises(RuntimeError):
                caru.gpu_p2p_access_check(0, 1)
            cache_path = os.path.join(cache_dir, "gpu_p2p_access_cache_for_0,1.json")
            self.assertFalse(os.path.exists(cache_path))
            tmp_files = [f for f in os.listdir(cache_dir) if f.endswith(".tmp")]
            self.assertEqual(tmp_files, [])

    def test_out_of_range_device_returns_false_instead_of_keyerror(self):
        results = {(i, j): True for i in range(2) for j in range(2)}
        with (
            tempfile.TemporaryDirectory() as cache_dir,
            envs.SGLANG_CACHE_DIR.override(cache_dir),
            patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": ""}, clear=False),
            patch.object(torch.cuda, "device_count", return_value=2),
            patch.object(caru.subprocess, "run", side_effect=_fake_probe_run(results)),
        ):
            self.assertFalse(caru.gpu_p2p_access_check(0, 3))


class TestCanP2pAndDeviceIds(CustomTestCase):
    def test_can_p2p_checks_actual_device_ids_and_both_directions(self):
        seen = []

        def _fake_check(src, tgt):
            seen.append((src, tgt))
            # GPUs 0,1 support P2P; GPUs 2,3 fail in one direction.
            if (src, tgt) == (3, 2):
                return False
            return True

        with (
            envs.SGLANG_SKIP_P2P_CHECK.override(False),
            patch.object(caru, "gpu_p2p_access_check", side_effect=_fake_check),
        ):
            self.assertFalse(caru.can_p2p(rank=0, world_size=2, device_ids=[2, 3]))
            self.assertEqual(seen, [(2, 3), (3, 2)])

    def test_can_p2p_rejects_duplicate_device_ids(self):
        with (
            envs.SGLANG_SKIP_P2P_CHECK.override(False),
            patch.object(caru, "gpu_p2p_access_check", return_value=True) as mock_check,
        ):
            self.assertFalse(caru.can_p2p(rank=0, world_size=2, device_ids=[0, 0]))
            mock_check.assert_not_called()

    def test_skip_p2p_check_checks_every_peer_not_only_first(self):
        """Regression: SGLANG_SKIP_P2P_CHECK used to return on the first peer."""
        seen = []

        def _fake_driver_p2p(src, tgt):
            seen.append((src, tgt))
            return (src, tgt) != (0, 2)

        with (
            envs.SGLANG_SKIP_P2P_CHECK.override(True),
            patch.object(
                torch.cuda, "can_device_access_peer", side_effect=_fake_driver_p2p
            ),
        ):
            self.assertFalse(
                caru.can_p2p(rank=0, world_size=4, device_ids=[0, 1, 2, 3])
            )
            self.assertIn((0, 1), seen)
            self.assertIn((0, 2), seen)

        seen.clear()
        with (
            envs.SGLANG_SKIP_P2P_CHECK.override(True),
            patch.object(
                torch.cuda, "can_device_access_peer", side_effect=_fake_driver_p2p
            ),
        ):
            # Legacy 2-arg caller must also check beyond the first peer.
            self.assertFalse(caru.can_p2p(rank=0, world_size=4))
            self.assertEqual(seen, [(0, 1), (0, 2)])

    def test_can_use_custom_ar_passes_gathered_local_device_ids_to_can_p2p(self):
        checked_pairs = []

        def _fake_check(src, tgt):
            checked_pairs.append((src, tgt))
            # 0<->1 works, 2<->3 does not.
            return {src, tgt} == {0, 1}

        with (
            envs.SGLANG_SKIP_P2P_CHECK.override(False),
            envs.SGLANG_ONE_VISIBLE_DEVICE_PER_PROCESS.override(False),
            patch.object(torch.cuda, "device_count", return_value=4),
            patch.object(caru, "_is_hip", False),
            patch.object(caru.dist, "get_backend", return_value="gloo"),
            patch.object(caru.dist, "get_rank", return_value=0),
            patch.object(caru.dist, "get_world_size", return_value=2),
            patch.object(caru, "in_the_same_node_as", return_value=[True, True]),
            patch.object(caru, "gather_device_ids", return_value=([2, 3], [2, 3])),
            patch.object(caru, "is_full_nvlink", return_value=True),
            patch.object(caru, "gpu_p2p_access_check", side_effect=_fake_check),
        ):
            res = caru.can_use_custom_all_reduce_with_nvlink(
                group=object(),
                device=torch.device("cuda:2"),
                supported_world_size=[2, 4, 8],
                cls_name="CustomAllReduceV2",
            )
            self.assertIsNone(res)
            self.assertEqual(checked_pairs, [(2, 3)])

    def test_one_visible_device_per_process_preserves_monkey_patched_custom_ar(self):
        """With SGLANG_ONE_VISIBLE_DEVICE_PER_PROCESS=1, local ids are all 0; the
        default monkey_patch_p2p_access_check() must still allow custom AR."""
        with (
            envs.SGLANG_SKIP_P2P_CHECK.override(False),
            envs.SGLANG_ONE_VISIBLE_DEVICE_PER_PROCESS.override(True),
            patch.object(caru, "_is_hip", False),
            patch.object(caru.dist, "get_backend", return_value="gloo"),
            patch.object(caru.dist, "get_rank", return_value=0),
            patch.object(caru.dist, "get_world_size", return_value=2),
            patch.object(caru, "in_the_same_node_as", return_value=[True, True]),
            patch.object(caru, "gather_device_ids", return_value=([0, 1], [0, 0])),
            patch.object(caru, "is_full_nvlink", return_value=True),
            patch.object(
                caru, "gpu_p2p_access_check", side_effect=lambda *a, **k: True
            ),
        ):
            res = caru.can_use_custom_all_reduce_with_nvlink(
                group=object(),
                device=torch.device("cuda:0"),
                supported_world_size=[2, 4, 8],
                cls_name="CustomAllReduceV2",
            )
            self.assertTrue(res)

    def test_single_visible_device_without_env_preserves_monkey_patched_custom_ar(self):
        """Per-process single-GPU CUDA_VISIBLE_DEVICES without the env flag also
        keeps legacy rank-based P2P check so monkey_patch_p2p_access_check works."""
        with (
            envs.SGLANG_SKIP_P2P_CHECK.override(False),
            envs.SGLANG_ONE_VISIBLE_DEVICE_PER_PROCESS.override(False),
            patch.object(torch.cuda, "device_count", return_value=1),
            patch.object(caru, "_is_hip", False),
            patch.object(caru.dist, "get_backend", return_value="gloo"),
            patch.object(caru.dist, "get_rank", return_value=0),
            patch.object(caru.dist, "get_world_size", return_value=2),
            patch.object(caru, "in_the_same_node_as", return_value=[True, True]),
            patch.object(caru, "gather_device_ids", return_value=([0, 1], [0, 0])),
            patch.object(caru, "is_full_nvlink", return_value=True),
            patch.object(
                caru, "gpu_p2p_access_check", side_effect=lambda *a, **k: True
            ),
        ):
            res = caru.can_use_custom_all_reduce_with_nvlink(
                group=object(),
                device=torch.device("cuda:0"),
                supported_world_size=[2, 4, 8],
                cls_name="CustomAllReduceV2",
            )
            self.assertTrue(res)


if __name__ == "__main__":
    unittest.main()
