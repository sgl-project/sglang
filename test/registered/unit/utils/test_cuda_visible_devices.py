import ctypes
import json
import os
import pickle
import stat
import tempfile
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.multimodal_gen.runtime.distributed import (
    group_coordinator as diffusion_group_coordinator,
)
from sglang.srt.distributed.device_communicators import (
    custom_all_reduce,
    custom_all_reduce_utils,
    custom_all_reduce_v2,
    symm_workspace,
)
from sglang.srt.environ import envs
from sglang.srt.utils import cuda_vmm_utils
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

GPU_2 = "GPU-22222222-2222-2222-2222-222222222222"
GPU_7 = "GPU-77777777-7777-7777-7777-777777777777"


class _FakeGroup:
    def __init__(self, name: str, ranks: list[int]):
        self.group_name = name
        self.ranks = list(ranks)
        self._barrier = threading.Barrier(len(self.ranks), timeout=2.0)
        self._lock = threading.Lock()
        self._slots: list[object] = [None] * len(self.ranks)

    def gather(self, idx: int, item: object) -> list[object]:
        with self._lock:
            self._slots[idx] = item
        self._barrier.wait()
        out = list(self._slots)
        self._barrier.wait()
        return out


class _FakeDist:
    Backend = SimpleNamespace(NCCL="nccl")

    def __init__(self):
        self._tls = threading.local()

    @property
    def global_rank(self) -> int:
        return self._tls.global_rank

    def is_initialized(self) -> bool:
        return True

    def get_backend(self, group=None) -> str:
        return "gloo"

    def get_world_size(self, group: _FakeGroup) -> int:
        return len(group.ranks)

    def get_rank(self, group: _FakeGroup) -> int:
        return group.ranks.index(self.global_rank)

    def barrier(self, group: _FakeGroup) -> None:
        group._barrier.wait()

    def all_gather(self, outputs, tensor, group: _FakeGroup) -> None:
        for out, src in zip(
            outputs, group.gather(self.get_rank(group), tensor.clone())
        ):
            out.copy_(src)

    def all_gather_object(self, outputs, obj, group: _FakeGroup) -> None:
        outputs[:] = group.gather(self.get_rank(group), obj)

    def run_ranks(self, global_ranks: list[int], fn):
        results, errors = {}, {}

        def worker(rank: int):
            self._tls.global_rank = rank
            try:
                results[rank] = fn(rank)
            except BaseException as exc:
                errors[rank] = exc

        threads = [threading.Thread(target=worker, args=(r,)) for r in global_ranks]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=5.0)
        if errors:
            raise errors[min(errors)]
        return [results[r] for r in global_ranks]


class _PerRankEnviron:
    def __init__(self, base, fake_dist: _FakeDist, masks: dict[int, str]):
        self._base = base
        self._dist = fake_dist
        self._masks = masks

    def _override(self, key: str):
        if key == "CUDA_VISIBLE_DEVICES":
            rank = getattr(self._dist._tls, "global_rank", None)
            if rank in self._masks:
                return self._masks[rank]
        return None

    def get(self, key: str, default=None):
        val = self._override(key)
        return self._base.get(key, default) if val is None else val

    def __getitem__(self, key: str):
        val = self._override(key)
        return self._base[key] if val is None else val

    def __setitem__(self, key: str, val: str) -> None:
        self._base[key] = val

    def __delitem__(self, key: str) -> None:
        del self._base[key]

    def __contains__(self, key: str) -> bool:
        return self._override(key) is not None or key in self._base

    def __getattr__(self, name: str):
        return getattr(self._base, name)


class TestP2pCacheFilename(CustomTestCase):
    def test_cache_filename_rules(self):
        fn = custom_all_reduce_utils._gpu_p2p_cache_filename
        uuids = [f"GPU-00000000-0000-0000-0000-{i:012x}" for i in range(8)]
        mask = ",".join(uuids)
        name = fn(mask)

        self.assertLessEqual(len(os.fsencode(name)), 255)
        self.assertEqual(name, fn(mask))
        self.assertNotEqual(name, fn(",".join(reversed(uuids))))
        self.assertNotEqual(name, fn(",".join(uuids[:-1])))
        self.assertEqual(fn("7,2"), "gpu_p2p_access_cache_for_7,2.json")
        self.assertLessEqual(len(os.fsencode(fn(",".join(map(str, range(128)))))), 255)

        with patch.object(custom_all_reduce_utils.socket, "gethostname") as host:
            host.return_value = "node-a"
            name_a, name_a2 = fn("GPU-a,GPU-b"), fn("GPU-a,GPU-b")
            host.return_value = "node-b"
            name_b = fn("GPU-a,GPU-b")
        self.assertEqual(name_a, name_a2)
        self.assertNotEqual(name_a, name_b)


class TestCudaVisibleDevices(CustomTestCase):
    def setUp(self):
        self.uuids = [f"GPU-00000000-0000-0000-0000-{i:012x}" for i in range(8)]
        self.uuids[2], self.uuids[7] = GPU_2, GPU_7
        self.nvml_uuids = self.enterContext(
            patch.object(
                torch.cuda, "_raw_device_uuid_nvml", return_value=list(self.uuids)
            )
        )
        self.enterContext(
            patch.object(
                torch.cuda,
                "get_device_properties",
                side_effect=RuntimeError("no CUDA device"),
            )
        )
        self.enterContext(patch.object(torch.version, "hip", None))
        self.nvml = self.enterContext(patch.object(cuda_vmm_utils, "pynvml"))
        self.enterContext(patch.dict(os.environ))
        self.cache_dir = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(envs.SGLANG_CACHE_DIR.override(self.cache_dir))
        self.enterContext(envs.SGLANG_SKIP_P2P_CHECK.override(False))
        self.enterContext(envs.SGLANG_OPT_USE_CUSTOM_ALL_REDUCE_V2.override(True))
        self.enterContext(patch.dict(symm_workspace._SUPPORTED, {}, clear=False))

        self.dist = _FakeDist()
        same_node = lambda group, source_rank=0: [True] * len(group.ranks)
        self.enterContext(
            patch.dict(
                custom_all_reduce_utils._gpu_p2p_access_cache_by_path, {}, clear=True
            )
        )
        self.enterContext(
            patch.multiple(
                custom_all_reduce_utils,
                dist=self.dist,
                in_the_same_node_as=same_node,
                _gpu_p2p_access_cache=None,
                _gpu_p2p_access_cache_path=None,
                _is_hip=False,
            )
        )
        self.enterContext(
            patch.multiple(
                custom_all_reduce_v2,
                dist=self.dist,
                in_the_same_node_as=same_node,
                get_supported_world_sizes=lambda: (2, 4, 8),
                _is_hip=False,
            )
        )
        self.enterContext(
            patch.multiple(
                custom_all_reduce, dist=self.dist, _is_cuda=True, _is_hip=False
            )
        )
        self.enterContext(
            patch.object(custom_all_reduce.ops, "IS_CUSTOM_AR_AVAILABLE", True)
        )

    def _mock_p2p_probe(self, allowed_pairs: set[tuple[int, int]]):
        def fake_run(cmd, *, input, capture_output):
            batch_src, batch_tgt, output_path = pickle.loads(input)
            result = [
                (s == t) or ((s, t) in allowed_pairs)
                for s, t in zip(batch_src, batch_tgt)
            ]
            with open(output_path, "wb") as f:
                pickle.dump(result, f)
            return SimpleNamespace(check_returncode=lambda: None, stderr=b"")

        return patch.object(
            custom_all_reduce_utils.subprocess, "run", side_effect=fake_run
        )

    def test_get_physical_device_id_valid_masks(self):
        with patch.object(torch.cuda, "device_count", return_value=8):
            for mask, idx, expected, uses_nvml in (
                ("7,2", 1, 2, False),
                (None, 3, 3, False),
                (f"{GPU_7},{GPU_2}", 0, 7, True),
                (f"{GPU_7},{GPU_2}", 1, 2, True),
                ("GPU-7777", 0, 7, True),
            ):
                with self.subTest(mask=mask, idx=idx):
                    self.nvml_uuids.reset_mock()
                    if mask is None:
                        os.environ.pop("CUDA_VISIBLE_DEVICES", None)
                    else:
                        os.environ["CUDA_VISIBLE_DEVICES"] = mask
                    dev = torch.device("cuda", idx)
                    self.assertEqual(
                        cuda_vmm_utils.get_physical_device_id(dev), expected
                    )
                    if not uses_nvml:
                        self.nvml_uuids.assert_not_called()

    def test_get_physical_device_id_invalid_masks(self):
        dev0 = torch.device("cuda:0")
        cases = (
            (f"MIG-{GPU_7}/0/0", ValueError, "MIG devices cannot be mapped", None),
            (f"{GPU_7},2", ValueError, "only integer ordinals", None),
            (GPU_7.removeprefix("GPU-"), ValueError, "only integer ordinals", None),
            (GPU_7.lower(), ValueError, "only integer ordinals", None),
            ("invalid", ValueError, "only integer ordinals", None),
            (
                GPU_7,
                ValueError,
                "requires CUDA",
                patch.object(torch.version, "hip", "7.0"),
            ),
            (
                GPU_7,
                RuntimeError,
                "NVML device-index helper",
                patch.object(torch.cuda, "_get_nvml_device_index", None),
            ),
        )
        for mask, exc_type, pattern, extra_ctx in cases:
            with self.subTest(mask=mask, pattern=pattern):
                os.environ["CUDA_VISIBLE_DEVICES"] = mask
                with (
                    extra_ctx or patch.dict(os.environ),
                    self.assertRaisesRegex(exc_type, pattern),
                ):
                    cuda_vmm_utils.get_physical_device_id(dev0)
                self.nvml_uuids.assert_not_called()

        os.environ["CUDA_VISIBLE_DEVICES"] = f"{GPU_2},GPU-7777"
        self.nvml_uuids.return_value[0] = "GPU-77778888-7777-7777-7777-777777777777"
        with self.assertRaisesRegex(RuntimeError, "device 1 is not visible"):
            cuda_vmm_utils.get_physical_device_id(torch.device("cuda:1"))

    def test_p2p_cache_uses_assigned_tp_devices_with_gpu_id_step(self):
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(self.uuids[:4])
        check = custom_all_reduce_utils.can_use_custom_all_reduce_with_nvlink
        for allowed, expected in (
            ({(0, 2), (2, 0)}, [True, True]),
            ({(0, 1), (1, 0)}, [None, None]),
        ):
            with (
                self.subTest(allowed=allowed),
                envs.SGLANG_CACHE_DIR.override(tempfile.mkdtemp(dir=self.cache_dir)),
                patch.object(
                    custom_all_reduce_utils, "is_full_nvlink", return_value=True
                ),
                patch.object(torch.cuda, "device_count", return_value=4),
                self._mock_p2p_probe(allowed) as run_mock,
            ):
                group = _FakeGroup("tp:step2", [0, 1])
                got = self.dist.run_ranks(
                    [0, 1],
                    lambda r: check(
                        group, torch.device("cuda", r * 2), [2], "CustomAllReduceV2"
                    ),
                )
                self.assertEqual(got, expected)
                self.assertEqual(run_mock.call_count, 1)

    def test_p2p_cache_io_and_corrupt_json_errors_stay_in_lockstep(self):
        with patch.multiple(
            custom_all_reduce_utils,
            _gpu_p2p_access_cache={"0->0": True, "0->1": True},
            _gpu_p2p_access_cache_path=None,
        ):
            self.assertFalse(custom_all_reduce_utils.gpu_p2p_access_check(0, 0))
            self.assertTrue(custom_all_reduce_utils.gpu_p2p_access_check(0, 1))

        os.environ["CUDA_VISIBLE_DEVICES"] = f"{GPU_7},{GPU_2}"
        ro_dir = os.path.join(self.cache_dir, "readonly", "cache")
        ro_err = PermissionError("read-only rootfs")
        with (
            envs.SGLANG_CACHE_DIR.override(ro_dir),
            patch.object(torch.cuda, "device_count", return_value=2),
            patch.object(custom_all_reduce_utils.os, "makedirs", side_effect=ro_err),
            self.assertLogs(custom_all_reduce_utils.logger, level="WARNING") as ro_logs,
        ):
            ro_group = _FakeGroup("tp:ro-cache", [0, 1])
            got_ro = self.dist.run_ranks(
                [0, 1],
                lambda r: custom_all_reduce_utils.can_p2p(
                    ro_group, torch.device("cuda", r)
                ),
            )
        self.assertEqual(got_ro, [False, False])
        self.assertTrue(any("read-only rootfs" in msg for msg in ro_logs.output))

        def load_corrupt_on_rank1(f):
            if self.dist.global_rank == 1:
                raise ValueError("corrupt cache")
            return json.loads(f.read())

        with (
            envs.SGLANG_CACHE_DIR.override(tempfile.mkdtemp(dir=self.cache_dir)),
            patch.object(torch.cuda, "device_count", return_value=2),
            self._mock_p2p_probe({(0, 1), (1, 0)}),
            patch.object(
                custom_all_reduce_utils.json, "load", side_effect=load_corrupt_on_rank1
            ),
            self.assertLogs(
                custom_all_reduce_utils.logger, level="WARNING"
            ) as bad_logs,
        ):
            bad_group = _FakeGroup("tp:corrupt-cache", [0, 1])
            got_bad = self.dist.run_ranks(
                [0, 1],
                lambda r: custom_all_reduce_utils.can_p2p(
                    bad_group, torch.device("cuda", r)
                ),
            )
        self.assertEqual(got_bad, [False, False])
        self.assertTrue(any("corrupt cache" in msg for msg in bad_logs.output))

    def test_in_one_nvlink_domain_agrees_across_ranks(self):
        os.environ["CUDA_VISIBLE_DEVICES"] = f"{GPU_7},{GPU_2}"
        group = _FakeGroup("tp:nvlink-domain", [0, 1])
        with patch.object(
            custom_all_reduce_utils,
            "is_full_nvlink",
            side_effect=lambda *_: self.dist.global_rank == 0,
        ):
            got = self.dist.run_ranks(
                [0, 1],
                lambda r: custom_all_reduce_utils.in_one_nvlink_domain(
                    group, torch.device("cuda", r)
                ),
            )
        self.assertEqual(got, [False, False])

    def test_probe_failures_return_unavailable_across_callers(self):
        os.environ["CUDA_VISIBLE_DEVICES"] = f"{GPU_7},{GPU_2}"

        def fail_uuid():
            if self.dist.global_rank == 1:
                raise OSError("NVML UUID lookup failed")
            return list(self.uuids)

        def fail_nvlink(*_):
            if self.dist.global_rank == 1:
                raise RuntimeError("NVML link query failed")
            return True

        for name, uuid_fn, nvlink_fn, expected_msg in (
            ("uuid_error", fail_uuid, lambda *_: True, "NVML UUID lookup failed"),
            (
                "nvlink_error",
                lambda: list(self.uuids),
                fail_nvlink,
                "NVML link query failed",
            ),
        ):
            with self.subTest(case=name):
                group = _FakeGroup(f"tp:{name}", [0, 1])
                self.nvml_uuids.side_effect = uuid_fn
                with (
                    patch.object(
                        diffusion_group_coordinator.current_platform,
                        "is_cuda",
                        return_value=True,
                    ),
                    patch.object(
                        custom_all_reduce_utils, "is_full_nvlink", side_effect=nvlink_fn
                    ) as is_full_nvlink,
                    patch.object(custom_all_reduce_utils, "can_p2p") as can_p2p,
                    self.assertLogs(
                        custom_all_reduce_utils.logger, level="WARNING"
                    ) as warnings,
                ):

                    def exercise_rank(r: int):
                        dev = torch.device("cuda", r)
                        req = symm_workspace.WorkspaceRequest(
                            owner="test", push_slot_bytes=16
                        )
                        ws = symm_workspace.request_symm_workspace(group, dev, req)
                        diff_group = SimpleNamespace(
                            cpu_group=group,
                            device=dev,
                            unique_name=f"diff_{name}_{r}",
                            srt_custom_allreduce=None,
                        )
                        diffusion_group_coordinator.GroupCoordinator._init_srt_custom_allreduce(
                            diff_group
                        )
                        return ws, diff_group.srt_custom_allreduce.disabled

                    outcomes = self.dist.run_ranks([0, 1], exercise_rank)
                    if name == "uuid_error":
                        is_full_nvlink.assert_not_called()
                    can_p2p.assert_not_called()
                self.assertEqual(outcomes, [(None, True), (None, True)])
                self.assertEqual(len(warnings.output), 1)
                self.assertIn(f"cuda:1: {expected_msg}", warnings.output[0])

    def test_tp2_pp2_p2p_probe_is_scoped_to_probing_tp_group(self):
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(self.uuids[:4])
        pp0, pp1 = _FakeGroup("tp:pp0", [0, 1]), _FakeGroup("tp:pp1", [2, 3])
        tp_groups = {0: pp0, 1: pp0, 2: pp1, 3: pp1}
        world_barrier = MagicMock(
            side_effect=AssertionError("world barrier must not be called")
        )
        self.nvml_uuids.side_effect = lambda: (
            (_ for _ in ()).throw(OSError("rank 0 NVML failed"))
            if self.dist.global_rank == 0
            else list(self.uuids)
        )
        check = custom_all_reduce_utils.can_use_custom_all_reduce_with_nvlink
        with (
            patch.object(custom_all_reduce_utils, "is_full_nvlink", return_value=True),
            patch.object(torch.cuda, "device_count", return_value=4),
            patch(
                "sglang.srt.distributed.parallel_state.get_world_group",
                side_effect=lambda: SimpleNamespace(
                    local_rank=self.dist.global_rank, barrier=world_barrier
                ),
            ),
            self._mock_p2p_probe({(2, 3), (3, 2)}) as run_mock,
        ):
            got = self.dist.run_ranks(
                [0, 1, 2, 3],
                lambda r: check(
                    tp_groups[r], torch.device("cuda", r), [2], "CustomAllReduceV2"
                ),
            )
        self.assertEqual(got, [None, None, True, True])
        self.assertEqual(run_mock.call_count, 1)
        world_barrier.assert_not_called()

    def test_tp4_single_pair_p2p_failure_agrees_before_dispatch(self):
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(self.uuids[:4])
        group = _FakeGroup("tp:tp4", [0, 1, 2, 3])
        allowed = {
            (s, t) for s in range(4) for t in range(4) if s != t and (s, t) != (0, 1)
        }
        with (
            patch.object(custom_all_reduce_utils, "is_full_nvlink", return_value=True),
            patch.object(torch.cuda, "device_count", return_value=4),
            self._mock_p2p_probe(allowed),
        ):

            def dispatch_and_build(r: int):
                dev = torch.device("cuda", r)
                cls = custom_all_reduce.dispatch_custom_allreduce(group, dev)
                return cls, cls(group=group, device=dev).disabled

            got = self.dist.run_ranks([0, 1, 2, 3], dispatch_and_build)
        self.assertEqual(got, [(custom_all_reduce.CustomAllreduce, True)] * 4)

    def test_skip_p2p_check_driver_exception_stays_in_lockstep(self):
        """A driver peer-access error on one rank under SGLANG_SKIP_P2P_CHECK=1
        must vote False rather than aborting before the group-wide gather."""
        os.environ["CUDA_VISIBLE_DEVICES"] = ",".join(self.uuids[:4])
        group = _FakeGroup("tp:skip-err", [0, 1, 2, 3])

        def query_peer(src: int, tgt: int) -> bool:
            if self.dist.global_rank == 2:
                raise RuntimeError("CUDA error: invalid device ordinal")
            return True

        with (
            envs.SGLANG_SKIP_P2P_CHECK.override(True),
            patch.object(custom_all_reduce_utils, "is_full_nvlink", return_value=True),
            patch.object(torch.cuda, "can_device_access_peer", side_effect=query_peer),
            self.assertLogs(custom_all_reduce_utils.logger, level="WARNING") as logs,
        ):

            def dispatch_and_build(r: int):
                dev = torch.device("cuda", r)
                cls = custom_all_reduce.dispatch_custom_allreduce(group, dev)
                return cls, cls(group=group, device=dev).disabled

            got = self.dist.run_ranks([0, 1, 2, 3], dispatch_and_build)
        self.assertEqual(got, [(custom_all_reduce.CustomAllreduce, True)] * 4)
        self.assertTrue(any("invalid device ordinal" in msg for msg in logs.output))

    def test_permuted_visible_devices_masks_map_peer_physical_id_to_local_ordinal(self):
        """Permuted per-worker masks (e.g. 7,2 vs 2,7, both bound to cuda:0) must
        resolve each peer's physical GPU to the caller's local ordinal and populate
        each distinct cache file without colliding on ordinal 0."""
        check = custom_all_reduce_utils.can_use_custom_all_reduce_with_nvlink
        mask_pairs = (
            {0: "7,2", 1: "2,7"},
            {0: f"{GPU_7},{GPU_2}", 1: f"{GPU_2},{GPU_7}"},
        )
        for masks in mask_pairs:
            for skip_probe in (True, False):
                with (
                    self.subTest(masks=masks, skip_probe=skip_probe),
                    envs.SGLANG_SKIP_P2P_CHECK.override(skip_probe),
                    envs.SGLANG_CACHE_DIR.override(
                        tempfile.mkdtemp(dir=self.cache_dir)
                    ),
                    patch.object(
                        os, "environ", _PerRankEnviron(os.environ, self.dist, masks)
                    ),
                    patch.object(
                        custom_all_reduce_utils, "is_full_nvlink", return_value=True
                    ),
                    patch.object(torch.cuda, "device_count", return_value=2),
                    patch.object(
                        torch.cuda,
                        "can_device_access_peer",
                        side_effect=lambda s, t: (s, t) == (0, 1),
                    ) as peer_mock,
                    self._mock_p2p_probe({(0, 1)}) as run_mock,
                ):
                    group = _FakeGroup("tp:permuted", [0, 1])
                    got = self.dist.run_ranks(
                        [0, 1],
                        lambda _: check(
                            group, torch.device("cuda:0"), [2], "CustomAllReduceV2"
                        ),
                    )
                    self.assertEqual(got, [True, True])
                    if skip_probe:
                        self.assertEqual(peer_mock.call_count, 2)
                        run_mock.assert_not_called()
                    else:
                        self.assertEqual(run_mock.call_count, 2)

    def test_can_p2p_matches_peers_by_cuda_uuid_across_mixed_masks(self):
        """With mixed integer and UUID masks when CUDA and NVML enumerate GPUs
        in different orders, can_p2p must match peers by CUDA-reported UUID."""
        # Host GPUs: GPU_7 is CUDA 0 / NVML 1; GPU_2 is CUDA 1 / NVML 0.
        self.nvml_uuids.return_value = [GPU_2, GPU_7]
        uid_7 = GPU_7.removeprefix("GPU-")
        uid_2 = GPU_2.removeprefix("GPU-")
        rank_cuda_uuids = {
            0: [uid_7, uid_2],  # CUDA_VISIBLE_DEVICES="0,1"
            1: [uid_2, uid_7],  # CUDA_VISIBLE_DEVICES="GPU_2,GPU_7"
        }

        def get_props(local_idx: int):
            return SimpleNamespace(
                uuid=rank_cuda_uuids[self.dist.global_rank][local_idx]
            )

        masks = {0: "0,1", 1: f"{GPU_2},{GPU_7}"}
        for skip_probe in (True, False):
            with (
                self.subTest(case="distinct_gpus", skip_probe=skip_probe),
                envs.SGLANG_SKIP_P2P_CHECK.override(skip_probe),
                envs.SGLANG_CACHE_DIR.override(tempfile.mkdtemp(dir=self.cache_dir)),
                patch.object(
                    os, "environ", _PerRankEnviron(os.environ, self.dist, masks)
                ),
                patch.object(torch.cuda, "device_count", return_value=2),
                patch.object(
                    torch.cuda, "get_device_properties", side_effect=get_props
                ),
                patch.object(
                    torch.cuda,
                    "can_device_access_peer",
                    side_effect=lambda s, t: (s, t) == (0, 1),
                ) as peer_mock,
                self._mock_p2p_probe({(0, 1)}) as run_mock,
            ):
                group = _FakeGroup("tp:mixed-order", [0, 1])
                got = self.dist.run_ranks(
                    [0, 1],
                    lambda _: custom_all_reduce_utils.can_p2p(
                        group, torch.device("cuda:0")
                    ),
                )
                self.assertEqual(got, [True, True])
                if skip_probe:
                    self.assertEqual(peer_mock.call_count, 2)
                    run_mock.assert_not_called()
                else:
                    self.assertEqual(run_mock.call_count, 2)

        # Same physical GPU on both ranks via different masks must still reject P2P.
        rank_cuda_uuids[1] = [uid_7, uid_2]
        same_gpu_masks = {0: "0,1", 1: f"{GPU_7},{GPU_2}"}
        with (
            envs.SGLANG_SKIP_P2P_CHECK.override(True),
            patch.object(
                os, "environ", _PerRankEnviron(os.environ, self.dist, same_gpu_masks)
            ),
            patch.object(torch.cuda, "device_count", return_value=2),
            patch.object(torch.cuda, "get_device_properties", side_effect=get_props),
            patch.object(
                torch.cuda, "can_device_access_peer", return_value=True
            ) as peer_mock,
        ):
            group = _FakeGroup("tp:mixed-same-gpu", [0, 1])
            got = self.dist.run_ranks(
                [0, 1],
                lambda _: custom_all_reduce_utils.can_p2p(
                    group, torch.device("cuda:0")
                ),
            )
            self.assertEqual(got, [False, False])
            peer_mock.assert_not_called()

        # Reversed NVML (A=0, B=1, C=2) vs CUDA (C=0, B=1, A=2): A-B has NVLink
        # while C-B is PCIe-only. v2 admission must resolve NVLink handles by CUDA
        # UUID (checking C-B -> False) instead of mischecking A-B via ordinal 0.
        gpu_a = "GPU-aaaaaaaa-aaaa-aaaa-aaaa-aaaaaaaaaaaa"
        gpu_b = "GPU-bbbbbbbb-bbbb-bbbb-bbbb-bbbbbbbbbbbb"
        gpu_c = "GPU-cccccccc-cccc-cccc-cccc-cccccccccccc"
        nvml_order = [gpu_a, gpu_b, gpu_c]
        self.nvml_uuids.return_value = list(nvml_order)
        rank_uuids_v2 = {
            0: [gpu_c.removeprefix("GPU-"), gpu_b.removeprefix("GPU-")],
            1: [gpu_b.removeprefix("GPU-"), gpu_c.removeprefix("GPU-")],
        }
        masks_v2 = {0: "0,1", 1: f"{gpu_b},{gpu_c}"}
        fake_pynvml = MagicMock()
        fake_pynvml.NVML_P2P_CAPS_INDEX_NVLINK = 0
        fake_pynvml.NVML_P2P_STATUS_OK = 0
        fake_pynvml.nvmlDeviceGetHandleByUUID.side_effect = lambda u: nvml_order.index(
            u
        )
        fake_pynvml.nvmlDeviceGetIndex.side_effect = lambda h: h
        fake_pynvml.nvmlDeviceGetHandleByIndex.side_effect = lambda idx: idx
        fake_pynvml.nvmlDeviceGetP2PStatus.side_effect = lambda h1, h2, _cap: (
            0 if {h1, h2} == {0, 1} else 1
        )
        with (
            envs.SGLANG_SKIP_P2P_CHECK.override(True),
            patch.object(
                os, "environ", _PerRankEnviron(os.environ, self.dist, masks_v2)
            ),
            patch.object(torch.cuda, "device_count", return_value=2),
            patch.object(
                torch.cuda,
                "get_device_properties",
                side_effect=lambda i: SimpleNamespace(
                    uuid=rank_uuids_v2[self.dist.global_rank][i]
                ),
            ),
            patch.object(torch.cuda, "can_device_access_peer", return_value=True),
            patch.multiple(
                custom_all_reduce_utils,
                _is_cuda=True,
                pynvml=fake_pynvml,
                create=True,
            ),
        ):
            group = _FakeGroup("tp:v2-mixed-nvlink", [0, 1])
            got_v2 = self.dist.run_ranks(
                [0, 1],
                lambda _: custom_all_reduce_v2.can_use_custom_all_reduce_v2(
                    group, torch.device("cuda:0")
                ),
            )
            self.assertEqual(got_v2, [False, False])

        # Fallback when one rank lacks CUDA UUID and ranks mix integer vs UUID
        # masks must conservatively reject P2P rather than comparing mismatched IDs.
        mixed_fallback_masks = {0: "0,2", 1: f"{gpu_c},{gpu_a}"}
        with (
            envs.SGLANG_SKIP_P2P_CHECK.override(True),
            patch.object(
                os,
                "environ",
                _PerRankEnviron(os.environ, self.dist, mixed_fallback_masks),
            ),
            patch.object(torch.cuda, "device_count", return_value=2),
            patch.object(
                torch.cuda, "can_device_access_peer", return_value=True
            ) as fallback_peer_mock,
        ):
            group = _FakeGroup("tp:mixed-fallback", [0, 1])
            got_fb = self.dist.run_ranks(
                [0, 1],
                lambda _: custom_all_reduce_utils.can_p2p(
                    group, torch.device("cuda:0")
                ),
            )
            self.assertEqual(got_fb, [False, False])
            fallback_peer_mock.assert_not_called()

    def test_p2p_cache_atomic_write_preserves_umask_permissions(self):
        """Atomic P2P cache publication must open exclusively with mode 0666
        and avoid chmod so both umask and default directory ACLs apply."""
        os.environ["CUDA_VISIBLE_DEVICES"] = "7,2"
        real_open = os.open
        for umask_val, expected_mode in ((0o022, 0o644), (0o027, 0o640)):
            with self.subTest(umask=oct(umask_val)):
                sub_dir = tempfile.mkdtemp(dir=self.cache_dir)
                open_calls: list[tuple[int, int]] = []

                def record_open(path, flags, mode=0o777, *args, **kwargs):
                    if os.path.dirname(path) == sub_dir:
                        open_calls.append((flags, mode))
                    return real_open(path, flags, mode, *args, **kwargs)

                prev_umask = os.umask(umask_val)
                try:
                    with (
                        envs.SGLANG_CACHE_DIR.override(sub_dir),
                        patch.object(torch.cuda, "device_count", return_value=2),
                        patch.object(self.dist, "is_initialized", return_value=False),
                        patch.object(
                            custom_all_reduce_utils.os, "open", side_effect=record_open
                        ),
                        patch.object(
                            custom_all_reduce_utils.os,
                            "chmod",
                            side_effect=AssertionError("chmod must not override ACLs"),
                        ),
                        self._mock_p2p_probe({(0, 1), (1, 0)}),
                    ):
                        self.assertTrue(
                            custom_all_reduce_utils.gpu_p2p_access_check(0, 1)
                        )
                finally:
                    os.umask(prev_umask)
                self.assertEqual(len(open_calls), 1)
                flags, mode = open_calls[0]
                self.assertEqual(
                    flags & (os.O_CREAT | os.O_EXCL), os.O_CREAT | os.O_EXCL
                )
                self.assertEqual(mode, 0o666)
                cache_path = os.path.join(sub_dir, "gpu_p2p_access_cache_for_7,2.json")
                self.assertEqual(
                    stat.S_IMODE(os.stat(cache_path).st_mode), expected_mode
                )

    def test_fabric_clique_uses_physical_index(self):
        class FabricInfo(ctypes.Structure):
            _fields_ = [
                ("clusterUuid", ctypes.c_ubyte * 16),
                ("state", ctypes.c_uint),
                ("partitionId", ctypes.c_uint),
            ]

        os.environ["CUDA_VISIBLE_DEVICES"] = f"{GPU_7},{GPU_2}"
        self.nvml.c_nvmlGpuFabricInfo_t.return_value = FabricInfo(
            (ctypes.c_ubyte * 16)(*range(16)), 3, 12
        )
        with patch.object(cuda_vmm_utils, "_NVML_GPU_FABRIC_INFO_V3_TYPE", None):
            self.assertEqual(
                cuda_vmm_utils._gpu_fabric_clique(torch.device("cuda:0")),
                (bytes(range(16)), 12),
            )
        self.nvml.nvmlDeviceGetHandleByIndex.assert_called_once_with(7)
        self.nvml.nvmlShutdown.assert_called_once()

    def test_fabric_clique_nvml_init_failure_still_gathers(self):
        os.environ["CUDA_VISIBLE_DEVICES"] = f"{GPU_7},{GPU_2}"
        self.nvml.nvmlInit.side_effect = RuntimeError("NVML init failed")
        group = _FakeGroup("tp:clique", [0, 1])
        got = self.dist.run_ranks(
            [0, 1],
            lambda r: custom_all_reduce_utils.is_one_nvlink_clique(
                group, torch.device("cuda", r)
            ),
        )
        self.assertEqual(got, [False, False])
        self.nvml.nvmlShutdown.assert_not_called()


if __name__ == "__main__":
    unittest.main()
