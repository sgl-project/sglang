"""When the pinned-host all-reduce turns itself on, and how its setup falls back.

CPU only: real gloo groups in spawned processes, with the GPU queries, the node
check and the kernel ops mocked per rank, so a case can make the ranks disagree.
"""

import contextlib
import errno
import logging
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=30, suite="base-a-test-cpu")


def _gate_case(**overrides):
    case = dict(
        # GPU UUIDs each rank sees, in device-index order, and the index it runs on
        visible=[["gpu-a", "gpu-b"], ["gpu-a", "gpu-b"]],
        index=[0, 1],
        peer_access=[False, False],
        cuda=True,
        same_node=None,  # None: the real shared-memory node check
        group_name="tp",
        use_custom_allreduce=True,
        custom_ar_up=[False, False],
    )
    case.update(overrides)
    return case


GATE_CASES = {
    "two_gpus_without_peer_access": _gate_case(),
    "peer_access": _gate_case(peer_access=[True, True]),
    "peer_access_on_one_rank": _gate_case(peer_access=[False, True]),
    "across_nodes": _gate_case(same_node=[True, False]),
    "not_cuda": _gate_case(cuda=False),  # ROCm, XPU, NPU, CPU builds
    "disable_custom_all_reduce": _gate_case(use_custom_allreduce=False),
    "custom_all_reduce_up": _gate_case(custom_ar_up=[True, True]),
    "custom_all_reduce_up_on_one_rank": _gate_case(custom_ar_up=[False, True]),
    "pp_group": _gate_case(group_name="pp"),
    # One GPU per process (per-rank CUDA_VISIBLE_DEVICES, containers, MIG)
    "peer_gpu_not_visible": _gate_case(visible=[["gpu-a"], ["gpu-b"]], index=[0, 0]),
    "one_gpu_for_both_ranks": _gate_case(visible=[["gpu-a"], ["gpu-a"]], index=[0, 0]),
}


def _eligible(rank, case):
    from sglang.srt.distributed import parallel_state
    from sglang.srt.distributed.device_communicators import pinned_host_ar

    visible = case["visible"][rank % len(case["visible"])]
    index = case["index"][rank % len(case["index"])]

    def props(device):
        i = device if isinstance(device, int) else device.index
        return SimpleNamespace(uuid=visible[i])

    nodes = case["same_node"]
    with contextlib.ExitStack() as stack:
        for m in (
            patch("torch.cuda.get_device_properties", props),
            patch("torch.cuda.device_count", lambda: len(visible)),
            patch(
                "torch.cuda.can_device_access_peer",
                lambda *a: case["peer_access"][rank % 2],
            ),
            patch.object(pinned_host_ar, "is_cuda", lambda: case["cuda"]),
            patch.object(parallel_state, "in_the_same_node_as", lambda *a, **k: nodes)
            if nodes is not None
            else contextlib.nullcontext(),
        ):
            stack.enter_context(m)
        return pinned_host_ar.eligible(
            dist.group.WORLD,
            torch.device("cuda", index),
            group_name=case["group_name"],
            use_custom_allreduce=case["use_custom_allreduce"],
            custom_ar_up=case["custom_ar_up"][rank % 2],
        )


class _Logs(logging.Handler):
    def __init__(self):
        super().__init__(logging.INFO)
        self.lines = []

    def emit(self, record):
        self.lines.append(record.getMessage())


def _setup(rank, fail):
    """Builds the communicator on CPU with the kernel ops mocked; ``fail`` maps a
    setup step to the rank (or "all") where it fails."""
    from sglang.kernels.ops.communication import pinned_host_all_reduce as ops
    from sglang.srt.distributed.device_communicators import pinned_host_ar

    def step(name, value):
        def f(*args):
            if fail.get(name) in (rank, "all"):
                raise RuntimeError(f"injected {name} failure")
            return value

        return f

    real_fallocate = os.posix_fallocate

    def fallocate(*args):
        if fail.get("fallocate") == rank:
            raise OSError(errno.ENOSPC, os.strerror(errno.ENOSPC))
        return real_fallocate(*args)

    logs = _Logs()
    pinned_host_ar.logger.addHandler(logs)
    pinned_host_ar.logger.setLevel(logging.INFO)
    with (
        patch.object(ops, "buffer_size", step("jit", 1 << 16)),
        patch.object(ops, "register_host", step("register", 0xD000)),
        patch.object(ops, "unregister_host", lambda addr: None),
        patch("os.posix_fallocate", fallocate),
        patch("torch.cuda.device", contextlib.nullcontext),
    ):
        ar = pinned_host_ar.PinnedHostAllReduce(
            group=dist.group.WORLD, device=torch.device("cpu")
        )
        disabled = ar.disabled
        ar.close()
    pinned_host_ar.logger.removeHandler(logs)
    return dict(disabled=disabled, logs=logs.lines)


def _worker(rank, world_size, init_file, fn, cases, queue):
    dist.init_process_group(
        "gloo", init_method=f"file://{init_file}", rank=rank, world_size=world_size
    )
    try:
        queue.put((rank, {name: fn(rank, case) for name, case in cases.items()}))
    finally:
        dist.destroy_process_group()


def _run(fn, cases, world_size=2):
    """``{case: [result of rank 0, rank 1, ...]}``, all cases in one process group."""
    ctx = mp.get_context("spawn")
    queue = ctx.SimpleQueue()
    with tempfile.TemporaryDirectory() as d:
        mp.start_processes(
            _worker,
            args=(world_size, os.path.join(d, "init"), fn, cases, queue),
            nprocs=world_size,
            start_method="spawn",
        )
    by_rank = dict(queue.get() for _ in range(world_size))
    return {name: [by_rank[r][name] for r in range(world_size)] for name in cases}


class TestPinnedHostAllReduceGate(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls.gate = _run(_eligible, GATE_CASES)

    def assertGate(self, case, expected):
        self.assertEqual(self.gate[case], [expected, expected], case)

    def test_on_for_two_gpus_without_peer_access_on_one_node(self):
        self.assertGate("two_gpus_without_peer_access", True)

    def test_off_with_peer_access(self):
        # Either rank seeing peer access keeps both on NCCL.
        self.assertGate("peer_access", False)
        self.assertGate("peer_access_on_one_rank", False)

    def test_off_with_custom_all_reduce(self):
        self.assertGate("disable_custom_all_reduce", False)
        self.assertGate("custom_all_reduce_up", False)
        self.assertGate("custom_all_reduce_up_on_one_rank", False)

    def test_off_elsewhere(self):
        for case in (
            "across_nodes",
            "not_cuda",
            "pp_group",
            "peer_gpu_not_visible",
            "one_gpu_for_both_ranks",
        ):
            self.assertGate(case, False)

    def test_off_for_other_world_sizes(self):
        for world_size in (1, 4):
            got = _run(_eligible, {"default": _gate_case()}, world_size)
            self.assertEqual(got["default"], [False] * world_size)


class TestPinnedHostAllReduceSetupFallback(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls.runs = _run(
            _setup,
            {
                "ok": {},
                "full_dev_shm": {"fallocate": 0},
                "register_fails_on_rank1": {"register": 1},
                "kernel_build_fails": {"jit": "all"},
            },
        )

    def test_setup_succeeds(self):
        for r in self.runs["ok"]:
            self.assertFalse(r["disabled"])
            self.assertEqual(len(r["logs"]), 1)
            self.assertIn("enabled", r["logs"][0])

    def test_full_dev_shm_falls_back_on_both_ranks_with_one_log(self):
        r0, r1 = self.runs["full_dev_shm"]
        self.assertTrue(r0["disabled"] and r1["disabled"])
        self.assertEqual(len(r0["logs"]), 1)
        self.assertIn("No space left on device", r0["logs"][0])
        self.assertIn("using NCCL", r0["logs"][0])
        self.assertEqual(r1["logs"], [])

    def test_failure_on_one_rank_falls_back_on_both(self):
        r0, r1 = self.runs["register_fails_on_rank1"]
        self.assertTrue(r0["disabled"] and r1["disabled"])
        self.assertEqual(r0["logs"], [])
        self.assertEqual(len(r1["logs"]), 1)
        self.assertIn("injected register failure", r1["logs"][0])

    def test_failed_kernel_build_falls_back(self):
        for r in self.runs["kernel_build_fails"]:
            self.assertTrue(r["disabled"])
            self.assertEqual(len(r["logs"]), 1)


if __name__ == "__main__":
    unittest.main()
