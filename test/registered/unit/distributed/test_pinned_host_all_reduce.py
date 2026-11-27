"""Unit tests for the pinned-host collectives' selection and size rules.

These decide silently whether a reduction reaches the pinned-host kernels or
falls back to NCCL, and both ranks must decide the same way, so they are worth
pinning down without GPUs.
"""

import contextlib
import multiprocessing
import unittest
from datetime import timedelta
from unittest.mock import patch

import torch
import torch.distributed as dist

from sglang.kernels.ops.communication import pinned_host_all_reduce as ops
from sglang.srt.distributed.device_communicators import pinned_host_all_reduce as ph
from sglang.srt.environ import envs
from sglang.srt.utils.network import get_open_port
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=20, suite="base-a-test-cpu")


def _all_reduce(cap_large=False):
    comm = ph.PinnedHostAllReduce.__new__(ph.PinnedHostAllReduce)
    comm.disabled = False
    comm._large = None
    if cap_large:
        comm._large = ph.PinnedHostAllGather.__new__(ph.PinnedHostAllGather)
    return comm


def _tensor(nbytes, dtype=torch.bfloat16):
    t = torch.empty(nbytes // torch.tensor([], dtype=dtype).element_size(), dtype=dtype)
    return t


class TestEligibleGroup(CustomTestCase):
    def setUp(self):
        self.cuda = patch.object(ph.torch.cuda, "is_available", return_value=True)
        self.hip = patch.object(ph.torch.version, "hip", None)
        self.cuda.start()
        self.hip.start()

    def tearDown(self):
        self.cuda.stop()
        self.hip.stop()

    def test_two_rank_model_groups_only(self):
        for name in ("tp", "attention_tp", "moe_ep", "moe_tp"):
            with self.subTest(name=name):
                self.assertTrue(
                    ph.eligible_group(group_name=name, world_size=2, all_gather=False)
                )
        for name in ("world", "pp", "dcp", None):
            with self.subTest(name=name):
                self.assertFalse(
                    ph.eligible_group(group_name=name, world_size=2, all_gather=False)
                )

    def test_world_size_two_only(self):
        for world_size in (1, 3, 4, 8):
            with self.subTest(world_size=world_size):
                self.assertFalse(
                    ph.eligible_group(
                        group_name="tp", world_size=world_size, all_gather=False
                    )
                )

    def test_all_gather_is_the_tp_group(self):
        self.assertTrue(
            ph.eligible_group(group_name="tp", world_size=2, all_gather=True)
        )
        self.assertFalse(
            ph.eligible_group(group_name="moe_ep", world_size=2, all_gather=True)
        )

    def test_rocm_is_excluded(self):
        with patch.object(ph.torch.version, "hip", "6.0"):
            self.assertFalse(
                ph.eligible_group(group_name="tp", world_size=2, all_gather=False)
            )


class TestShouldUse(CustomTestCase):
    """should_use must depend only on what both ranks agree on (shape, dtype)."""

    def _cuda(self, t):
        return patch.object(type(t), "is_cuda", new=property(lambda self: True))

    def test_sizes(self):
        comm = _all_reduce()
        cases = {
            16: True,
            4608: True,
            2 * 1024 * 1024: True,
            2 * 1024 * 1024 + 16: False,
            8: False,
        }
        for nbytes, expected in cases.items():
            t = _tensor(nbytes, torch.uint8) if nbytes < 16 else _tensor(nbytes)
            with self.subTest(nbytes=nbytes), self._cuda(t):
                if t.dtype == torch.uint8:
                    self.assertFalse(comm.should_use(t))
                else:
                    self.assertEqual(comm.should_use(t), expected)

    def test_large_messages_with_the_all_gather(self):
        comm = _all_reduce(cap_large=True)
        t = _tensor(13676544, torch.float32)
        with self._cuda(t):
            self.assertTrue(comm.should_use(t))
        t = _tensor(ph.PinnedHostAllGather.MAX_SIZE + 16, torch.float32)
        with self._cuda(t):
            self.assertFalse(comm.should_use(t))

    def test_dtype_and_layout(self):
        comm = _all_reduce()
        t = torch.empty(64, 64, dtype=torch.bfloat16).t()
        with self._cuda(t):
            self.assertFalse(comm.should_use(t))
        t = torch.empty(1024, dtype=torch.int32)
        with self._cuda(t):
            self.assertFalse(comm.should_use(t))

    def test_disabled(self):
        comm = _all_reduce()
        comm.disabled = True
        t = _tensor(4608)
        with self._cuda(t):
            self.assertFalse(comm.should_use(t))


class TestNvmlPeerAccess(CustomTestCase):
    """The NVML query decides peer access even when a process sees only its own
    GPU, and asks both directions (peer access is directed)."""

    def _fake(self, forward, backward=None):
        import types

        backward = forward if backward is None else backward
        status = {("GPU-a", "GPU-b"): forward, ("GPU-b", "GPU-a"): backward}
        fake = types.SimpleNamespace(
            NVML_P2P_STATUS_OK=0,
            nvmlInit=lambda: None,
            nvmlShutdown=lambda: None,
            nvmlDeviceGetHandleByUUID=lambda u: u,
            nvmlDeviceGetP2PStatus=lambda a, b, cap: status[(a, b)],
        )
        return patch.dict("sys.modules", {"pynvml": fake})

    def test_ok_means_peer_access(self):
        with self._fake(0):
            self.assertTrue(ph._nvml_peer_access("GPU-a", "GPU-b"))

    def test_chipset_not_supported_means_no_peer_access(self):
        with self._fake(1):
            self.assertFalse(ph._nvml_peer_access("GPU-a", "GPU-b"))

    def test_one_direction_is_peer_access_on_both_ranks(self):
        # Rank 0 asks (a, b), rank 1 asks (b, a): both must see the same answer.
        with self._fake(0, 1):
            self.assertTrue(ph._nvml_peer_access("GPU-a", "GPU-b"))
            self.assertTrue(ph._nvml_peer_access("GPU-b", "GPU-a"))

    def test_nvml_failure_is_unknown(self):
        def boom(*a):
            raise RuntimeError("no nvml")

        with self._fake(0):
            import sys

            sys.modules["pynvml"].nvmlInit = boom
            self.assertIsNone(ph._nvml_peer_access("GPU-a", "GPU-b"))

    def test_unknown_without_visible_peer_counts_as_peer_access(self):
        with (
            patch.object(ph, "_nvml_peer_access", return_value=None),
            patch.object(ph.torch.cuda, "device_count", return_value=0),
        ):
            self.assertTrue(ph._has_peer_access("GPU-a", "GPU-b", torch.device("cpu")))


# --- Both ranks must reach the same decision -----------------------------------
# Two real processes over gloo (the CPU group the setup runs on). In each case one
# rank's inputs are faked; both ranks must return the same result, and neither may
# wait for the other: the gloo timeout is short, so a rank left waiting fails the
# case instead of hanging it.

_JOIN_TIMEOUT_SECONDS = 120
_UUIDS = ("GPU-rank0", "GPU-rank1")


class _FakeOps:
    """Host-only stand-in for the JIT ops: setup steps can be made to fail."""

    def __init__(self, fail):
        self.fail = fail
        self.registered = []

    def _maybe_fail(self, step):
        if step in self.fail:
            raise RuntimeError(f"injected {step} failure")

    def buffer_size(self, *a):
        self._maybe_fail("build")
        return 4096

    def gather_buffer_size(self, *a):
        self._maybe_fail("build_gather")
        return 4096

    def register_host(self, host, size):
        self.registered.append(host)
        self._maybe_fail(f"register_{len(self.registered)}")
        return host

    def unregister_host(self, host):
        pass


def _patches(rank, case, fake_ops):
    """Per-rank fakes for ``case``; the CPU stands in for the GPU. Rank 1 is the
    rank that sees things differently."""
    odd = rank == 1
    nvml = False  # NVML: no peer access
    visible = 0
    if odd and case == "peer_access_on_one_rank":
        nvml = True
    elif odd and case in ("nvml_unknown_on_one_rank", "peer_check_raises_on_one_rank"):
        nvml = None  # NVML cannot tell: the CUDA fallback runs, the peer is not visible
    if odd and case == "peer_check_raises_on_one_rank":
        visible = RuntimeError("injected CUDA failure")

    stack = contextlib.ExitStack()
    for target, name, kw in (
        (ph, "_device_uuid", {"return_value": _UUIDS[rank]}),
        (ph, "_nvml_peer_access", {"return_value": nvml}),
        (ph.torch.cuda, "device_count", {"side_effect": [visible]}),
        (ph.torch.cuda, "is_available", {"return_value": True}),
        (ph.torch.version, "hip", {"new": None}),
        (ph.torch.cuda, "device", {"new": contextlib.nullcontext}),
    ):
        stack.enter_context(patch.object(target, name, **kw))
    stack.enter_context(
        envs.SGLANG_ENABLE_PINNED_HOST_ALLREDUCE.override(
            not (odd and case == "env_off_on_one_rank")
        )
    )
    for name in (
        "buffer_size",
        "gather_buffer_size",
        "register_host",
        "unregister_host",
    ):
        stack.enter_context(patch.object(ops, name, getattr(fake_ops, name)))
    return stack


def _rank_failures(rank, case):
    # Setup steps that fail on rank 1 only, by case.
    if rank != 1:
        return set()
    return {
        "build_fails_on_one_rank": {"build"},
        "register_fails_on_one_rank": {"register_1"},
        "second_segment_fails_on_one_rank": {"register_2"},
        "gather_build_fails_on_one_rank": {"build_gather"},
    }.get(case, set())


def _run_case(rank, case):
    fake_ops = _FakeOps(_rank_failures(rank, case))
    with _patches(rank, case, fake_ops):
        ar, ag = ph.create_pinned_host_comms(
            group_name="tp",
            world_size=2,
            cpu_group=dist.group.WORLD,
            device=torch.device("cpu"),
        )
        result = (
            ar is not None,
            ar is not None and ar._large is not None,
            ag is not None,
        )
        for comm in (ar, ag):
            if comm is not None:
                comm.close()
    # The next startup step's collective: only reached together if nothing waits.
    dist.barrier()
    return result


def _worker(rank, port, cases, out):
    dist.init_process_group(
        backend="gloo",
        init_method=f"tcp://127.0.0.1:{port}",
        rank=rank,
        world_size=2,
        timeout=timedelta(seconds=20),
    )
    try:
        for case in cases:
            try:
                out.put((rank, case, _run_case(rank, case)))
            except Exception as e:
                # A rank left waiting times out here; later cases are not trusted.
                out.put((rank, case, f"error: {e!r}"))
                break
    finally:
        dist.destroy_process_group()


def _run(cases):
    """{case: {rank: result}}, both ranks running every case in order."""
    context = multiprocessing.get_context("spawn")
    out = context.Queue()
    port = get_open_port()
    procs = [
        context.Process(target=_worker, args=(rank, port, list(cases), out))
        for rank in range(2)
    ]
    for p in procs:
        p.start()
    results = {case: {} for case in cases}
    try:
        for _ in range(2 * len(cases)):
            rank, case, result = out.get(timeout=_JOIN_TIMEOUT_SECONDS)
            results[case][rank] = result
    except Exception:
        pass  # a missing result fails its case below
    finally:
        for p in procs:
            p.join(timeout=_JOIN_TIMEOUT_SECONDS)
            if p.is_alive():
                p.kill()
    return results


class TestBothRanksAgree(CustomTestCase):
    """(all-reduce on, its large-message path on, all-gather on) per case."""

    CASES = {
        # Positive control: no peer access on either rank, every step works.
        "all_ok": (True, True, True),
        # Selection inputs that one rank can see differently.
        "peer_access_on_one_rank": (False, False, False),
        "peer_check_raises_on_one_rank": (False, False, False),
        "nvml_unknown_on_one_rank": (False, False, False),
        "env_off_on_one_rank": (False, False, False),
        # Failures after the selection, on one rank only.
        # The all-reduce's setup fails on one rank: both drop it; the all-gather
        # has its own segment and stays.
        "build_fails_on_one_rank": (False, False, True),
        "register_fails_on_one_rank": (False, False, True),
        # The all-reduce's own segment works; the second one (its large-message
        # all-gather) fails on one rank: both drop the large path only.
        "second_segment_fails_on_one_rank": (True, False, True),
        "gather_build_fails_on_one_rank": (True, False, False),
    }

    def test_cases(self):
        all_results = _run(self.CASES)
        for case, expected in self.CASES.items():
            with self.subTest(case=case):
                results = all_results[case]
                self.assertEqual(sorted(results), [0, 1], results)
                self.assertEqual(results[0], results[1], results)
                self.assertEqual(results[0], expected, results)


if __name__ == "__main__":
    unittest.main()
