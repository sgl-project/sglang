"""Unit tests for the pinned-host collectives' selection and size rules.

These decide silently whether a reduction reaches the pinned-host kernels or
falls back to NCCL, so they are worth pinning down without GPUs.
"""

import unittest
from unittest.mock import patch

import torch

from sglang.srt.distributed.device_communicators import pinned_host_all_reduce as ph
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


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


if __name__ == "__main__":
    unittest.main()
