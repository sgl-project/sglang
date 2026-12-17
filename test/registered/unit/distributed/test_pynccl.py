"""Unit tests for PyNccl communicator state transitions and optional bindings."""

import ctypes
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sglang.srt.distributed.device_communicators import pynccl
from sglang.srt.distributed.device_communicators.pynccl import PyNcclCommunicator
from sglang.srt.distributed.device_communicators.pynccl_wrapper import (
    NCCLLibrary,
    ncclWaitSignalDesc_t,
)
from sglang.srt.distributed.utils import StatelessProcessGroup
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestPyNcclCommunicatorState(CustomTestCase):
    @staticmethod
    def make_unavailable_communicator():
        group = StatelessProcessGroup(rank=0, world_size=2, store=Mock())
        with patch.object(
            pynccl, "NCCLLibrary", side_effect=OSError("NCCL unavailable")
        ):
            return PyNcclCommunicator(group=group, device="cpu")

    @staticmethod
    def make_available_communicator(*, disabled: bool):
        communicator = PyNcclCommunicator.__new__(PyNcclCommunicator)
        communicator.available = True
        communicator.disabled = disabled
        return communicator

    def test_unavailable_communicator_cannot_be_enabled_explicitly(self):
        """Graph capture cannot activate an unavailable communicator."""
        communicator = self.make_unavailable_communicator()

        with self.assertRaisesRegex(RuntimeError, "unavailable PyNccl communicator"):
            with communicator.change_state(enable=True):
                self.fail("An unavailable communicator must not be enabled")

        self.assertFalse(communicator.available)
        self.assertTrue(communicator.disabled)

    def test_available_communicator_is_temporarily_enabled(self):
        communicator = self.make_available_communicator(disabled=True)

        with communicator.change_state(enable=True):
            self.assertTrue(communicator.available)
            self.assertFalse(communicator.disabled)

        self.assertTrue(communicator.available)
        self.assertTrue(communicator.disabled)

    def test_state_is_restored_after_exception(self):
        communicator = self.make_available_communicator(disabled=True)

        with self.assertRaisesRegex(RuntimeError, "capture failed"):
            with communicator.change_state(enable=True):
                self.assertTrue(communicator.available)
                self.assertFalse(communicator.disabled)
                raise RuntimeError("capture failed")

        self.assertTrue(communicator.available)
        self.assertTrue(communicator.disabled)


class _FakeFunction:
    """Accepts the restype / argtypes the binding assigns."""


def _fake_nccl_library(names):
    return SimpleNamespace(**{name: _FakeFunction() for name in names})


class TestNcclRmaBindings(CustomTestCase):
    _BASE = [func.name for func in NCCLLibrary.exported_functions]
    _SYMM = [func.name for func in NCCLLibrary.exported_functions_symm_mem]
    _RMA = [func.name for func in NCCLLibrary.exported_functions_rma]

    def _load(self, so_file, names):
        self.addCleanup(NCCLLibrary.path_to_library_cache.pop, so_file, None)
        self.addCleanup(NCCLLibrary.path_to_dict_mapping.pop, so_file, None)
        with patch.object(ctypes, "CDLL", return_value=_fake_nccl_library(names)):
            return NCCLLibrary(so_file)

    def test_rma_is_bound_only_when_every_symbol_exists(self):
        """A library that predates part of the RMA API (or lacks windows) must not
        report RMA support, so callers fall back instead of hitting a KeyError."""
        cases = {
            "complete": (self._BASE + self._SYMM + self._RMA, True),
            "no_wait_signal": (self._BASE + self._SYMM + self._RMA[:-1], False),
            "no_windows": (self._BASE + self._RMA, False),
            "no_rma": (self._BASE + self._SYMM, False),
        }
        for name, (symbols, supported) in cases.items():
            with self.subTest(name):
                lib = self._load(f"/fake/{name}/libnccl.so", symbols)
                self.assertEqual(lib.supports_rma, supported)
                self.assertEqual("ncclPutSignal" in lib._funcs, supported)
                self.assertEqual("ncclWaitSignal" in lib._funcs, supported)

    def test_wait_signal_desc_matches_nccl_header(self):
        """`ncclWaitSignalDesc_t` in nccl.h.in: four ints, in this order."""
        self.assertEqual(ctypes.sizeof(ncclWaitSignalDesc_t), 16)
        offsets = [
            getattr(ncclWaitSignalDesc_t, field).offset
            for field in ("opCnt", "peer", "sigIdx", "ctx")
        ]
        self.assertEqual(offsets, [0, 4, 8, 12])


if __name__ == "__main__":
    unittest.main()
