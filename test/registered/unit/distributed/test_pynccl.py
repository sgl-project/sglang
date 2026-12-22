"""Unit tests for PyNccl communicator state transitions."""

import unittest
from unittest.mock import Mock, patch

import torch

from sglang.srt.distributed.device_communicators import pynccl
from sglang.srt.distributed.device_communicators.pynccl import PyNcclCommunicator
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

    def test_all_to_all_splits_shaped_tensors_by_element(self):
        """Each peer must receive exactly its chunk, including trailing dimensions."""
        comm = self.make_available_communicator(disabled=False)
        comm.device = torch.device("cpu")
        comm.world_size = 2
        comm.nccl = Mock()
        comm.comm = None
        source = torch.arange(24, dtype=torch.float32).view(4, 2, 3)
        dest = torch.empty_like(source)
        with patch.object(comm, "_resolve_stream", return_value=Mock(cuda_stream=0)):
            comm.all_to_all_single(dest, source)

        for op, tensor in ((comm.nccl.ncclSend, source), (comm.nccl.ncclRecv, dest)):
            chunks = tensor.chunk(comm.world_size)
            self.assertEqual(
                [(c.args[0].value, c.args[1], c.args[3]) for c in op.call_args_list],
                [(part.data_ptr(), part.numel(), i) for i, part in enumerate(chunks)],
            )


if __name__ == "__main__":
    unittest.main()
