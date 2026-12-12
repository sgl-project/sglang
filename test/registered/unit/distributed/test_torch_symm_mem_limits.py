"""Per-device limits of the torch symm-mem all-reduce: the size cutoff below
which all_reduce() takes the fast path, and the size at which it switches from
multimem to two-shot."""

import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import torch

import sglang
from sglang.srt.distributed.device_communicators import torch_symm_mem
from sglang.srt.distributed.device_communicators.all_reduce_utils import (
    TORCH_SYMM_MEM_ALL_REDUCE_MAX_SIZES,
    MiB,
)
from sglang.srt.distributed.device_communicators.torch_symm_mem import (
    TorchSymmMemCommunicator,
)
from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


def _communicator(capability, world_size, *, inkling_custom_ar=False):
    """Run __init__ on CPU with the device and rendezvous mocked out."""
    symm = MagicMock()
    symm.empty.side_effect = lambda n, device, dtype: torch.zeros(1, dtype=dtype)
    symm.rendezvous.return_value = MagicMock(multicast_ptr=1)
    with (
        patch.object(torch_symm_mem, "torch_symm_mem_available", True),
        patch.object(torch_symm_mem, "torch_symm_mem", symm, create=True),
        patch.object(torch_symm_mem.torch.cuda, "set_device"),
        patch.object(
            torch_symm_mem.torch.cuda,
            "get_device_capability",
            return_value=capability,
        ),
        patch.object(torch_symm_mem.dist, "get_world_size", return_value=world_size),
        envs.SGLANG_OPT_USE_INKLING_CUSTOM_AR.override(inkling_custom_ar),
        envs.SGLANG_OPT_USE_INKLING_FUSED_AR_SCONV.override(False),
        patch.object(torch_symm_mem, "get_exec", return_value=MagicMock()) as ex,
    ):
        ex.return_value.comm.enable_scattered_sconv = False
        comm = TorchSymmMemCommunicator(MagicMock(group_name="g"), "cpu")
    assert not comm.disabled
    comm.buffer = torch.zeros(2 * MiB, dtype=torch.bfloat16)
    return comm


def _bf16(n_bytes):
    # A stride-0 view: the eligibility checks only read numel, dtype and device.
    return torch.zeros(1, dtype=torch.bfloat16).expand(n_bytes // 2)


class TestTorchSymmMemLimits(CustomTestCase):
    def test_sm103_tp4_cutoff(self):
        comm = _communicator((10, 3), 4)
        self.assertEqual(comm.max_size, 64 * MiB)
        self.assertEqual(comm.all_reduce_max_size, 32 * MiB)
        self.assertTrue(comm.should_torch_symm_mem_allreduce(_bf16(32 * MiB - 4)))
        self.assertFalse(comm.should_torch_symm_mem_allreduce(_bf16(32 * MiB)))
        self.assertIsNone(comm.all_reduce(_bf16(32 * MiB)))
        # The buffer keeps its size for callers that stage into it directly.
        self.assertTrue(comm.fits_buffer(_bf16(32 * MiB)))

    def test_sm103_tp4_cutoff_below_enlarged_buffer(self):
        comm = _communicator((10, 3), 4, inkling_custom_ar=True)
        self.assertEqual(comm.max_size, 256 * MiB)
        self.assertEqual(comm.all_reduce_max_size, 32 * MiB)
        self.assertTrue(comm.fits_buffer(_bf16(192 * MiB)))
        self.assertFalse(comm.should_torch_symm_mem_allreduce(_bf16(192 * MiB)))

    def test_other_devices_and_world_sizes_unchanged(self):
        for capability in ((9, 0), (10, 0), (10, 3)):
            sizes = TORCH_SYMM_MEM_ALL_REDUCE_MAX_SIZES[capability[0]]
            for world_size, size in sizes.items():
                if capability == (10, 3) and world_size == 4:
                    continue
                with self.subTest(capability=capability, world_size=world_size):
                    comm = _communicator(capability, world_size)
                    self.assertEqual(comm.max_size, size)
                    self.assertEqual(comm.all_reduce_max_size, size)

    def test_limits_computed_once(self):
        comm = _communicator((10, 3), 4)
        with patch.object(torch_symm_mem, "_device_entry", side_effect=AssertionError):
            self.assertTrue(comm.should_torch_symm_mem_allreduce(_bf16(1024)))
            self.assertTrue(comm.fits_buffer(_bf16(1024)))
            ops = MagicMock()
            with patch.object(torch_symm_mem.torch, "ops", ops):
                comm.all_reduce(torch.zeros(32, dtype=torch.bfloat16))

    def _kernel(self, comm, n_bytes):
        ops = MagicMock()
        with patch.object(torch_symm_mem.torch, "ops", ops):
            comm.all_reduce(torch.zeros(n_bytes // 2, dtype=torch.bfloat16))
        called = [name for name, _, _ in ops.symm_mem.mock_calls]
        self.assertEqual(len(called), 1)
        return called[0].removesuffix("_all_reduce_")

    def test_kernel_choice(self):
        cases = (
            # SM103 TP4: multimem below 1 MiB, two-shot from 1 MiB on.
            ((10, 3), 4, 64, "multimem"),
            ((10, 3), 4, MiB - 4, "multimem"),
            ((10, 3), 4, MiB, "two_shot"),
            ((10, 3), 4, 2 * MiB, "two_shot"),
            # Everything else is unchanged.
            ((10, 3), 8, 2 * MiB, "multimem"),
            ((10, 0), 4, 2 * MiB, "multimem"),
            ((9, 0), 8, 2 * MiB, "multimem"),
            ((10, 0), 2, 64, "two_shot"),
            ((10, 3), 2, 64, "two_shot"),
        )
        for capability, world_size, n_bytes, expected in cases:
            with self.subTest(
                capability=capability, world_size=world_size, n_bytes=n_bytes
            ):
                comm = _communicator(capability, world_size)
                self.assertEqual(self._kernel(comm, n_bytes), expected)

    def test_two_shot_threshold(self):
        self.assertEqual(_communicator((10, 3), 4).two_shot_min_numel, MiB // 2)
        # No entry: multimem for every input that fits the buffer.
        comm = _communicator((10, 0), 4)
        self.assertEqual(comm.two_shot_min_numel, comm.max_size // 2)
        self.assertEqual(_communicator((10, 0), 2).two_shot_min_numel, 0)

    def test_minor_entry_overrides_major(self):
        table = {10: [4, 6, 8], (10, 3): [6, 8]}
        with patch.object(TorchSymmMemCommunicator, "_WORLD_SIZES_MULTIMEM", table):
            self.assertEqual(_communicator((10, 3), 4).two_shot_min_numel, 0)
            self.assertEqual(self._kernel(_communicator((10, 3), 4), 64), "two_shot")
            self.assertEqual(self._kernel(_communicator((10, 0), 4), 64), "multimem")

    def test_direct_buffer_callers_skip_the_all_reduce_limits(self):
        # Inkling runs its own kernels on comm.buffer and gates on the buffer
        # alone, so neither the cutoff nor the kernel tables reach it.
        root = Path(sglang.__file__).parent
        for path in (
            "kernels/ops/communication/inkling2_comm.py",
            "srt/models/inkling_common/kernels/comm.py",
        ):
            source = (root / path).read_text()
            with self.subTest(path=path):
                self.assertIn("fits_buffer(", source)
                for name in (
                    "should_torch_symm_mem_allreduce",
                    "all_reduce_max_size",
                    "two_shot_min_numel",
                    "TWO_SHOT_MIN_BYTES",
                    "_WORLD_SIZES_MULTIMEM",
                ):
                    self.assertNotIn(name, source)


if __name__ == "__main__":
    unittest.main()
