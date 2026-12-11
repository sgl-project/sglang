"""Per-device limits of the torch symm-mem all-reduce: the size cutoff below
which all_reduce() takes the fast path, and its multimem / two-shot choice."""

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
    comm.buffer = torch.zeros(1 << 16, dtype=torch.bfloat16)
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

    def test_kernel_choice(self):
        cases = (
            ((10, 3), 4, "multimem_all_reduce_"),
            ((10, 0), 4, "multimem_all_reduce_"),
            ((9, 0), 8, "multimem_all_reduce_"),
            ((10, 0), 2, "two_shot_all_reduce_"),
        )
        for capability, world_size, expected in cases:
            with self.subTest(capability=capability, world_size=world_size):
                comm = _communicator(capability, world_size)
                ops = MagicMock()
                with patch.object(torch_symm_mem.torch, "ops", ops):
                    comm.all_reduce(torch.zeros(32, dtype=torch.bfloat16))
                called = [name for name, _, _ in ops.symm_mem.mock_calls]
                self.assertEqual(called, [expected])

    def test_minor_entry_overrides_major(self):
        table = {10: [4, 6, 8], (10, 3): [6, 8]}
        with patch.object(TorchSymmMemCommunicator, "_WORLD_SIZES_MULTIMEM", table):
            self.assertFalse(_communicator((10, 3), 4).use_multimem)
            self.assertTrue(_communicator((10, 0), 4).use_multimem)

    def test_direct_buffer_callers_skip_the_all_reduce_limits(self):
        # Inkling runs its own kernels on comm.buffer and gates on the buffer
        # alone, so neither the cutoff nor the kernel table reaches it.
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
                    "use_multimem",
                    "_WORLD_SIZES_MULTIMEM",
                ):
                    self.assertNotIn(name, source)


if __name__ == "__main__":
    unittest.main()
