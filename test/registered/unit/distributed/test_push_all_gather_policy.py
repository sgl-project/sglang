"""When the TP group's push all-gather is built, and which gathers it takes."""

import unittest
from unittest.mock import patch

import torch

from sglang.kernels.ops.communication import push_all_gather as kernel
from sglang.srt.distributed.device_communicators import push_all_gather as pag
from sglang.srt.distributed.parallel_state import GroupCoordinator
from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, stage="base-a", runner_config="cpu")

CUDA = torch.device("cuda", 0)


class _Arch:
    def __init__(self, major: int) -> None:
        self.major = major
        self.name = f"SM{major}0"

    def is_sm(self, major: int, minor=None) -> bool:
        return major == self.major


def _reason(*, world_size=8, device=CUDA, backend="nccl", major=10):
    with (
        patch.object(pag, "current_arch", return_value=_Arch(major)),
        patch.object(pag, "is_hip", return_value=False),
    ):
        return pag.push_all_gather_unavailable_reason(
            world_size=world_size, device=device, backend=backend
        )


class TestWhenItIsBuilt(CustomTestCase):
    def test_sm100_tp_with_an_instantiated_world_size_qualifies(self):
        for world_size in (4, 8, 16):
            self.assertIsNone(_reason(world_size=world_size))

    def test_every_other_condition_falls_back_to_nccl(self):
        self.assertIn("world size 2", _reason(world_size=2))
        self.assertIn("world size 32", _reason(world_size=32))
        self.assertIn("not a CUDA GPU", _reason(device=torch.device("cpu")))
        for major in (9, 12):
            self.assertIn("SM100-family", _reason(major=major))
        self.assertIn("dynamic membership", _reason(backend="mooncake"))
        with envs.SGLANG_DISABLE_PUSH_ALL_GATHER.override(True):
            self.assertEqual(_reason(), "SGLANG_DISABLE_PUSH_ALL_GATHER=1")

    def test_table_covers_exactly_the_compiled_world_sizes(self):
        # a size missing from the kernel would fail to build on every server
        self.assertEqual(tuple(pag.MAX_GATHERED_BYTES), kernel.WORLD_SIZES)

    def test_ranks_agree_on_the_first_reason_and_the_narrowest_grid(self):
        """Block b waits on block b of every peer: a rank that skips the kernel, or
        launches a different grid, would leave its peers spinning."""

        def gather(votes):
            def all_gather_object(out, _mine, group):
                out[:] = votes

            return patch.object(pag.dist, "all_gather_object", all_gather_object)

        with (
            patch.object(pag.dist, "get_world_size", return_value=3),
            gather([(None, 132), ("no NVLink", 0), ("no SM100", 0)]),
        ):
            self.assertEqual(pag._agree(None, None, 132), ("rank 1: no NVLink", 0))
        with (
            patch.object(pag.dist, "get_world_size", return_value=3),
            gather([(None, 132), (None, 96), (None, 132)]),
        ):
            self.assertEqual(pag._agree(None, None, 132), (None, 96))


class _FakeCuda(torch.Tensor):
    """A host tensor that reports CUDA, so ``fits`` sees its other properties."""

    @property
    def is_cuda(self) -> bool:
        return True


def _cuda(t: torch.Tensor) -> torch.Tensor:
    return torch.Tensor._make_subclass(_FakeCuda, t)


def _comm(world_size: int) -> pag.PushAllGather:
    comm = object.__new__(pag.PushAllGather)
    comm.world_size = world_size
    comm.max_shard_bytes = pag.MAX_GATHERED_BYTES[world_size] // world_size
    return comm


def _pair(world_size: int, nbytes: int, dtype=torch.uint8):
    shard = torch.empty(nbytes, dtype=torch.uint8).view(dtype)
    out = torch.empty(world_size * nbytes, dtype=torch.uint8).view(dtype)
    return _cuda(out), _cuda(shard)


class TestWhichGathersFit(CustomTestCase):
    def setUp(self):
        super().setUp()
        # Earlier tests in the same process may leave CUDA as the default device.
        self.enterContext(torch.device("cpu"))

    def test_size_bounds(self):
        for world_size in (4, 8, 16):
            comm = _comm(world_size)
            top = comm.max_shard_bytes
            self.assertTrue(comm.fits(*_pair(world_size, 16)))
            self.assertTrue(comm.fits(*_pair(world_size, top)))
            self.assertFalse(comm.fits(*_pair(world_size, top + 16)))
            self.assertFalse(comm.fits(*_pair(world_size, 8)))
            self.assertFalse(comm.fits(*_pair(world_size, 24)))
            self.assertFalse(comm.fits(*_pair(world_size, 0)))
            # the shard must fit the slot the buffer gives it
            self.assertGreaterEqual(pag.slot_bytes_for(world_size), top)

    def test_layout_and_placement(self):
        comm = _comm(8)
        out, shard = _pair(8, 4096, torch.bfloat16)
        self.assertTrue(comm.fits(out, shard))
        self.assertFalse(comm.fits(out.view(torch.int16), shard))
        self.assertFalse(comm.fits(out[: out.numel() - 8], shard))
        self.assertFalse(
            comm.fits(out, _cuda(torch.empty(2048, 2, dtype=torch.bfloat16)[:, 0]))
        )
        wide = _cuda(torch.empty(2 * out.numel(), dtype=torch.bfloat16))
        self.assertFalse(comm.fits(wide[::2], shard))
        raw = torch.empty(4096 + 16, dtype=torch.uint8)
        misaligned = _cuda(raw[8 : 8 + 4096].view(torch.bfloat16))
        self.assertFalse(comm.fits(out, misaligned))
        host = torch.empty(2048, dtype=torch.bfloat16)
        self.assertFalse(comm.fits(torch.empty(8 * 2048, dtype=torch.bfloat16), host))

    def test_group_without_it_reports_nccl(self):
        group = GroupCoordinator.__new__(GroupCoordinator)
        group.push_all_gather = None
        out, shard = _pair(8, 4096)
        self.assertFalse(group.uses_push_all_gather(out, shard))


class TestLaunchWidth(CustomTestCase):
    def test_one_block_per_64_vectors_up_to_the_cap(self):
        self.assertEqual(kernel.num_blocks_for(16, 132), 1)
        self.assertEqual(kernel.num_blocks_for(64 * 16, 132), 1)
        self.assertEqual(kernel.num_blocks_for(64 * 16 + 16, 132), 2)
        self.assertEqual(kernel.num_blocks_for(32 << 20, 132), 132)
        self.assertEqual(kernel.num_blocks_for(32 << 20, 96), 96)

    def test_buffers_stay_page_aligned(self):
        for world_size in (4, 8, 16):
            # slots and the flag plane after the two phases start on 4 KB pages
            self.assertEqual(pag.slot_bytes_for(world_size) % 4096, 0)
        self.assertLessEqual(pag.MAX_BLOCKS, pag.FLAG_SLOTS)


if __name__ == "__main__":
    unittest.main()
