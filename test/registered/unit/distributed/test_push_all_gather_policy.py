"""When the TP group's push all-gather is built, and which gathers it takes."""

import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.kernels.ops.communication import push_all_gather as kernel
from sglang.srt.distributed.device_communicators import push_all_gather as pag
from sglang.srt.distributed.parallel_state import GroupCoordinator
from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

CUDA = torch.device("cuda", 0)


class _Arch:
    def __init__(self, major: int, minor: int) -> None:
        self.major = major
        self.minor = minor
        self.name = f"SM{major}{minor}"

    def is_sm(self, major: int, minor=None) -> bool:
        return major == self.major and minor in (None, self.minor)


def _reason(
    *, world_size=8, device=CUDA, backend="nccl", symm_mem_enabled=False, sm=(10, 0)
):
    with (
        patch.object(pag, "current_arch", return_value=_Arch(*sm)),
        patch.object(pag, "is_hip", return_value=False),
    ):
        return (
            pag._group_reason(
                world_size=world_size,
                device=device,
                backend=backend,
                symm_mem_enabled=symm_mem_enabled,
            )
            or pag._rank_reason()
        )


class TestWhenItIsBuilt(CustomTestCase):
    def test_sm100_and_sm103_tp_with_an_instantiated_world_size_qualifies(self):
        for sm in ((10, 0), (10, 3)):
            for world_size in (4, 8, 16):
                self.assertIsNone(_reason(world_size=world_size, sm=sm))

    def test_every_other_condition_falls_back_to_nccl(self):
        self.assertIn("world size 2", _reason(world_size=2))
        self.assertIn("world size 32", _reason(world_size=32))
        self.assertIn("not a CUDA GPU", _reason(device=torch.device("cpu")))
        # SM107 is SM10x too, but the cap and grid were tuned on SM100 / SM103 only
        for sm in ((9, 0), (10, 7), (12, 0)):
            self.assertIn("not an SM100 or SM103", _reason(sm=sm))
        self.assertIn("dynamic membership", _reason(backend="mooncake"))
        self.assertIn("--enable-symm-mem", _reason(symm_mem_enabled=True))
        with envs.SGLANG_DISABLE_PUSH_ALL_GATHER.override(True):
            self.assertEqual(_reason(), "SGLANG_DISABLE_PUSH_ALL_GATHER=1")

    def test_other_gpus_neither_build_nor_allocate(self):
        """Off SM100 / SM103 (or on ROCm) the group must keep its old path: no JIT
        build, no symmetric memory, and on ROCm not even a vote."""
        votes = []

        def all_gather_object(out, mine, group):
            votes.append(mine)
            out[:] = [mine] * len(out)

        for hip, sm in (
            (False, (9, 0)),
            (False, (10, 7)),
            (False, (12, 0)),
            (True, (9, 0)),
        ):
            votes.clear()
            with (
                patch.object(pag, "current_arch", return_value=_Arch(*sm)),
                patch.object(pag, "is_hip", return_value=hip),
                patch.object(pag.dist, "get_world_size", return_value=8),
                patch.object(pag.dist, "all_gather_object", all_gather_object),
                patch.object(pag, "max_resident_blocks") as build,
                patch.object(pag, "is_symm_workspace_supported") as symm,
                patch.object(pag, "SymmetricBuffer") as alloc,
            ):
                comm = pag.PushAllGather.create(
                    group=None,
                    device=CUDA,
                    rank=0,
                    world_size=8,
                    backend="nccl",
                    symm_mem_enabled=False,
                    group_name="tp",
                )
            self.assertIsNone(comm)
            build.assert_not_called()
            symm.assert_not_called()
            alloc.assert_not_called()
            self.assertEqual(len(votes), 0 if hip else 1)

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


def _comm(world_size: int) -> pag.PushAllGather:
    # the real constructor, with the symmetric allocation replaced by CPU slabs
    slabs = [torch.zeros(1, dtype=torch.uint8) for _ in range(world_size)]
    with patch.object(pag, "SymmetricBuffer") as buffer:
        buffer.return_value.slabs = slabs
        return pag.PushAllGather(
            group=None,
            device=torch.device("cpu"),
            rank=0,
            world_size=world_size,
            max_blocks=pag.MAX_BLOCKS,
        )


def _pair(world_size: int, nbytes: int, dtype=torch.uint8):
    shard = torch.empty(nbytes, dtype=torch.uint8).view(dtype)
    out = torch.empty(world_size * nbytes, dtype=torch.uint8).view(dtype)
    return out, shard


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

    def test_rank_local_layout_does_not_change_the_path(self):
        """Block b waits on block b of every peer, so a property that can differ
        between ranks (an offset, a stride or the device) must not pick the path."""
        comm = _comm(8)
        out, shard = _pair(8, 4096, torch.bfloat16)
        self.assertTrue(comm.fits(out, shard))
        strided = torch.empty(2048, 2, dtype=torch.bfloat16)[:, 0]
        self.assertTrue(comm.fits(out, strided))
        wide = torch.empty(2 * out.numel(), dtype=torch.bfloat16)
        self.assertTrue(comm.fits(wide[::2], shard))
        raw = torch.empty(4096 + 16, dtype=torch.uint8)
        self.assertTrue(comm.fits(out, raw[8 : 8 + 4096].view(torch.bfloat16)))
        self.assertTrue(comm.fits(out.to("meta"), shard))
        self.assertFalse(comm.fits(out.view(torch.int16), shard))
        self.assertFalse(comm.fits(out[: out.numel() - 8], shard))

    def test_group_without_it_reports_nccl(self):
        group = SimpleNamespace(push_all_gather=None)
        out, shard = _pair(8, 4096)
        self.assertFalse(GroupCoordinator.uses_push_all_gather(group, out, shard))


class TestKernelLayout(CustomTestCase):
    def test_flag_slots_match_the_kernel(self):
        # the flag plane is laid out by Python and indexed by the kernel
        cuh = (
            Path(kernel.__file__).parents[2]
            / "jit/csrc/distributed/push_all_gather.cuh"
        ).read_text()
        self.assertIn(f"kPushAllGatherMaxBlocks = {pag.FLAG_SLOTS};", cuh)
        self.assertLessEqual(pag.MAX_BLOCKS, pag.FLAG_SLOTS)


if __name__ == "__main__":
    unittest.main()
