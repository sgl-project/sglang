"""Muse Spark's peer-memory paths (MoE dynamic guests, SP expert buffers) turn on
on every TP rank of the group or on none."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
import torch.distributed._symmetric_memory as symm_mem

from sglang.srt.layers.muse_spark import muse_spark_dynamic_guests as guests
from sglang.srt.layers.muse_spark import muse_spark_sp_experts as sp
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class _Group:
    """A one-host TP8 group (hashable, as `tp_group_on_one_host` caches on it)."""

    world_size = 8

    def __init__(self, rank: int):
        self.rank_in_group, self.cpu_group = rank, object()


class TestMuseSparkDynamicGuests(unittest.TestCase):
    def _prepare(
        self,
        *,
        rank: int,
        no_peer_access=(),
        enable_p2p_check=False,
        enable_memory_saver=False,
        one_visible_device=False,
        other_ranks_agree=True,
        collectives=None,
    ):
        """Run the setup on ``rank`` of a one-host TP8 group on GPUs ``GPU-0..7``:
        pairs in ``no_peer_access`` lack P2P and ``other_ranks_agree`` is the other
        ranks' vote. ``one_visible_device`` shows each rank only its own GPU, as
        cuda:0. The collectives the rank calls are appended to ``collectives``."""
        collectives = [] if collectives is None else collectives
        layer = SimpleNamespace(
            use_fused_w4a16=True, global_num_experts=256, num_local_experts=32
        )
        group = _Group(rank)
        # local device index -> physical GPU
        physical = [rank] if one_visible_device else list(range(8))

        def gather(out, obj, group):
            collectives.append("all_gather_object")
            out[:] = [f"GPU-{i}" for i in range(8)]

        def all_reduce(t, op, group):
            collectives.append("all_reduce")
            t.fill_(min(int(t.item()), int(other_ranks_agree)))

        def pair(pairs):
            return lambda a, b: {physical[a], physical[b]} not in pairs

        with (
            patch(
                "sglang.srt.runtime_context.get_parallel",
                return_value=SimpleNamespace(
                    tp_group=group, nnodes=1, enable_p2p_check=enable_p2p_check
                ),
            ),
            patch(
                "sglang.srt.runtime_context.get_exec",
                return_value=SimpleNamespace(
                    features=SimpleNamespace(enable_memory_saver=enable_memory_saver)
                ),
            ),
            patch.object(
                torch._C,
                "_accelerator_getAllocatorSettings",
                return_value="",
                create=True,
            ),
            patch.object(
                guests.torch.cuda,
                "current_device",
                return_value=physical.index(rank),
            ),
            patch.object(guests.torch.cuda, "device_count", return_value=len(physical)),
            patch.object(
                guests.torch.cuda,
                "get_device_properties",
                side_effect=lambda i: SimpleNamespace(uuid=f"GPU-{physical[i]}"),
            ),
            patch.object(
                guests.torch.cuda,
                "can_device_access_peer",
                side_effect=pair(no_peer_access),
            ),
            patch.object(guests.dist, "all_gather_object", side_effect=gather),
            patch.object(guests.dist, "all_reduce", side_effect=all_reduce),
        ):
            guests.maybe_prepare_dynamic_guests([layer])
        return hasattr(layer, "dynamic_guest_setup")

    def test_guests_need_peer_access_across_the_whole_group(self):
        """A GPU pair without P2P (PCIe, VMs) cannot open CUDA IPC handles: guests
        stay off on every rank, including ranks whose own peers are all reachable."""
        self.assertTrue(self._prepare(rank=0))
        self.assertFalse(self._prepare(rank=3, no_peer_access=[{3, 5}]))
        self.assertFalse(self._prepare(rank=0, other_ranks_agree=False))

    def test_every_rank_makes_the_same_collectives(self):
        """Ranks that find different peers still make the same collective calls in
        the same order, or the vote hangs; --enable-p2p-check and --enable-memory-saver
        (whose VMM weights CUDA IPC cannot map) keep guests off on every rank before
        any collective."""
        for options in ({}, {"enable_p2p_check": True}, {"enable_memory_saver": True}):
            calls = []
            for rank in range(8):
                calls.append([])
                self._prepare(
                    rank=rank,
                    no_peer_access=[{3, 5}],
                    collectives=calls[-1],
                    **options,
                )
            with self.subTest(**options):
                expected = [] if options else ["all_gather_object", "all_reduce"]
                self.assertEqual(calls, [expected] * 8)
        # The probed check is not available here: guests stay off even with full P2P.
        self.assertFalse(self._prepare(rank=0, enable_p2p_check=True))
        self.assertFalse(self._prepare(rank=0, enable_memory_saver=True))

    def test_unseen_peer_gpus_keep_guests_off(self):
        """With one visible device per process every rank is cuda:0 and cannot check
        its peers' GPUs, so guests stay off instead of trusting the device index."""
        self.assertFalse(self._prepare(rank=2, one_visible_device=True))


class TestMuseSparkSPExperts(unittest.TestCase):
    def _prepare(self, *, local_alloc_ok: bool, peers_alloc_ok: bool):
        """Run ``prepare`` on one rank of a TP8 group; returns its result, the votes
        it cast and the rendezvous it entered."""
        group = SimpleNamespace(
            world_size=8,
            rank_in_group=0,
            cpu_group=object(),
            device_group=SimpleNamespace(group_name="tp"),
        )
        votes, rendezvous = [], MagicMock()

        def all_reduce(t, op=None, group=None):
            votes.append((int(t.item()), group))
            t.fill_(min(int(t.item()), int(peers_alloc_ok)))

        def empty(shape, dtype, device):
            if not local_alloc_ok:
                raise torch.OutOfMemoryError("CUDA out of memory")
            return torch.empty(shape, dtype=dtype)

        with (
            torch.device("meta"),  # The model loader sets a non-CPU default device.
            patch.dict(sp._state, clear=True),
            patch.object(sp, "max_tokens", return_value=64),
            patch(
                "sglang.srt.layers.muse_spark.muse_spark_dynamic_guests"
                ".tp_group_on_one_host",
                return_value=True,
            ),
            patch.object(symm_mem, "empty", side_effect=empty),
            patch.object(symm_mem, "rendezvous", rendezvous),
            patch.object(torch.distributed, "all_reduce", side_effect=all_reduce),
        ):
            result = sp.prepare(group, torch.device("cpu"), hidden=64)
        return result, votes, rendezvous, group

    def test_no_rank_waits_alone_in_rendezvous(self):
        """A rank that fails to allocate its symmetric buffers used to fall back
        while its peers waited for it in rendezvous: every rank now votes first,
        and none enters rendezvous unless all allocated."""
        for local_ok, peers_ok in ((False, True), (True, False)):
            with self.subTest(local_alloc_ok=local_ok, peers_alloc_ok=peers_ok):
                result, votes, rendezvous, group = self._prepare(
                    local_alloc_ok=local_ok, peers_alloc_ok=peers_ok
                )
                self.assertIsNone(result)
                self.assertEqual(votes, [(int(local_ok), group.cpu_group)])
                rendezvous.assert_not_called()


if __name__ == "__main__":
    unittest.main()
