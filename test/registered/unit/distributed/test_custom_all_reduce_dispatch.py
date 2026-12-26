"""Unit tests for custom all-reduce dispatch on ROCm (no GPU, no server)."""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

import sglang.srt.distributed.device_communicators.custom_all_reduce as car
import sglang.srt.distributed.device_communicators.custom_all_reduce_v2 as car_v2
from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=5, stage="base-b", runner_config="1-gpu-small-amd")


class TestRocmCustomAllReduceDispatch(CustomTestCase):
    def setUp(self):
        env = patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        envs.SGLANG_OPT_USE_CUSTOM_ALL_REDUCE_V2.clear()
        envs.SGLANG_USE_1STAGE_ALLREDUCE.clear()
        # Importing aiter probes the GPU arch; the non-v2 fallback needs no GPU.
        os.environ["SGLANG_USE_AITER_AR"] = "0"
        for target, value in (
            (car, {"_is_cuda": False, "_is_hip": True}),
            (car_v2, {"can_use_custom_all_reduce_v2": lambda **_: True}),
        ):
            p = patch.multiple(target, **value)
            p.start()
            self.addCleanup(p.stop)

    def dispatch(self, gfx1250=True, aiter_only=False, measured_group=True):
        with (
            patch.object(car_v2, "_is_gfx1250", return_value=gfx1250),
            patch.object(car_v2, "default_on_gfx1250", return_value=measured_group),
            patch.object(car, "_uses_aiter_only_collectives", return_value=aiter_only),
        ):
            return car.dispatch_custom_allreduce(None, torch.device("cuda", 0))

    def test_gfx1250_defaults_to_v2(self):
        self.assertIs(self.dispatch(), car_v2.CustomAllReduceV2)

    def test_unmeasured_gfx1250_groups_stay_opt_in(self):
        # layouts default_on_gfx1250 rejects keep AITER unless set
        self.assertIsNot(self.dispatch(measured_group=False), car_v2.CustomAllReduceV2)
        with envs.SGLANG_OPT_USE_CUSTOM_ALL_REDUCE_V2.override(True):
            self.assertIs(self.dispatch(measured_group=False), car_v2.CustomAllReduceV2)

    def test_rejected_group_falls_back(self):
        with patch.object(car_v2, "can_use_custom_all_reduce_v2", return_value=False):
            self.assertIsNot(self.dispatch(), car_v2.CustomAllReduceV2)

    def test_other_archs_stay_opt_in(self):
        self.assertIsNot(self.dispatch(gfx1250=False), car_v2.CustomAllReduceV2)
        with envs.SGLANG_OPT_USE_CUSTOM_ALL_REDUCE_V2.override(True):
            self.assertIs(self.dispatch(gfx1250=False), car_v2.CustomAllReduceV2)

    def test_gfx1250_exclusions_unless_set(self):
        with envs.SGLANG_OPT_USE_CUSTOM_ALL_REDUCE_V2.override(False):
            self.assertIsNot(self.dispatch(), car_v2.CustomAllReduceV2)
        self.assertIsNot(self.dispatch(aiter_only=True), car_v2.CustomAllReduceV2)
        with envs.SGLANG_USE_1STAGE_ALLREDUCE.override(True):
            self.assertIsNot(self.dispatch(), car_v2.CustomAllReduceV2)
        with envs.SGLANG_OPT_USE_CUSTOM_ALL_REDUCE_V2.override(True):
            self.assertIs(self.dispatch(aiter_only=True), car_v2.CustomAllReduceV2)

    def test_unpublished_config_keeps_platform_default(self):
        class Context:
            def is_config_namespace_published(self, name):
                return False

        with patch("sglang.srt.runtime_context.get_context", return_value=Context()):
            self.assertTrue(car._uses_aiter_only_collectives())

    def test_allreduce_fusion_keeps_v2_default(self):
        class Context:
            def is_config_namespace_published(self, name):
                return True

        fusion = SimpleNamespace(
            comm=SimpleNamespace(enable_aiter_allreduce_fusion=True)
        )
        for attn_dp in (False, True):
            with (
                patch("sglang.srt.runtime_context.get_context", return_value=Context()),
                patch("sglang.srt.runtime_context.get_exec", return_value=fusion),
                patch(
                    "sglang.srt.runtime_context.get_parallel",
                    return_value=SimpleNamespace(attn_dp_enabled=attn_dp),
                ),
            ):
                self.assertIs(car._uses_aiter_only_collectives(), attn_dp)

    def test_cuda_follows_env_only(self):
        with patch.multiple(car, _is_cuda=True, _is_hip=False):
            self.assertTrue(car._use_custom_all_reduce_v2(None, None))
            with envs.SGLANG_OPT_USE_CUSTOM_ALL_REDUCE_V2.override(False):
                self.assertFalse(car._use_custom_all_reduce_v2(None, None))


class TestGfx1250DefaultLayouts(CustomTestCase):
    """The gfx1250 layouts carv2 is the default on (no GPU)."""

    def default_on(self, world_size, spx=False, pairs=None, same_node=True):
        with (
            patch.object(car_v2.dist, "get_world_size", return_value=world_size),
            patch.object(
                car_v2, "in_the_same_node_as", return_value=[same_node] * world_size
            ),
            patch.object(car_v2, "probe_spx", return_value=spx),
            patch.object(car_v2, "probe_dpx_pairs", return_value=pairs),
        ):
            return car_v2.default_on_gfx1250(None, torch.device("cuda", 0))

    @staticmethod
    def pairs(world_size):
        return [[r, r + 1] for r in range(0, world_size, 2)]

    def test_spx(self):
        self.assertTrue(self.default_on(2, spx=True))
        self.assertTrue(self.default_on(4, spx=True))
        self.assertFalse(self.default_on(8, spx=True))

    def test_partition_pairs(self):
        for world_size in (4, 6, 8):
            self.assertTrue(self.default_on(world_size, pairs=self.pairs(world_size)))
        # both partitions of one accelerator: all-gathers would lose AITER's
        self.assertFalse(self.default_on(2, pairs=self.pairs(2)))
        self.assertFalse(self.default_on(8, pairs=None))
        self.assertFalse(self.default_on(8, pairs=[[0, 2], [1, 3], [4, 6], [5, 7]]))

    def test_multi_node_partition_pairs(self):
        # 6-8 accelerators across nodes; the dispatch then needs one fabric clique
        for world_size in (12, 16):
            self.assertTrue(
                self.default_on(
                    world_size, pairs=self.pairs(world_size), same_node=False
                )
            )
            self.assertFalse(self.default_on(world_size, pairs=None, same_node=False))
        misordered = [[0, 2], [1, 3]] + [[r, r + 1] for r in range(4, 16, 2)]
        self.assertFalse(self.default_on(16, pairs=misordered, same_node=False))
        self.assertFalse(self.default_on(16, spx=True, same_node=False))

    def test_multi_node_and_other_sizes(self):
        self.assertFalse(self.default_on(8, pairs=self.pairs(8), same_node=False))
        self.assertFalse(self.default_on(4, spx=True, same_node=False))
        self.assertFalse(self.default_on(16, pairs=self.pairs(16)))
        self.assertFalse(self.default_on(3, spx=True))


class TestGfx1250InboxRanges(CustomTestCase):
    """Size-only decisions of the gfx1250 inbox and all-gather (no GPU)."""

    @staticmethod
    def comm(world_size, gather_max=car_v2._GATHER_MAX):
        comm = object.__new__(car_v2.CustomAllReduceV2)
        comm.disabled = False
        comm._inbox = SimpleNamespace(has_gather=True, gather_max=gather_max)
        comm.world_size = world_size
        return comm

    def test_all_gather_limit(self):
        limits = [(2, car_v2._GATHER_MAX), (4, car_v2._GATHER_MAX)]
        limits += list(car_v2._PAIRS_GATHER_MAX.items())
        for world_size, limit in limits:
            comm = self.comm(world_size, limit)
            fits = torch.empty(limit // 2, dtype=torch.bfloat16)
            over = torch.empty(limit // 2 + 8, dtype=torch.bfloat16)
            self.assertTrue(comm.should_custom_ag(fits))
            self.assertFalse(comm.should_custom_ag(over))
            self.assertFalse(comm.should_custom_ag(fits[:-1]))
            self.assertFalse(comm.should_custom_ag(fits.view(2, -1).t()))
            self.assertFalse(comm.should_custom_ag(torch.empty(64, dtype=torch.int8)))

    def test_no_all_gather_without_inbox(self):
        comm = self.comm(4)
        comm._inbox = SimpleNamespace(has_gather=False)
        self.assertFalse(comm.should_custom_ag(torch.empty(64, dtype=torch.bfloat16)))
        comm._inbox = None
        self.assertFalse(comm.should_custom_ag(torch.empty(64, dtype=torch.bfloat16)))

    @staticmethod
    def inbox(one_shot_max, two_shot_min, two_shot_max):
        inbox = object.__new__(car_v2._Gfx1250Inbox)
        inbox.one_shot_max = one_shot_max
        inbox.two_shot_min, inbox.two_shot_max = two_shot_min, two_shot_max
        return inbox

    def test_inbox_choice(self):
        ranges = list(car_v2._INBOX_RANGES.items())
        ranges += list(car_v2._PAIRS_INBOX_RANGES.items())
        for world_size, (one_shot_max, two_shot_max) in ranges:
            inbox = self.inbox(one_shot_max, 0, two_shot_max)
            self.assertFalse(inbox.choose(one_shot_max))
            expected = True if two_shot_max else None
            self.assertIs(inbox.choose(one_shot_max + 16), expected)
            self.assertIsNone(inbox.choose(max(one_shot_max, two_shot_max) + 16))
            self.assertIsNone(inbox.choose(24))

    def test_fabric_inbox_choice(self):
        # TP12 / TP16 across nodes: the two-shot only, above its floor
        for world_size, (low, high) in car_v2._FABRIC_PAIRS_INBOX_RANGES.items():
            inbox = self.inbox(0, low, high)
            self.assertIsNone(inbox.choose(4096))
            self.assertIsNone(inbox.choose(low))
            self.assertIs(inbox.choose(low + 16), True)
            self.assertIs(inbox.choose(high), True)
            self.assertIsNone(inbox.choose(high + 16))


class TestSm120PcieAllReduce(CustomTestCase):
    """SM120 GPUs have no NVLink: CustomAllReduceV2 runs there only over PCIe P2P,
    and only its push algorithms (a pull reads peer memory; 1shot_pull hung)."""

    def test_sm120_table_never_pulls(self):
        from sglang.kernels.ops.communication.all_reduce import AllReduceAlgo
        from sglang.srt.distributed.device_communicators.configs import (
            custom_all_reduce_v2 as configs,
        )

        config = configs._sm120_pcie_configs(188)[8]
        for can_use_graph in (True, False):
            for nbytes in (16 << 10, 64 << 10, 256 << 10, 1 << 20, 2 << 20):
                choice = car_v2.choose_algo(config, nbytes, can_use_graph=can_use_graph)
                self.assertEqual(choice.algo, AllReduceAlgo.TWO_SHOT_PUSH)
            # Past the 2 MB crossover NCCL's ring is faster over PCIe.
            self.assertIsNone(
                car_v2.choose_algo(config, (2 << 20) + 16, can_use_graph=can_use_graph)
            )
        self.assertEqual(config.max_pull_bytes, 0)

    _UUIDS = [f"GPU-{i:04d}" for i in range(8)]

    def _pcie_gate(
        self,
        *,
        switch=True,
        major=12,
        local_uuids=_UUIDS,
        group_uuids=_UUIDS,
        reachable=None,
        other_ranks_ok=True,
        visible_devices="",
    ):
        """can_use_custom_all_reduce_v2 for rank 0 of a one-node group whose ranks sit on
        `group_uuids`; this process sees `local_uuids` as cuda:0, cuda:1, ..."""
        reachable = set(range(len(local_uuids))) if reachable is None else reachable
        votes = []

        def all_gather_object(out, obj, group):
            out[:] = list(group_uuids)

        def all_reduce(tensor, op, group):
            votes.append(int(tensor.item()))
            if not other_ranks_ok:
                tensor.zero_()

        with (
            patch.object(car_v2, "_is_hip", False),
            patch.object(car_v2, "get_supported_world_sizes", return_value=(2, 8)),
            patch.object(car_v2.dist, "get_world_size", return_value=len(group_uuids)),
            patch.object(car_v2.dist, "get_rank", return_value=0),
            patch.object(car_v2, "in_the_same_node_as", return_value=[True] * 8),
            patch.object(
                car_v2, "can_use_custom_all_reduce_with_nvlink", return_value=None
            ),
            patch.object(
                car_v2.dist, "all_gather_object", side_effect=all_gather_object
            ),
            patch.object(car_v2.dist, "all_reduce", side_effect=all_reduce),
            patch.object(
                car_v2.torch.cuda, "device_count", return_value=len(local_uuids)
            ),
            patch.object(
                car_v2.torch.cuda,
                "get_device_properties",
                side_effect=lambda i: SimpleNamespace(uuid=local_uuids[i]),
            ),
            patch.object(
                car_v2.torch.cuda, "get_device_capability", return_value=(major, 0)
            ),
            patch.object(
                car_v2.torch.cuda,
                "can_device_access_peer",
                side_effect=lambda src, dst: dst in reachable,
            ) as access,
            patch.dict(os.environ, {"CUDA_VISIBLE_DEVICES": visible_devices}),
            envs.SGLANG_ENABLE_CUSTOM_ALL_REDUCE_V2_PCIE.override(switch),
        ):
            device = torch.device("cuda", local_uuids.index(group_uuids[0]))
            ok = car_v2.can_use_custom_all_reduce_v2(
                group=SimpleNamespace(), device=device
            )
            return ok, [call.args for call in access.call_args_list], votes

    def test_pcie_gate_needs_switch_and_p2p(self):
        self.assertFalse(self._pcie_gate(switch=False)[0])
        self.assertTrue(self._pcie_gate()[0])
        self.assertFalse(self._pcie_gate(reachable={0, 1, 2, 3, 4, 5, 6})[0])

    def test_pcie_gate_only_on_sm120(self):
        # Other PCIe-only GPUs would get a table with pull algorithms.
        self.assertFalse(self._pcie_gate(major=9)[0])

    def test_pcie_gate_probes_the_group_gpus(self):
        uuids = self._UUIDS
        ok, probed, _ = self._pcie_gate(group_uuids=[uuids[0], uuids[2]], reachable={2})
        self.assertTrue(ok)
        self.assertEqual(probed, [(0, 2)])

    def test_pcie_gate_agrees_across_ranks(self):
        self.assertFalse(self._pcie_gate(other_ranks_ok=False)[0])

    def test_pcie_gate_votes_on_every_arch(self):
        # A non-SM120 rank must still join the vote, or mixed groups hang.
        ok, _, votes = self._pcie_gate(major=9)
        self.assertFalse(ok)
        self.assertEqual(votes, [0])

    def test_pcie_gate_matches_gpus_by_uuid(self):
        # Two containers that each see their own GPU as cuda:0.
        ok, probed, _ = self._pcie_gate(
            local_uuids=["GPU-a"], group_uuids=["GPU-a", "GPU-b"]
        )
        self.assertFalse(ok)
        self.assertEqual(probed, [])

    def test_pcie_gate_accepts_a_uuid_visible_devices_mask(self):
        uuids = ["GPU-a", "GPU-b"]
        ok, probed, _ = self._pcie_gate(
            local_uuids=uuids, group_uuids=uuids, visible_devices="GPU-a,GPU-b"
        )
        self.assertTrue(ok)
        self.assertEqual(probed, [(0, 1)])


if __name__ == "__main__":
    unittest.main()
