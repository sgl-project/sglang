import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.environ import envs
from sglang.srt.speculative.spec_tp_sync import (
    SpecTpSync,
    SpecTpSyncSite,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=11, suite="base-a-test-cpu")


class TestRequiredSpecTpSync(unittest.TestCase):
    def test_required_selector_decision_survives_optional_sync_off(self):
        site = SpecTpSyncSite.DFLASH_SELECTOR
        for world_size in (1, 2, 4):
            with (
                self.subTest(world_size=world_size),
                envs.SGLANG_SPEC_TP_SYNC.override("off"),
            ):
                group = SimpleNamespace(
                    world_size=world_size, rank_in_group=0, broadcast=Mock()
                )
                sync = SpecTpSync(group)
                self.assertFalse(sync.enabled(site))
                sync.require(SpecTpSyncSite.DFLASH_TARGET, site)
                self.assertEqual(
                    sync.enabled(SpecTpSyncSite.DFLASH_TARGET), world_size > 1
                )
                self.assertFalse(sync.enabled(SpecTpSyncSite.DFLASH_ACCEPT_GREEDY))
                values = torch.tensor([1, 2])
                self.assertIs(sync.sync(site, values), values)
                if world_size > 1:
                    group.broadcast.assert_called_once_with(values, src=0)
                else:
                    group.broadcast.assert_not_called()


class TestSpecTpSyncGroupAll(unittest.TestCase):
    def _sync(self, *, world_size: int, spec: str):
        group = SimpleNamespace(
            world_size=world_size, rank_in_group=0, cpu_group="cpu-group"
        )
        with envs.SGLANG_SPEC_TP_SYNC.override(spec):
            return SpecTpSync(group), group

    def test_another_rank_that_cannot_decides_for_the_group(self):
        sync, group = self._sync(world_size=4, spec="init")

        def all_reduce(tensor, *, op, group):
            self.assertIs(op, torch.distributed.ReduceOp.MIN)
            self.assertEqual(group, "cpu-group")
            self.assertEqual(tensor.item(), 1)
            tensor.fill_(0)

        with patch.object(torch.distributed, "all_reduce", side_effect=all_reduce):
            self.assertIs(
                sync.group_all(SpecTpSyncSite.DSPARK_MEM, flag=True, group=group),
                False,
            )

    def test_a_rank_that_cannot_tells_the_group(self):
        sync, group = self._sync(world_size=4, spec="init")
        sent = []
        with patch.object(
            torch.distributed,
            "all_reduce",
            side_effect=lambda tensor, **_: sent.append(tensor.item()),
        ):
            self.assertIs(
                sync.group_all(SpecTpSyncSite.DSPARK_MEM, flag=False, group=group),
                False,
            )
        self.assertEqual(sent, [0])

    def test_no_collective_call_without_a_group_or_with_the_site_off(self):
        cases = (
            (1, "init", True),
            (1, "init", False),
            (4, "off", True),
            (4, "off", False),
        )
        for world_size, spec, flag in cases:
            with self.subTest(world_size=world_size, spec=spec, flag=flag):
                sync, group = self._sync(world_size=world_size, spec=spec)
                with patch.object(torch.distributed, "all_reduce") as all_reduce:
                    self.assertIs(
                        sync.group_all(
                            SpecTpSyncSite.DSPARK_MEM, flag=flag, group=group
                        ),
                        flag,
                    )
                all_reduce.assert_not_called()

    def test_reduces_across_override_group_when_attn_tp_is_1(self):
        sync, _ = self._sync(world_size=1, spec="init")
        full_tp = SimpleNamespace(world_size=2, cpu_group="full-tp-cpu-group")

        def all_reduce(tensor, *, op, group):
            self.assertIs(op, torch.distributed.ReduceOp.MIN)
            self.assertEqual(group, "full-tp-cpu-group")
            self.assertEqual(tensor.item(), 1)
            tensor.fill_(0)

        with patch.object(torch.distributed, "all_reduce", side_effect=all_reduce):
            self.assertIs(
                sync.group_all(SpecTpSyncSite.DSPARK_MEM, flag=True, group=full_tp),
                False,
            )


class TestSpecTpSyncAvailableMemory(unittest.TestCase):
    def _probe_memory_gb(self, sync, site, group):
        gib = 1 << 30
        local_gb, peer_gb = 2.0, 0.5
        seen_groups = []

        def fake_all_reduce(tensor, op=None, group=None):
            self.assertEqual(op, torch.distributed.ReduceOp.MIN)
            seen_groups.append(group)
            tensor.fill_(min(tensor.item(), peer_gb * gib))

        with (
            patch(
                "sglang.srt.utils.device.get_free_cpu_memory",
                return_value=local_gb * gib,
            ),
            patch("sglang.srt.utils.device.get_cpu_ids_by_node", return_value=[0]),
            patch("torch.distributed.all_reduce", side_effect=fake_all_reduce),
        ):
            mem_gb = sync.available_memory_gb(site, "cpu", 0, group=group)
        return mem_gb, seen_groups

    def test_memory_probe_reduces_across_override_group_when_attn_tp_is_1(self):
        """Under DP attention (attn_tp=1), startup probes run over full TP; skipping
        the min-reduction leaves ranks disagreeing on draft CUDA graph capture.
        """
        attn_tp1 = SimpleNamespace(world_size=1)
        full_tp = SimpleNamespace(world_size=2, cpu_group=object())
        for site in (SpecTpSyncSite.DSPARK_MEM, SpecTpSyncSite.DFLASH_MEM):
            with self.subTest(site=site.slug):
                with envs.SGLANG_SPEC_TP_SYNC.override("init"):
                    mem_gb, seen = self._probe_memory_gb(
                        SpecTpSync(attn_tp1), site, full_tp
                    )
                self.assertAlmostEqual(mem_gb, 0.5)
                self.assertEqual(seen, [full_tp.cpu_group])

    def test_memory_probe_honors_disabled_site_and_singleton_group(self):
        """Explicit site opt-outs and singleton override groups must skip all-reduce."""
        attn_tp1 = SimpleNamespace(world_size=1)
        full_tp = SimpleNamespace(world_size=2, cpu_group=object())
        for spec, group in (
            ("init,-dspark-mem", full_tp),
            ("init", attn_tp1),
        ):
            with self.subTest(spec=spec, world_size=group.world_size):
                with envs.SGLANG_SPEC_TP_SYNC.override(spec):
                    mem_gb, seen = self._probe_memory_gb(
                        SpecTpSync(attn_tp1), SpecTpSyncSite.DSPARK_MEM, group
                    )
                self.assertAlmostEqual(mem_gb, 2.0)
                self.assertEqual(seen, [])

    def test_singleton_tp_group_keeps_broadcasts_and_enabled_off(self):
        """Guards against fixing the probe by populating _sites on a singleton group."""

        def fail_broadcast(*_args, **_kwargs):
            raise AssertionError("broadcast must not run on a singleton tp_group")

        attn_tp1 = SimpleNamespace(world_size=1, broadcast=fail_broadcast)
        with envs.SGLANG_SPEC_TP_SYNC.override("all"):
            sync = SpecTpSync(attn_tp1)
        values = torch.tensor([1])
        self.assertIs(sync.sync(SpecTpSyncSite.DSPARK_TARGET, values), values)
        self.assertFalse(sync.enabled(SpecTpSyncSite.DSPARK_ACCEPT_GRAPH))
        self.assertFalse(sync.enabled(SpecTpSyncSite.DSPARK_MEM))


if __name__ == "__main__":
    unittest.main()
