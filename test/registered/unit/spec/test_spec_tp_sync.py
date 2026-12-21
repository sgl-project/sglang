import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import torch

from sglang.srt.environ import envs
from sglang.srt.speculative.spec_tp_sync import (
    SpecTpSync,
    SpecTpSyncSite,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=11, suite="base-a-test-cpu")
register_cpu_ci(est_time=7, stage="nightly", runner_config="cpu-intel-ut")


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


if __name__ == "__main__":
    unittest.main()
