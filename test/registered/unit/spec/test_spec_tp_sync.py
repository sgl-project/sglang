import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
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


class TestSampledTokenSync(unittest.TestCase):
    def test_a_rank_that_drew_another_token_takes_its_logprobs_too(self):
        rank0 = [torch.tensor([4, 5]), torch.tensor([-0.5, -0.7]), torch.tensor([-0.3])]
        for spec, takes_rank0 in (("rng", True), ("init", False)):
            with self.subTest(spec=spec), envs.SGLANG_SPEC_TP_SYNC.override(spec):
                sent = iter(rank0)
                sync = SpecTpSync(
                    SimpleNamespace(
                        world_size=2,
                        rank_in_group=1,
                        broadcast=lambda values, src: values.copy_(next(sent)),
                    )
                )
                rank1 = [
                    torch.tensor([4, 6]),
                    torch.tensor([-0.5, -0.9]),
                    torch.tensor([-0.4]),
                ]
                expected = rank0 if takes_rank0 else [value.clone() for value in rank1]
                tokens, logprobs, selected_logprobs = rank1
                sync.sync_sampled(
                    SpecTpSyncSite.DFLASH_TARGET,
                    tokens,
                    LogitsProcessorOutput(
                        next_token_logits=None,
                        next_token_logprobs=logprobs,
                        sampling_mask_output=SimpleNamespace(
                            selected_logprobs=selected_logprobs
                        ),
                    ),
                )
                for value, want in zip(rank1, expected, strict=True):
                    self.assertTrue(torch.equal(value, want))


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


if __name__ == "__main__":
    unittest.main()
