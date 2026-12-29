import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.logits_processor import (
    LogitsProcessorOutput,
    SamplingMaskOutput,
    SamplingMaskStatus,
)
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
    @staticmethod
    def _sampled(token, logprob, *, returns_logprobs):
        """One rank's (tokens, output), and every tensor the two hold."""
        tokens = torch.tensor([4, token])
        output = LogitsProcessorOutput(next_token_logits=None)
        values = [tokens]
        if returns_logprobs:
            output.next_token_logprobs = torch.tensor([-0.5, logprob])
            output.sampling_mask_output = SamplingMaskOutput(
                token_ids=torch.tensor([[token]]),
                lengths=torch.tensor([1]),
                selected_logprobs=torch.tensor([logprob]),
                support_logprobs=torch.tensor([[logprob]]),
                statuses=torch.tensor([int(SamplingMaskStatus.OK)]),
            )
            values.append(output.next_token_logprobs)
            output.sampling_mask_output.map_device_tensors(
                lambda value: values.append(value) or value
            )
        return tokens, output, values

    def test_a_rank_that_drew_another_token_returns_rank0_output(self):
        for spec, returns_logprobs in (
            ("rng", True),
            ("rng", False),
            ("init", True),
        ):
            with (
                self.subTest(spec=spec, returns_logprobs=returns_logprobs),
                envs.SGLANG_SPEC_TP_SYNC.override(spec),
            ):
                sent = []

                def send(values, src):
                    self.assertEqual(src, 0)
                    sent.append(values.clone())

                def receive(values, src):
                    self.assertEqual(src, 0)
                    values.copy_(sent.pop(0))

                held = []
                for rank, (token, logprob, broadcast) in enumerate(
                    ((5, -0.7, send), (6, -0.9, receive))
                ):
                    tokens, output, values = self._sampled(
                        token, logprob, returns_logprobs=returns_logprobs
                    )
                    group = SimpleNamespace(
                        world_size=2, rank_in_group=rank, broadcast=broadcast
                    )
                    SpecTpSync(group).sync_sampled(
                        SpecTpSyncSite.DFLASH_TARGET, tokens, output
                    )
                    held.append([value.tolist() for value in values])
                self.assertEqual(sent, [])
                self.assertEqual(held[0] == held[1], spec == "rng")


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
