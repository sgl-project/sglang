import dataclasses
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.logits_processor import LogitsProcessorOutput, SamplingMaskOutput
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
    _MASK_FIELDS = tuple(
        field.name
        for field in dataclasses.fields(SamplingMaskOutput)
        # The sampler reduces the statuses, and a prefill accepts no draft tokens.
        if field.name not in ("statuses", "num_accept_tokens")
    )

    def _sampled(self, rank, *, returns_logprobs, returns_mask=True):
        """One rank's (tokens, output); every tensor differs from the other rank's."""
        output = LogitsProcessorOutput(next_token_logits=None)
        if returns_logprobs:
            output.next_token_logprobs = torch.tensor([-0.5, -0.7 - rank])
            output.sampling_mask_output = SamplingMaskOutput(
                **{name: torch.tensor([rank]) for name in self._MASK_FIELDS},
                statuses=torch.tensor([0]),
            )
            if not returns_mask:
                output.sampling_mask_output.support_logprobs = None
        return torch.tensor([4, 5 + rank]), output

    def _held(self, tokens, output):
        held = {"tokens": tokens.tolist()}
        if output.next_token_logprobs is not None:
            held["logprobs"] = output.next_token_logprobs.tolist()
            for name in self._MASK_FIELDS:
                values = getattr(output.sampling_mask_output, name)
                held[name] = None if values is None else values.tolist()
        return held

    def _sync_two_ranks(self, spec, batch, *, returns_logprobs=True, returns_mask=True):
        """What each rank drew, and what it holds after rank 0's broadcasts."""
        sent = []

        def send(values, src):
            self.assertEqual(src, 0)
            sent.append(values.clone())

        def receive(values, src):
            self.assertEqual(src, 0)
            values.copy_(sent.pop(0))

        drawn, held = [], []
        with envs.SGLANG_SPEC_TP_SYNC.override(spec):
            for rank, broadcast in enumerate((send, receive)):
                tokens, output = self._sampled(
                    rank, returns_logprobs=returns_logprobs, returns_mask=returns_mask
                )
                drawn.append(self._held(tokens, output))
                group = SimpleNamespace(
                    world_size=2, rank_in_group=rank, broadcast=broadcast
                )
                SpecTpSync(group).sync_sampled(
                    SpecTpSyncSite.DFLASH_TARGET, batch, tokens, output
                )
                held.append(self._held(tokens, output))
        self.assertEqual(sent, [])
        self.assertEqual(held[0], drawn[0])
        return drawn, held

    def test_a_rank_that_drew_another_token_returns_rank0_output(self):
        chunked, finished = object(), object()
        whole = SimpleNamespace(reqs=[finished], chunked_req=None)
        mixed = SimpleNamespace(reqs=[finished, chunked], chunked_req=chunked)
        for spec, batch, returns_logprobs in (
            ("rng", whole, True),
            ("rng", whole, False),
            ("rng", mixed, True),
            ("init", whole, True),
        ):
            with self.subTest(
                spec=spec, reqs=len(batch.reqs), returns_logprobs=returns_logprobs
            ):
                drawn, held = self._sync_two_ranks(
                    spec, batch, returns_logprobs=returns_logprobs
                )
                self.assertEqual(held[1], drawn[0 if spec == "rng" else 1])

    def test_a_logprob_only_output_syncs_no_support(self):
        batch = SimpleNamespace(reqs=[object()], chunked_req=None)
        drawn, held = self._sync_two_ranks("rng", batch, returns_mask=False)
        synced = ("tokens", "logprobs", "selected_logprobs")
        self.assertEqual(
            held[1], {**drawn[1], **{name: drawn[0][name] for name in synced}}
        )

    def test_an_unfinished_chunk_alone_syncs_only_its_token(self):
        chunked = object()
        batch = SimpleNamespace(reqs=[chunked], chunked_req=chunked)
        drawn, held = self._sync_two_ranks("rng", batch)
        self.assertEqual(held[1], {**drawn[1], "tokens": drawn[0]["tokens"]})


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
