"""Vocabulary-shard equivalence and stock fallback coverage."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.distributed.device_communicators.vocab_exchange import (
    gather_full_logits,
)
from sglang.srt.sampling.sampling_batch_info import SamplingFacts
from sglang.srt.speculative import eagle_utils, eagle_worker_common
from sglang.srt.speculative.sharded_verify import (
    VocabShard,
    key_splits,
    keys_to_tokens,
    shard_keys,
)
from sglang.test.ci.ci_register import register_cpu_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")
register_cuda_ci(est_time=30, stage="base-b", runner_config="1-gpu-small")

VOCAB = 248320


class _FakeGroup:
    """all_gather_into_tensor over shards held on one device, rank order."""

    def __init__(self, shards):
        self.shards, self.world_size = shards, len(shards)

    def all_gather_into_tensor(self, output, input):
        output.copy_(torch.cat([s.reshape(-1) for s in self.shards]))


def _sharded_tokens(full, tp, split=False):
    width = -(-full.shape[1] // tp)
    splits = key_splits(width) if split else 1
    keys = []
    for rank in range(tp):
        start = rank * width
        part = full[:, start : start + width].contiguous()
        shard = VocabShard(start=start, valid=part.shape[1], vocab_size=full.shape[1])
        keys.append(shard_keys(part, shard, splits).view(-1))
    return keys_to_tokens(torch.cat(keys), tp, splits)


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
class TestShardedGreedy(CustomTestCase):
    def test_matches_argmax(self):
        generator = torch.Generator(device="cuda").manual_seed(0)
        full = (
            torch.randn(7, VOCAB, device="cuda", generator=generator) * 4
        ).bfloat16()
        peak = full.float().max() + 1
        full[0, 5] = full[0, VOCAB - 3] = peak
        full[1].fill_(1.5)
        full[2].zero_()
        want = torch.argmax(full.float(), dim=-1)
        for split in (False, True):
            self.assertTrue(torch.equal(_sharded_tokens(full, 8, split=split), want))


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
class TestGatherFullLogits(CustomTestCase):
    def test_matches_concat_slice_cast(self):
        # the fallback must rebuild the stock gathered logits exactly: rank-major
        # vocabulary columns, cut to the vocabulary, FP32
        full = torch.randn(7, 1000, device="cuda").bfloat16()
        for tp in (2, 8):
            with self.subTest(tp=tp):
                width = -(-1000 // tp)
                padded = torch.nn.functional.pad(full, (0, width * tp - 1000))
                shards = list(padded.split(width, dim=1))
                shard = VocabShard(start=0, valid=width, vocab_size=1000)
                got = gather_full_logits(shards[0], shard, _FakeGroup(shards))
                self.assertTrue(torch.equal(got, full.float()))


_TEMPERATURE_ONLY = dict(facts=SamplingFacts())
_AGENTX_SAMPLING = dict(facts=SamplingFacts(need_top_k=True, need_top_p=True))


class TestHipChainVerifyKeepsShards(CustomTestCase):
    """ROCm commits the argmax of every row of an EAGLE chain while rejection sampling
    is off (``_verify_uses_greedy``), so a sampled batch takes its tokens from the vocab
    shards too. A batch whose logprobs or stages read the full logits, a draft tree and
    a rejection-sampling server must gather: on shards they would return the wrong
    logprobs, skip the stage or commit the argmax of a sampled verify."""

    def _applies(self, facts, *, tree_topk=1, return_logprob=False, rejection=False):
        spec = SimpleNamespace(
            speculative_use_rejection_sampling=rejection,
            speculative_accept_threshold_single=1.0,
            speculative_accept_threshold_acc=1.0,
        )
        with (
            patch.object(eagle_utils, "_is_hip", True),
            patch.object(eagle_utils, "_is_cuda", False),
            patch.object(eagle_utils, "get_spec", lambda: spec),
        ):
            return eagle_utils._sharded_sampling_applies(
                verify_input=SimpleNamespace(tree_topk=tree_topk),
                facts=facts,
                return_logprob=return_logprob,
                has_local_keys=False,
            )

    def test_a_chain_without_rejection_sampling_keeps_the_shards(self):
        for kw in (_TEMPERATURE_ONLY, _AGENTX_SAMPLING):
            self.assertTrue(self._applies(**kw))
        self.assertTrue(self._applies(SamplingFacts(all_greedy=True)))

    def test_a_batch_that_reads_the_full_logits_gathers(self):
        sampled = _AGENTX_SAMPLING["facts"]
        self.assertFalse(self._applies(sampled, return_logprob=True))
        self.assertFalse(self._applies(sampled, rejection=True))
        self.assertFalse(self._applies(sampled, tree_topk=4))
        for stage in ("grammar", "penalties", "logit_bias", "custom_logit_processor"):
            with self.subTest(stage=stage):
                self.assertFalse(self._applies(SamplingFacts(**{stage: True})))


class TestHipShardedVerifyTarget(CustomTestCase):
    """The ROCm verify argmax on vocab shards is bound only where it was measured:
    GLM-5.3-Flash's model class at TP4 on gfx950."""

    def _target(self, name="Glm5NextForConditionalGeneration", world=4, gfx950=True):
        model = type(name, (), {})()
        parallel = SimpleNamespace(tp_group=SimpleNamespace(world_size=world))
        with (
            patch.object(eagle_worker_common, "_is_gfx950", lambda: gfx950),
            patch.object(eagle_worker_common, "get_parallel", lambda: parallel),
        ):
            return eagle_worker_common._hip_sharded_verify_target(model)

    def test_only_the_measured_cell_is_a_target(self):
        self.assertTrue(self._target())
        self.assertFalse(self._target(world=8))
        self.assertFalse(self._target(world=2))
        self.assertFalse(self._target(gfx950=False))
        self.assertFalse(self._target(name="Glm5NextForConditionalGenerationNextN"))
        self.assertFalse(self._target(name="Qwen3_5MoeForConditionalGeneration"))


if __name__ == "__main__":
    unittest.main()
