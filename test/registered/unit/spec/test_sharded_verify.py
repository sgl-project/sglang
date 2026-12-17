"""Vocabulary-shard equivalence and stock fallback coverage."""

import unittest

import torch

from sglang.kernels.ops.speculative.topk1 import (
    DRAFT_TOPK1_NAN_SCORE,
    draft_topk1_postprocess,
)
from sglang.srt.distributed.device_communicators.vocab_exchange import (
    gather_full_logits,
)
from sglang.srt.sampling.sampling_batch_info import SamplingFacts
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
class TestShardKeysNanScore(CustomTestCase):
    def test_the_draft_nan_score_keys_the_draft_top1_token(self):
        """With the draft top-1's NaN score a key names draft_topk1_postprocess's
        token: a NaN beats the -inf columns; by default a NaN never wins."""
        logits = torch.full((2, 3000), float("-inf"), device="cuda")
        logits[0, 7] = float("nan")
        logits[1, 5], logits[1, 9] = float("nan"), 2.0
        shard = VocabShard(start=0, valid=3000, vocab_size=3000)

        def tokens(**kw):
            key = shard_keys(logits, shard, **kw)
            return (4294967295 - (key & 4294967295)).tolist()

        positions = torch.zeros(2, dtype=torch.long, device="cuda")
        _, expected = draft_topk1_postprocess(logits, positions)
        self.assertEqual(tokens(nan_score=DRAFT_TOPK1_NAN_SCORE.value), [7, 9])
        self.assertEqual(expected.view(-1).tolist(), [7, 9])
        self.assertEqual(tokens(), [0, 9])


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


if __name__ == "__main__":
    unittest.main()
