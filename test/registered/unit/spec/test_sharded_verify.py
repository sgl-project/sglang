"""Vocabulary-shard equivalence and stock fallback coverage."""

import unittest
from unittest import mock

import torch

from sglang.srt.distributed.device_communicators.vocab_exchange import (
    gather_full_logits,
)
from sglang.srt.sampling.sampling_batch_info import SamplingFacts
from sglang.srt.speculative import sharded_verify
from sglang.srt.speculative.sharded_verify import (
    VocabShard,
    key_splits,
    keys_to_tokens,
    reduce_sharded_token_keys,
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


def _key(value: int, token: int) -> int:
    return (value << 32) | (0xFFFFFFFF - token)


class TestKeyExchangePlatform(CustomTestCase):
    def test_rocm_skips_the_nvlink_exchanges(self):
        """On ROCm the one-hop XGMI probe passes the NVLink-domain check, but the LL
        and multimem exchanges need NVLink multicast: the keys take the group
        all-gather instead. CUDA still tries the LL exchange first."""
        # rows 0 and 1 are won by ranks 2 and 0; row 1 ties ranks 0 and 3, smaller id wins
        per_rank = [
            torch.tensor([_key(1, 3), _key(9, 4)]),
            torch.tensor([_key(2, 40), _key(1, 41)]),
            torch.tensor([_key(7, 85), _key(2, 86)]),
            torch.tensor([_key(3, 120), _key(9, 121)]),
        ]
        group = _FakeGroup(per_rank)
        nvlink_only = AssertionError("an NVLink exchange ran on ROCm")
        with (
            mock.patch.object(sharded_verify, "_is_hip", True, create=True),
            mock.patch.object(sharded_verify, "_ll_keys", side_effect=nvlink_only),
            mock.patch.object(
                sharded_verify, "_mc_gather_keys", side_effect=nvlink_only
            ),
        ):
            got = reduce_sharded_token_keys(per_rank[0], group, splits=1)
        self.assertEqual(got.tolist(), [85, 4])

        ll_tokens = torch.tensor([7, 7])
        with (
            mock.patch.object(sharded_verify, "_is_hip", False, create=True),
            mock.patch.object(sharded_verify, "_ll_keys", return_value=ll_tokens),
        ):
            got = reduce_sharded_token_keys(per_rank[0], group, splits=1)
        self.assertIs(got, ll_tokens)


_TEMPERATURE_ONLY = dict(facts=SamplingFacts())
_AGENTX_SAMPLING = dict(facts=SamplingFacts(need_top_k=True, need_top_p=True))


if __name__ == "__main__":
    unittest.main()
