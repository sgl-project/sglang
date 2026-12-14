"""Vocabulary-shard equivalence and stock fallback coverage."""

import unittest

import torch
from sglang.srt.distributed.device_communicators.vocab_exchange import (
    gather_full_logits,
)
from sglang.srt.sampling.sampling_batch_info import SamplingFacts
from sglang.srt.speculative.sharded_verify import (
    VocabShard,
    _npu_sharded_target_tokens,
    declares_npu_sharded_output,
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

    def __init__(self, shards, rank=None):
        self.shards, self.world_size = shards, len(shards)
        self.rank = rank

    def all_gather_into_tensor(self, output, input):
        if self.rank is not None:
            torch.testing.assert_close(
                input, self.shards[self.rank].reshape(-1), equal_nan=True
            )
        output.copy_(torch.cat([s.reshape(-1) for s in self.shards]))


class TestNpuShardedGreedy(CustomTestCase):
    def test_model_declares_output_contract(self):
        class GenericTarget:
            supports_npu_sharded_verify = True

        class GenericDraft:
            supports_npu_sharded_draft_top1 = True

        class UndeclaredSubclass(GenericTarget):
            pass

        self.assertTrue(declares_npu_sharded_output(GenericTarget(), draft=False))
        self.assertFalse(declares_npu_sharded_output(GenericTarget(), draft=True))
        self.assertTrue(declares_npu_sharded_output(GenericDraft(), draft=True))
        self.assertFalse(declares_npu_sharded_output(GenericDraft(), draft=False))
        self.assertFalse(declares_npu_sharded_output(UndeclaredSubclass(), draft=False))

    def test_matches_argmax_with_ties_and_padding(self):
        inputs = [
            [0, 2, 2, 2, 0],
            [-2, -1, -3, -4, 8],
            [-0.0, 0.0, 0.0, -0.0, 0.0],
            [0, float("nan"), 1, float("nan"), 2],
            [0, float("inf"), 1, float("inf"), 2],
        ]
        for dtype in (torch.float32, torch.bfloat16):
            full_input = torch.tensor(inputs, dtype=dtype)
            for tp in (2, 4, 8, 16):
                with self.subTest(dtype=dtype, tp=tp):
                    width = 4
                    vocab = width * tp - 1
                    full = torch.nn.functional.pad(
                        full_input, (0, vocab - full_input.shape[1]), value=-10
                    )
                    padded = torch.nn.functional.pad(full, (0, 1), value=100)
                    shards = list(padded.split(width, dim=-1))
                    candidates = []
                    metadata = []
                    for rank, logits in enumerate(shards):
                        start = rank * width
                        valid = min(width, vocab - start)
                        local = logits[:, :valid].float().max(dim=-1, keepdim=True)
                        candidates.append(
                            torch.cat(
                                (local.values, (local.indices + start).float()), -1
                            )
                        )
                        metadata.append(
                            VocabShard(start=start, valid=valid, vocab_size=vocab)
                        )
                    expected = torch.argmax(full.float(), dim=-1)
                    for rank, logits in enumerate(shards):
                        result = _npu_sharded_target_tokens(
                            logits, metadata[rank], _FakeGroup(candidates, rank)
                        )
                        torch.testing.assert_close(result, expected)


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


if __name__ == "__main__":
    unittest.main()
