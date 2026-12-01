"""Vocabulary-sharded argmax verify on ROCm across two real ranks.

On HIP the key exchange skips the NVLink LL / multimem paths and all-gathers the
keys, and the verify result reaches the TP group as one packed broadcast.
"""

import socket
import unittest
from types import SimpleNamespace
from unittest import mock

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from sglang.srt.sampling.sampling_batch_info import SamplingFacts
from sglang.srt.speculative import sharded_verify
from sglang.srt.speculative.sharded_verify import (
    VocabShard,
    key_splits,
    reduce_sharded_token_keys,
    sampling_allows_vocab_shards,
    shard_keys,
)
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=60, stage="extra-a", runner_config="2-gpu-large-amd")

_IS_HIP = torch.cuda.is_available() and torch.version.hip is not None
VOCAB = 154880
WORLD = 2


class _Group:
    """The two collectives the verify path calls on sglang's TP group."""

    world_size = WORLD

    def all_gather_into_tensor(self, output, input):
        dist.all_gather_into_tensor(output, input)

    def broadcast(self, tensor, src):
        dist.broadcast(tensor, src=src)


def _full_logits():
    gen = torch.Generator(device="cuda").manual_seed(0)
    full = (torch.randn(9, VOCAB, generator=gen, device="cuda") * 4).bfloat16()
    peak = full.float().max().item() + 1
    full[0, [5, VOCAB // 2, VOCAB - 3]] = peak  # tie across ranks: rank 0 wins
    full[1, [VOCAB // 2, VOCAB - 3]] = peak  # tie inside rank 1
    full[2].fill_(1.5)
    full[3].zero_()
    full[4].fill_(-float("inf"))
    full[5, VOCAB - 1] = peak  # last column of the last shard
    return full


def _check_keys(rank, group):
    full = _full_logits()
    want = torch.argmax(full.float(), dim=-1)
    width = -(-VOCAB // WORLD)
    start = rank * width
    part = full[:, start : start + width].contiguous()
    shard = VocabShard(start=start, valid=part.shape[1], vocab_size=VOCAB)
    for splits in (1, key_splits(width)):
        keys = shard_keys(part, shard, splits)
        with (
            mock.patch.object(
                sharded_verify, "_ll_keys", side_effect=AssertionError("LL on HIP")
            ),
            mock.patch.object(
                sharded_verify,
                "_mc_gather_keys",
                side_effect=AssertionError("mc on HIP"),
            ),
        ):
            tokens = reduce_sharded_token_keys(keys, group, splits=splits)
        assert torch.equal(tokens.long(), want), (rank, splits, tokens, want)


def _check_packed_broadcast(rank, group):
    from sglang.srt.speculative.eagle_utils import _verify_outputs

    rows, bs, depth = 12, 3, 4
    predict, accept_index, num_correct, out = _verify_outputs(
        rows=rows, bs=bs, depth=depth, device="cuda", packed=True
    )
    assert torch.all(predict == 0) and torch.all(accept_index == -1)
    want_predict = torch.arange(rows, dtype=torch.int32, device="cuda") + 100
    want_accept = torch.arange(bs * depth, dtype=torch.int32, device="cuda")
    want_accept = want_accept.view(bs, depth)
    want_num_correct = torch.tensor([3, 0, 2], dtype=torch.int32, device="cuda")
    if rank == 0:
        predict.copy_(want_predict)
        accept_index.copy_(want_accept)
        num_correct.copy_(want_num_correct)
    else:
        num_correct.fill_(-7)
    group.broadcast(out, src=0)
    assert torch.equal(predict, want_predict), (rank, predict)
    assert torch.equal(accept_index, want_accept), (rank, accept_index)
    assert torch.equal(num_correct, want_num_correct), (rank, num_correct)


def _worker(rank, port):
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl",
        rank=rank,
        world_size=WORLD,
        init_method=f"tcp://127.0.0.1:{port}",
        device_id=torch.device("cuda", rank),
    )
    try:
        group = _Group()
        _check_keys(rank, group)
        _check_packed_broadcast(rank, group)
        dist.barrier()
    finally:
        dist.destroy_process_group()


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@unittest.skipUnless(_IS_HIP, "HIP-only path")
class TestHipArgmaxVerifyGate(CustomTestCase):
    """Without rejection sampling, ROCm verify commits every row's argmax, so a
    temperature or truncating row can still take the shards."""

    def _allows(self, rejection, facts, return_logprob=False):
        spec = SimpleNamespace(speculative_use_rejection_sampling=rejection)
        with mock.patch("sglang.srt.runtime_context.get_spec", return_value=spec):
            return sampling_allows_vocab_shards(
                facts, return_logprob=return_logprob, has_local_keys=False
            )

    def test_gate(self):
        sampled, top_p = SamplingFacts(), SamplingFacts(need_top_p=True)
        self.assertTrue(self._allows(False, sampled))
        self.assertTrue(self._allows(False, top_p))
        self.assertFalse(self._allows(True, sampled))
        self.assertTrue(self._allows(True, SamplingFacts(all_greedy=True)))
        self.assertFalse(self._allows(False, sampled, return_logprob=True))
        self.assertFalse(self._allows(False, SamplingFacts(grammar=True)))


@unittest.skipUnless(
    _IS_HIP and torch.cuda.device_count() >= WORLD, "needs two HIP devices"
)
class TestHipShardedVerifyTp2(CustomTestCase):
    def test_keys_and_packed_broadcast(self):
        mp.spawn(_worker, args=(_free_port(),), nprocs=WORLD, join=True)


if __name__ == "__main__":
    unittest.main()
