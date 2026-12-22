"""Vocabulary-shard equivalence and stock fallback coverage."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.kernels.ops.speculative.topk1 import draft_topk1_postprocess
from sglang.srt.distributed.device_communicators.vocab_exchange import (
    gather_full_logits,
)
from sglang.srt.layers.logits_layout import LogitsLayout
from sglang.srt.layers.logits_processor import (
    LogitsMetadata,
    LogitsProcessor,
)
from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.sampling.sampling_batch_info import SamplingFacts
from sglang.srt.speculative import eagle_worker_common, eagle_worker_v2, sharded_verify
from sglang.srt.speculative.eagle_worker_v2 import EagleDraftWorker
from sglang.srt.speculative.sharded_verify import (
    VocabShard,
    key_splits,
    keys_to_tokens,
    shard_keys,
)
from sglang.srt.speculative.spec_utils import draft_top1_proposal
from sglang.test.ci.ci_register import register_cpu_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase, published_topology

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


def _none(*_):
    return None


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
class TestShardedDraftTop1(CustomTestCase):
    def test_matches_stock_draft_top1(self):
        full = (torch.randn(8, VOCAB, device="cuda") * 4).bfloat16()
        peak = float(full.float().max()) + 1
        full[1, 7], full[1, 9] = float("nan"), peak
        # TP 4; the padded tail holds the largest values and must never win
        width = VOCAB // 4 + 64
        padded = torch.nn.functional.pad(full, (0, 4 * width - VOCAB), value=peak + 1)
        shards = [part.contiguous() for part in padded.split(width, dim=1)]

        def shard(rank):
            valid = min(width, VOCAB - rank * width)
            return VocabShard(start=rank * width, valid=valid, vocab_size=VOCAB)

        keys = [
            shard_keys(logits=s, shard=shard(r), splits=key_splits(width))
            for r, s in enumerate(shards)
        ]
        layout = LogitsLayout(kind="vocab", vocab=shard(0))
        with (
            patch.multiple(sharded_verify, _ll_keys=_none, _mc_gather_keys=_none),
            patch.object(LogitsLayout, "process_group", return_value=_FakeGroup(keys)),
        ):
            got = draft_top1_proposal(shards[0], logits_layout=layout)
        want = draft_topk1_postprocess(
            next_token_logits=full,
            positions=torch.zeros(8, dtype=torch.long).cuda(),
        )
        self.assertTrue(all(torch.equal(g, w) for g, w in zip(got, want)))


class TestShardedDraftGate(CustomTestCase):
    def test_only_the_stock_draft_top1_forwards_keep_vocab_shards(self):
        with published_topology():
            lm_head = VocabParallelEmbedding(64, 2, enable_tp=False)

        def keeps_shards(
            mode=ForwardMode.DECODE,
            target="Qwen3_5MoeForCausalLM",
            megakernel=None,
            rejection=False,
            hot_token_id=None,
            tp_group=None,
            draft_vocab=64,
        ):
            target_model = type(target, (torch.nn.Module,), {})()
            draft = torch.nn.Module()
            with published_topology():
                target_model.logits_processor = LogitsProcessor(
                    SimpleNamespace(vocab_size=64)
                )
                draft.logits_processor = processor = LogitsProcessor(
                    SimpleNamespace(vocab_size=draft_vocab)
                )
            # The topology fixture is single-rank. Model the TP-eligible LM head.
            processor._sharded_verify_eligible = True
            target_worker = SimpleNamespace(
                model_config=SimpleNamespace(vocab_size=64),
                model_runner=SimpleNamespace(model=target_model),
            )
            worker = SimpleNamespace(
                hot_token_id=hot_token_id,
                parallel_layout=SimpleNamespace(tp_group=tp_group),
                draft_runner=SimpleNamespace(
                    model=draft, model_config=processor.config
                ),
                target_worker=target_worker,
            )
            spec = SimpleNamespace(speculative_use_rejection_sampling=rejection)
            with patch.multiple(
                eagle_worker_v2,
                _is_cuda=True,
                get_spec=lambda: spec,
                built_megakernel=lambda model: megakernel,
            ):
                eagle_worker_common.bind_eagle_runtime_hooks(
                    target_worker,
                    supports_sharded_verify=True,
                    sharded_draft_model=EagleDraftWorker.sharded_top1_model(worker),
                )
            shards = processor._batch_vocab_shards(SimpleNamespace(forward_mode=mode))
            metadata = LogitsMetadata(forward_mode=mode, verify_vocab_shards=shards)
            return processor._verify_vocab_shard(lm_head, metadata) is not None

        self.assertTrue(keeps_shards())
        self.assertTrue(keeps_shards(mode=ForwardMode.DRAFT_EXTEND_V2))
        self.assertFalse(keeps_shards(mode=ForwardMode.EXTEND))
        self.assertFalse(keeps_shards(target="LlamaForCausalLM"))
        self.assertFalse(keeps_shards(megakernel=object()))
        self.assertFalse(keeps_shards(rejection=True))
        self.assertFalse(keeps_shards(hot_token_id=torch.arange(4)))
        self.assertFalse(keeps_shards(tp_group=object()))
        self.assertFalse(keeps_shards(draft_vocab=32))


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
