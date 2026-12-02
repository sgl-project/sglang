"""DSpark verify on vocabulary-sharded target logits (SGLANG_ENABLE_SHARDED_VERIFY).

TP is simulated on one device: a fake group's ``all_gather_into_tensor`` joins the
ranks' tensors in rank order. The accept on full rows is the reference. Triton
kernels run only under TRITON_INTERPRET=1 or on CUDA; elsewhere the greedy key
exchange is replaced by the argmax over the joined rows, and the sampled accept's
kernels by recorders.
"""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import msgspec
import torch

from sglang.kernels.ops.speculative.dspark import sharded_accept_hip
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.sampling.sampling_batch_info import SamplingFacts
from sglang.srt.sampling.sampling_pipeline import VerifyStep
from sglang.srt.speculative import sharded_verify
from sglang.srt.speculative.dspark_components import dspark_verify, dspark_worker_v2
from sglang.srt.speculative.dspark_components.dspark_draft import DraftBlockResult
from sglang.srt.speculative.dspark_components.dspark_verify import (
    DsparkVerifyEpilogue,
    accept_draft_tokens,
)
from sglang.srt.speculative.dspark_components.dspark_worker_v2 import DSparkWorkerV2
from sglang.srt.speculative.sharded_verify import (
    VocabShard,
    key_splits,
    shard_keys,
    sharded_target_tokens,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

TP, WIDTH, BS, STRIDE = 4, 40, 3, 6
VOCAB = TP * WIDTH
_TRITON = torch.cuda.is_available() or os.environ.get("TRITON_INTERPRET") == "1"


class _FakeGroup:
    """all_gather_into_tensor over every rank's tensor, held on one device."""

    def __init__(self, per_rank):
        self.per_rank, self.world_size = list(per_rank), len(per_rank)
        self.gathers = 0

    def all_gather_into_tensor(self, output, input):
        self.gathers += 1
        output.copy_(torch.cat([t.reshape(-1) for t in self.per_rank]))


class _NoSync:
    def sync(self, site, values):
        return values

    def enabled(self, site):
        return False


def _split(full):
    return [part.contiguous() for part in full.split(WIDTH, dim=1)]


def _target_shard(rank=0):
    return VocabShard(start=rank * WIDTH, valid=WIDTH, vocab_size=VOCAB)


def _greedy_case(seed=0):
    """Candidates and full target rows whose argmax matches the drafts for 0, 2 and
    all positions; row 0 holds a tie across shards (token 5 against 2 * WIDTH + 7)."""
    torch.manual_seed(seed)
    candidates = torch.randint(0, VOCAB, (BS, STRIDE))
    predict = torch.randint(0, VOCAB, (BS, STRIDE))
    predict[1, :2] = candidates[1, 1:3]
    predict[2, :-1] = candidates[2, 1:]
    full = torch.randn(BS * STRIDE, VOCAB)
    full.scatter_(1, predict.view(-1, 1), 50.0)
    full[0, 5] = full[0, 2 * WIDTH + 7] = 60.0
    return candidates, full.bfloat16()


def _argmax_exchange(full):
    """The key exchange's result over the joined rows, for CPU runs."""

    def tokens(*, logits, shard, tp_group):
        assert logits.shape[1] == WIDTH and shard.vocab_size == VOCAB
        return torch.argmax(full.float()[:, :VOCAB], dim=-1)

    return tokens


def _tp_group(per_rank=()):
    return patch.object(
        dspark_verify,
        "get_parallel",
        return_value=SimpleNamespace(tp_group=_FakeGroup(per_rank)),
    )


def _greedy_block(greedy=True):
    return DraftBlockResult(
        draft_tokens=torch.zeros(BS, STRIDE - 1, dtype=torch.int64),
        corrected_logits=None,
        greedy_mask=torch.full((BS,), greedy),
        temperatures=torch.ones(BS),
        greedy_draft=True,
    )


_GREEDY = dict(all_greedy=True, any_greedy=True)


def _sampling(**facts):
    """A batch's sampling info; by default row 0 greedy, the rest temperature-only."""
    return SimpleNamespace(
        temperatures=torch.ones(BS, 1),
        facts=SamplingFacts(**{"any_greedy": True, **facts}),
    )


class TestKeyExchange(CustomTestCase):
    @unittest.skipUnless(_TRITON, "needs CUDA or TRITON_INTERPRET=1")
    def test_shard_tokens_match_argmax(self):
        device = "cuda" if torch.cuda.is_available() else "cpu"
        _, full = _greedy_case()
        full = full.to(device)
        full[1].fill_(1.5)
        full[2].zero_()
        parts = _split(full)
        splits = key_splits(WIDTH)
        keys = [
            shard_keys(part, _target_shard(r), splits) for r, part in enumerate(parts)
        ]
        with patch.object(sharded_verify, "_is_hip", True):
            got = sharded_target_tokens(parts[0], _target_shard(0), _FakeGroup(keys))
        self.assertTrue(torch.equal(got, torch.argmax(full.float(), dim=-1)))


class TestAcceptOnShards(CustomTestCase):
    def _accept(self, *, target_logits, target_shard=None, verify_lens=None, **kw):
        return accept_draft_tokens(
            candidates=kw.pop("candidates"),
            target_logits=target_logits,
            draft_block=kw.pop("draft_block", _greedy_block()),
            sampling_info=kw.pop("sampling_info", _sampling(**_GREEDY)),
            draft_input=None,
            gamma=STRIDE - 1,
            verify_num_draft_tokens=STRIDE,
            cutoff_layout=(
                None
                if verify_lens is None
                else SimpleNamespace(verify_lens=verify_lens)
            ),
            target_shard=target_shard,
        )

    def test_greedy_on_shards_equals_full_rows(self):
        ragged = torch.tensor([STRIDE, 2, 3])
        for seed in (0, 1):
            for verify_lens in (None, ragged):
                candidates, full = _greedy_case(seed)
                with self.subTest(seed=seed, ragged=verify_lens is not None):
                    want = self._accept(
                        candidates=candidates,
                        target_logits=full.float(),
                        verify_lens=verify_lens,
                    )
                    exchange = MagicMock(side_effect=_argmax_exchange(full))
                    with (
                        _tp_group(),
                        patch.object(dspark_verify, "sharded_target_tokens", exchange),
                    ):
                        got = self._accept(
                            candidates=candidates,
                            target_logits=_split(full)[0],
                            target_shard=_target_shard(0),
                            verify_lens=verify_lens,
                        )
                    exchange.assert_called_once()
                    for g, w in zip(got, want):
                        self.assertTrue(torch.equal(g.long(), w.long()))

    def _sampled_block(self, draft_start=0):
        return DraftBlockResult(
            draft_tokens=torch.zeros(BS, STRIDE - 1, dtype=torch.int64),
            corrected_logits=torch.zeros(BS, STRIDE - 1, WIDTH),
            greedy_mask=torch.tensor([True, False, False]),
            temperatures=torch.ones(BS),
            greedy_draft=False,
            vocab_shard=SimpleNamespace(
                start=draft_start,
                width=WIDTH,
                gather=SimpleNamespace(gather_stacked=lambda t: t),
            ),
            noise=SimpleNamespace(key=7, offset=torch.zeros(1, dtype=torch.int64)),
        )

    def test_mixed_batch_reads_the_target_shard(self):
        candidates, full = _greedy_case()
        sampled = (
            torch.tensor([4, 1, 2], dtype=torch.int32),
            torch.tensor([9, 8, 7]),
            torch.zeros(BS, dtype=torch.int32),
        )
        greedy_want = self._accept(candidates=candidates, target_logits=full.float())
        for target_shard in (None, _target_shard(0)):
            recorder = MagicMock(return_value=sampled)
            logits = full.float() if target_shard is None else _split(full)[0]
            with (
                self.subTest(on_shards=target_shard is not None),
                _tp_group(),
                patch.object(dspark_verify, "accept_sampling_sharded", recorder),
                patch.object(
                    dspark_verify, "sharded_target_tokens", _argmax_exchange(full)
                ),
            ):
                got = self._accept(
                    candidates=candidates,
                    target_logits=logits,
                    target_shard=target_shard,
                    draft_block=self._sampled_block(),
                    sampling_info=_sampling(),
                )
            kwargs = recorder.call_args.kwargs
            self.assertIs(kwargs["target_logits"], logits)
            want_start = None if target_shard is None else 0
            self.assertEqual(kwargs["target_start"], want_start)
            self.assertEqual((kwargs["vocab_start"], kwargs["width"]), (0, WIDTH))
            correct_len, bonus, _ = got
            # Row 0 is greedy (the accept on the joined rows), rows 1-2 sampled.
            self.assertEqual(int(correct_len[0]), int(greedy_want[0][0]))
            self.assertEqual(int(bonus[0]), int(greedy_want[1][0]))
            self.assertEqual(correct_len[1:].tolist(), [1, 2])
            self.assertEqual(bonus[1:].tolist(), [8, 7])

    def test_sampled_rows_need_matching_shards(self):
        candidates, full = _greedy_case()
        with self.assertRaises(ValueError):
            self._accept(
                candidates=candidates,
                target_logits=_split(full)[0],
                target_shard=_target_shard(0),
                draft_block=self._sampled_block(draft_start=WIDTH),
                sampling_info=_sampling(any_greedy=False),
            )
        with self.assertRaises(ValueError):
            self._accept(
                candidates=candidates,
                target_logits=_split(full)[0],
                target_shard=_target_shard(0),
                draft_block=_greedy_block(greedy=False),
                sampling_info=_sampling(any_greedy=False),
            )


class TestSampledAcceptOnTargetShard(CustomTestCase):
    # The Triton interpreter rejects this kernel's load masks, so it needs a GPU.
    @unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
    def test_shard_columns_equal_full_rows(self):
        """The sharded chain rule reads the same target columns from this rank's
        vocab shard (target_start 0) as from full rows."""
        device = "cuda"
        torch.manual_seed(0)
        start = 2 * WIDTH
        full = torch.randn(BS * STRIDE, VOCAB, device=device)
        common = dict(
            candidates=torch.randint(start, start + WIDTH, (BS, STRIDE), device=device),
            draft_logits=torch.randn(BS, STRIDE - 1, WIDTH, device=device),
            temperatures=torch.full((BS,), 0.7, device=device),
            vocab_start=start,
            width=WIDTH,
            gather_stacked=lambda t: t,
            key=7,
            offset=torch.zeros(1, dtype=torch.int64, device=device),
        )
        want = sharded_accept_hip.accept_sampling_sharded(target_logits=full, **common)
        got = sharded_accept_hip.accept_sampling_sharded(
            target_logits=full[:, start : start + WIDTH].contiguous(),
            target_start=0,
            **common,
        )
        for g, w in zip(got, want):
            self.assertTrue(torch.equal(g, w))


class TestEpilogueOnShards(CustomTestCase):
    def _capture(self, logits, vocab_shard, candidates, fused):
        """The static verify graph's in-graph accept, through its capture hook."""
        epilogue = DsparkVerifyEpilogue(
            max_bs=BS + 1,
            verify_num_draft_tokens=STRIDE,
            device="cpu",
            tp_sync=_NoSync(),
            fused_accept_tail=fused,
        )
        rows = candidates.numel()
        epilogue.capture_hook(
            SimpleNamespace(
                model_runner=SimpleNamespace(is_draft_worker=False),
                ragged_verify_mode=False,
            ),
            LogitsProcessorOutput(
                next_token_logits=logits,
                hidden_states=torch.zeros(rows, 4),
                next_token_logits_vocab_shard=vocab_shard,
            ),
            SimpleNamespace(
                forward_mode=SimpleNamespace(is_target_verify=lambda: True),
                batch_size=BS,
                input_ids=candidates.view(-1),
                seq_lens=torch.tensor([7, 11, 13]),
                req_pool_indices=torch.arange(BS),
                out_cache_loc=torch.zeros(rows, dtype=torch.int64),
                positions=torch.zeros(rows, dtype=torch.int64),
            ),
            rows,
        )
        return msgspec.structs.asdict(epilogue.read_accept(BS))

    def test_in_graph_greedy_accept_reads_the_shard_keys(self):
        candidates, full = _greedy_case()
        for fused in (False, True):
            with self.subTest(fused=fused):
                want = self._capture(full.float(), None, candidates, fused)
                exchange = MagicMock(side_effect=_argmax_exchange(full))
                with (
                    _tp_group(),
                    patch.object(dspark_verify, "sharded_target_tokens", exchange),
                ):
                    got = self._capture(
                        _split(full)[0], _target_shard(0), candidates, fused
                    )
                exchange.assert_called_once()
                for field, value in want.items():
                    self.assertTrue(torch.equal(got[field], value), field)


def _spec(**overrides):
    fields = dict(
        speculative_use_rejection_sampling=False,
        speculative_use_block_verification=False,
        speculative_accept_threshold_single=1.0,
        speculative_accept_threshold_acc=1.0,
    )
    fields.update(overrides)
    return SimpleNamespace(**fields)


class TestPerStepKeep(CustomTestCase):
    def _keeps(
        self,
        *,
        opted_in=True,
        temperature_keys=True,
        return_logprob=False,
        sampling_mask=None,
        **facts,
    ):
        worker = SimpleNamespace(
            _target_vocab_shard=_target_shard(0) if opted_in else None,
            _target_temperature_keys=temperature_keys,
        )
        draft_block = DraftBlockResult(
            draft_tokens=torch.zeros(BS, STRIDE - 1, dtype=torch.int64),
            corrected_logits=None,
            greedy_mask=torch.zeros(BS, dtype=torch.bool),
            temperatures=torch.ones(BS),
            greedy_draft=False,
            vocab_shard=SimpleNamespace(start=0, width=WIDTH),
        )
        verify = VerifyStep(
            batch=SimpleNamespace(
                return_logprob=return_logprob,
                sampling_info=SimpleNamespace(
                    facts=SamplingFacts(**facts),
                    sampling_mask_batch_indices=sampling_mask,
                ),
            ),
            rows=None,
            watermark=None,
        )
        with patch.object(dspark_worker_v2, "get_spec", return_value=_spec()):
            return DSparkWorkerV2._keeps_target_vocab_shards(
                worker, verify=verify, draft_block=draft_block
            )

    def test_keep_or_gather_table(self):
        greedy = _GREEDY
        table = {
            "greedy": (True, greedy),
            "temperature": (True, {}),
            "temperature, no keys": (False, dict(temperature_keys=False)),
            "greedy, no keys": (True, dict(temperature_keys=False, **greedy)),
            "top-k": (False, dict(need_top_k=True)),
            "top-p": (False, dict(need_top_p=True)),
            "min-p": (False, dict(need_min_p=True)),
            "seed": (False, dict(seeded=True)),
            "greedy with seed": (True, dict(seeded=True, **greedy)),
            "penalty": (False, dict(penalties=True)),
            "logit bias": (False, dict(logit_bias=True, **greedy)),
            "custom processor": (False, dict(custom_logit_processor=True)),
            "watermark": (False, dict(watermark=True, **greedy)),
            "sanitize": (False, dict(sanitize=True, **greedy)),
            "sampling mask": (False, dict(sampling_mask=torch.zeros(1), **greedy)),
            "logprobs": (False, dict(return_logprob=True, **greedy)),
            "grammar": (False, dict(grammar=True, **greedy)),
            "not opted in": (False, dict(opted_in=False, **greedy)),
        }
        for name, (want, kw) in table.items():
            with self.subTest(name):
                self.assertEqual(self._keeps(**kw), want)


if __name__ == "__main__":
    unittest.main()
