"""Vocabulary-shard equivalence and stock fallback coverage."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.distributed.device_communicators.vocab_exchange import (
    gather_full_logits,
)
from sglang.srt.environ import envs
from sglang.srt.sampling.sampling_batch_info import SamplingFacts
from sglang.srt.speculative import chain_topp_sampling, eagle_utils
from sglang.srt.speculative.sharded_verify import (
    VocabShard,
    key_splits,
    keys_to_tokens,
    shard_keys,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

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


class _FakeCudaTensor:
    """Minimal FP32 CUDA-like tensor view for CPU gating tests without a GPU."""

    def __init__(self, shape, *, dtype=torch.float32, last_stride=1, device_index=0):
        self.shape = shape
        self.dtype = dtype
        self.is_cuda = True
        self.device = torch.device("cuda", device_index)
        self._last_stride = last_stride

    def dim(self):
        return len(self.shape)

    def stride(self, axis):
        return (
            self._last_stride if axis in (-1, len(self.shape) - 1) else self.shape[-1]
        )


class TestChainToppSamplingGate(CustomTestCase):
    def _eligible_kwargs(self):
        return dict(
            logits=_FakeCudaTensor((8, 151552)),
            temperatures=_FakeCudaTensor((2, 1)),
            need_top_k=False,
            need_min_p=False,
            has_seed=False,
            has_grammar=False,
            chain=True,
            threshold_single=1.0,
            threshold_acc=1.0,
            simulate_token_mode_ok=True,
        )

    def test_missing_flashinfer_op_falls_back_cleanly(self):
        with (
            envs.SGLANG_OPT_SPEC_CHAIN_TOPP_SAMPLING.override(True),
            patch.object(
                chain_topp_sampling, "cluster_top_p_sampling_from_logits", None
            ),
        ):
            self.assertFalse(
                chain_topp_sampling.chain_topp_applies(**self._eligible_kwargs())
            )
            self.assertIsNone(
                chain_topp_sampling.chain_topp_sample(
                    logits=torch.zeros((4, 64), dtype=torch.float32),
                    temperatures=torch.ones((1, 1), dtype=torch.float32),
                    top_ps=None,
                    num_draft=4,
                    want_argmax=False,
                )
            )

    def test_chain_topp_applies_enforces_semantic_and_arch_guards(self):
        base = self._eligible_kwargs()
        disallowed = [
            ("has_seed", True),
            ("has_grammar", True),
            ("need_top_k", True),
            ("need_min_p", True),
            ("chain", False),
            ("threshold_single", 0.9),
            ("threshold_acc", 0.9),
            ("simulate_token_mode_ok", False),
            ("logits", _FakeCudaTensor((8, 151552), dtype=torch.bfloat16)),
            ("logits", _FakeCudaTensor((8, 151552), last_stride=2)),
            ("logits", _FakeCudaTensor((8, chain_topp_sampling._MAX_VOCAB + 1))),
            ("temperatures", _FakeCudaTensor((3, 1))),
        ]
        with (
            envs.SGLANG_OPT_SPEC_CHAIN_TOPP_SAMPLING.override(True),
            patch.object(
                chain_topp_sampling, "cluster_top_p_sampling_from_logits", object()
            ),
        ):
            with patch.object(
                chain_topp_sampling, "_is_sm90_or_newer", return_value=True
            ):
                self.assertTrue(chain_topp_sampling.chain_topp_applies(**base))
                for key, val in disallowed:
                    with self.subTest(key=key, val=val):
                        self.assertFalse(
                            chain_topp_sampling.chain_topp_applies(**{**base, key: val})
                        )

            with patch.object(
                chain_topp_sampling, "_is_sm90_or_newer", return_value=False
            ):
                self.assertFalse(chain_topp_sampling.chain_topp_applies(**base))

    def test_tree_accept_forwards_sampling_seeds_and_grammar_to_gate(self):
        # Guards against attribute typos on sampling_info.sampling_seeds / facts.grammar.
        captured = {}

        def _capture_applies(**kwargs):
            captured.update(kwargs)
            return False

        bs, num_draft, vocab = 2, 4, 32
        sampling_info = SimpleNamespace(
            facts=SamplingFacts(need_top_p=True, grammar=True),
            temperatures=torch.ones((bs, 1), dtype=torch.float32),
            top_ps=torch.full((bs,), 0.9, dtype=torch.float32),
            sampling_seeds=torch.tensor([11, 22], dtype=torch.int64),
        )
        zeros = torch.zeros((bs, num_draft), dtype=torch.int32)
        verify_input = SimpleNamespace(
            draft_token_num=num_draft,
            max_tree_depth=num_draft,
            tree_topk=1,
            retrieve_index=zeros,
            retrieve_next_token=zeros,
            retrieve_next_sibling=zeros,
            draft_probs=None,
        )
        fake_spec = SimpleNamespace(
            speculative_use_rejection_sampling=False,
            speculative_accept_threshold_single=1.0,
            speculative_accept_threshold_acc=1.0,
            speculative_use_block_verification=False,
        )

        class _StopAfterGate(RuntimeError):
            pass

        with (
            patch.object(eagle_utils, "get_spec", return_value=fake_spec),
            patch.object(eagle_utils, "_verify_uses_greedy", return_value=False),
            patch.object(eagle_utils, "_chain_accept_applies", return_value=True),
            patch.object(
                eagle_utils, "chain_topp_applies", side_effect=_capture_applies
            ),
            patch.object(eagle_utils, "_verify_outputs", side_effect=_StopAfterGate()),
            self.assertRaises(_StopAfterGate),
        ):
            eagle_utils._tree_accept(
                verify_input=verify_input,
                batch=SimpleNamespace(device="cpu", seq_lens=torch.tensor([4, 5])),
                logits_output=SimpleNamespace(),
                next_token_logits=torch.zeros((bs * num_draft, vocab)),
                vocab_shard=None,
                sampling_info=sampling_info,
                candidates=zeros,
                uno_target_max_top_k=None,
                watermark=False,
                simulated_acc_len=None,
                simulated_acc_len_rng=None,
                sparse_bonus_argmax=False,
                local_keys=None,
            )

        self.assertTrue(captured["has_seed"])
        self.assertTrue(captured["has_grammar"])
        self.assertTrue(captured["chain"])

    def test_chain_topp_sample_forwards_group_size_and_argmax(self):
        calls = []

        def _fake_fi_op(
            logits, temperatures, top_ps, *, group_size, seed, state, return_argmax
        ):
            calls.append((group_size, seed, state, return_argmax))
            toks = torch.arange(logits.shape[0], dtype=torch.int32)
            return (toks, toks + 100) if return_argmax else toks

        fake_state = torch.zeros((4,), dtype=torch.int64)
        logits = torch.zeros((8, 64), dtype=torch.float32)
        temps = torch.ones((2, 1), dtype=torch.float32)

        with (
            patch.object(
                chain_topp_sampling, "cluster_top_p_sampling_from_logits", _fake_fi_op
            ),
            patch.object(chain_topp_sampling, "_state_for", return_value=fake_state),
            patch.object(chain_topp_sampling, "_seed", return_value=4242),
        ):
            tok_only, amax_none = chain_topp_sampling.chain_topp_sample(
                logits=logits,
                temperatures=temps,
                top_ps=None,
                num_draft=4,
                want_argmax=False,
            )
            tok_both, amax_both = chain_topp_sampling.chain_topp_sample(
                logits=logits,
                temperatures=temps,
                top_ps=None,
                num_draft=4,
                want_argmax=True,
            )

        self.assertIsNone(amax_none)
        self.assertEqual(tok_only.tolist(), list(range(8)))
        self.assertEqual(tok_both.tolist(), list(range(8)))
        self.assertEqual(amax_both.tolist(), list(range(100, 108)))
        self.assertEqual(calls[0][:2], (4, 4242))
        self.assertIs(calls[0][2], fake_state)
        self.assertFalse(calls[0][3])
        self.assertTrue(calls[1][3])


if __name__ == "__main__":
    unittest.main()
