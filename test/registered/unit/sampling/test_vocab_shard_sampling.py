"""Decode sampling from vocabulary shards: eligibility, and equivalence with the
stock full-vocabulary filtering and draws."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import msgspec
import torch
from torch import nn

from sglang.srt.environ import envs
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.layers.sampler import top_k_top_p_min_p_filter_sorted_probs_torch
from sglang.srt.model_executor import model_runner
from sglang.srt.sampling.sampling_batch_info import SamplingFacts
from sglang.srt.sampling.sampling_params import TOP_K_ALL
from sglang.srt.sampling.vocab_shard_sampling import (
    MAX_VOCAB_SHARD_TOP_K,
    filter_candidate_probs,
    merge_shard_candidates,
    pack_shard_candidates,
    sample_from_candidates,
    shard_logsumexp,
    vocab_shard_top_k,
)
from sglang.srt.speculative.sharded_verify import VocabShard
from sglang.test.ci.ci_register import register_cpu_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")
register_cuda_ci(est_time=30, stage="base-b", runner_config="1-gpu-small")


def _info(temps, top_ks, top_ps, min_ps, device="cpu", facts=None, **overrides):
    """The sampling info fields the shard sampler reads; `facts` overrides
    stage facts (penalties, grammar, ...), `overrides` other fields."""
    top_ks = torch.tensor(top_ks, dtype=torch.int32, device=device)
    top_ps = torch.tensor(top_ps, dtype=torch.float32, device=device)
    min_ps = torch.tensor(min_ps, dtype=torch.float32, device=device)
    info = SimpleNamespace(
        temperatures=torch.tensor(temps, dtype=torch.float32, device=device).view(
            -1, 1
        ),
        top_ks=top_ks,
        top_ps=top_ps,
        min_ps=min_ps,
        facts=msgspec.structs.replace(
            SamplingFacts.from_top_ks(
                int(top_ks.min()),
                int(top_ks.max()),
                need_top_p=bool((top_ps != 1.0).any()),
                need_min_p=bool((min_ps > 0).any()),
            ),
            **(facts or {}),
        ),
        sampling_seeds=None,
        sampling_mask_batch_indices=None,
    )
    for name, value in overrides.items():
        setattr(info, name, value)
    return info


def _cpu(info):
    return SimpleNamespace(
        **{n: v.cpu() if torch.is_tensor(v) else v for n, v in vars(info).items()}
    )


def _shards(vocab: int, tp: int):
    width = -(-vocab // tp)
    return [
        VocabShard(
            start=r * width, valid=min(width, vocab - r * width), vocab_size=vocab
        )
        for r in range(tp)
    ]


def _stock_filtered(logits: torch.Tensor, info) -> tuple[torch.Tensor, torch.Tensor]:
    """The pytorch sampling backend's filtered weights: sorted full-vocabulary
    probabilities after top-k, top-p and min-p, with their token ids."""
    probs = torch.softmax(logits.float() / info.temperatures, dim=-1)
    probs_sort, probs_idx = probs.sort(dim=-1, descending=True)
    top_k_top_p_min_p_filter_sorted_probs_torch(
        probs_sort, info.top_ks, info.top_ps, info.min_ps, info.facts.need_min_p
    )
    return probs_sort, probs_idx


def _shard_of(logits, shard):
    """This rank's [rows, valid] slice of full-vocabulary logits."""
    return logits[:, shard.start : shard.start + shard.valid].contiguous()


def _pack(logits, shard, temps, k):
    return pack_shard_candidates(_shard_of(logits, shard), shard, temps, k)


def _pack_reference(logits, shard, temps, k):
    """pack_shard_candidates with a stable sort and torch.logsumexp (runs on CPU):
    ties at the k-th place keep the lower token ids."""
    part = _shard_of(logits, shard)
    values, ids = part.sort(dim=-1, descending=True, stable=True)
    values, ids = values[:, :k], ids[:, :k]
    lse = torch.logsumexp(part.float() / temps.view(-1, 1), dim=-1)
    return torch.cat([values.float(), (ids + shard.start).float(), lse[:, None]], -1)


# Rows: top-k, top-k + top-p, min-p + top-k, min-p + top-p, strong min-p (fewer
# tokens than top_k), greedy row in a random batch, top-p that keeps ~1 token,
# temperature 2, temperature 0.5 + top-p, min-p + top-p + low temperature.
_ROWS = dict(
    temps=[1.0, 0.7, 1.0, 0.8, 1.3, 1.0, 1.0, 2.0, 0.5, 0.6],
    top_ks=[20, 64, 40, 64, 64, 1, 64, 64, 32, 50],
    top_ps=[1.0, 0.9, 1.0, 0.8, 1.0, 1.0, 0.05, 0.99, 0.95, 0.5],
    min_ps=[0.0, 0.0, 0.05, 0.1, 0.5, 0.0, 0.0, 0.0, 0.0, 0.01],
)


class TestEligibility(CustomTestCase):
    def test_greedy_and_bounded_top_k(self):
        greedy = _info([1.0, 1.0], [1, 1], [1.0, 1.0], [0.0, 0.0])
        self.assertEqual(
            vocab_shard_top_k(greedy, return_logprob=False, shard_valid=99), 1
        )
        mixed = _info([1.0, 0.7], [1, 20], [1.0, 0.95], [0.0, 0.1])
        self.assertEqual(
            vocab_shard_top_k(
                mixed, return_logprob=False, shard_valid=99, min_random_rows=2
            ),
            20,
        )
        # small random batches gather: the candidate path has a fixed cost
        self.assertIsNone(
            vocab_shard_top_k(
                mixed, return_logprob=False, shard_valid=99, min_random_rows=3
            )
        )
        self.assertEqual(
            vocab_shard_top_k(
                greedy, return_logprob=False, shard_valid=99, min_random_rows=3
            ),
            1,
        )

    def test_needs_full_logits(self):
        def k_of(info, **kwargs):
            kwargs.setdefault("return_logprob", False)
            kwargs.setdefault("shard_valid", 124160)
            kwargs.setdefault("min_random_rows", 1)
            return vocab_shard_top_k(info, **kwargs)

        base = dict(
            temps=[1.0, 1.0], top_ks=[20, 20], top_ps=[0.95, 0.95], min_ps=[0.0, 0.0]
        )
        self.assertEqual(k_of(_info(**base)), 20)
        self.assertIsNone(k_of(_info(**base), return_logprob=True))
        self.assertIsNone(k_of(_info(**base), shard_valid=19))
        self.assertIsNone(k_of(_info(**base), allow_random=False))
        unbounded = dict(base, top_ks=[20, TOP_K_ALL])
        self.assertIsNone(k_of(_info(**unbounded)))
        large = dict(base, top_ks=[20, MAX_VOCAB_SHARD_TOP_K + 1])
        self.assertIsNone(k_of(_info(**large)))
        for fact in (
            "penalties",
            "logit_bias",
            "custom_logit_processor",
            "watermark",
            "grammar",
            "sanitize",
        ):
            with self.subTest(fact=fact):
                self.assertIsNone(k_of(_info(**base, facts={fact: True})))
        for field, value in [
            ("sampling_seeds", torch.tensor([1, 2])),
            ("sampling_mask_batch_indices", torch.tensor([0])),
        ]:
            with self.subTest(field=field):
                self.assertIsNone(k_of(_info(**base, **{field: value})))
        # greedy batches stay on shards even where random rows may not
        greedy = _info([1.0, 1.0], [1, 1], [1.0, 1.0], [0.0, 0.0])
        self.assertEqual(k_of(greedy, allow_random=False), 1)


class _Head(nn.Module):
    """Stands in for the model's LogitsProcessor."""

    def __init__(self):
        super().__init__()
        self.enabled = False

    def enable_decode_vocab_shards(self) -> bool:
        self.enabled = True
        return True


class _Sampler:
    """Stands in for the stock Sampler."""

    use_ascend_backend = False


class TestEnableGate(CustomTestCase):
    """Which servers keep decode logits as vocabulary shards."""

    _PLAIN = SimpleNamespace(architectures=["Qwen3ForCausalLM"])
    _UOCR_V2 = SimpleNamespace(
        architectures=["UnlimitedOCRV2ForCausalLM"],
        sparse_attention_config={"training_stage": "dash"},
    )

    def _enabled(self, hf_config, model=None, tp_size=2, device="cuda") -> bool:
        model = nn.Module() if model is None else model
        model.lm_logits = _Head()
        runner = SimpleNamespace(
            is_draft_worker=False,
            device=device,
            spec_algorithm=SimpleNamespace(is_none=lambda: True),
            sampler=_Sampler(),
            model=model,
            model_config=SimpleNamespace(hf_config=hf_config),
        )
        with (
            patch.object(model_runner, "LogitsProcessor", _Head),
            patch.object(model_runner, "Sampler", _Sampler),
            patch.object(
                model_runner,
                "get_parallel",
                return_value=SimpleNamespace(tp_size=tp_size),
            ),
            envs.SGLANG_ENABLE_VOCAB_SHARD_SAMPLING.override(True),
        ):
            model_runner.ModelRunner.maybe_enable_decode_vocab_shards(runner)
        return model.lm_logits.enabled

    def test_plain_model_at_tp2(self):
        self.assertTrue(self._enabled(self._PLAIN))
        self.assertFalse(self._enabled(self._PLAIN, tp_size=1))

    def test_refuses_cpu(self):
        # CPU TP decode would launch the Triton shard kernels on CPU tensors.
        self.assertFalse(self._enabled(self._PLAIN, device="cpu"))

    def test_refuses_in_graph_greedy_argmax(self):
        # Unlimited-OCR v2 records argmax(next_token_logits) inside its decode
        # graphs and uses those ids for all-greedy batches.
        self.assertFalse(self._enabled(self._UOCR_V2))
        # v2 checkpoints may also publish the v1 architecture name
        v1_name = SimpleNamespace(
            architectures=["UnlimitedOCRForCausalLM"],
            sparse_attention_config={"training_stage": "dash"},
        )
        self.assertFalse(self._enabled(v1_name))

    def test_refuses_models_that_edit_logits_by_token_id(self):
        class _Masking(nn.Module):
            needs_full_vocab_decode_logits = True

        self.assertFalse(self._enabled(self._PLAIN, model=_Masking()))

    def test_logits_processor_with_post_processing_keeps_the_gather(self):
        # enable_decode_vocab_shards reads only these attributes and the
        # class's _get_logits.
        class _Stock:
            _get_logits = LogitsProcessor._get_logits

        class _PostProcessed:
            def _get_logits(self, *args, **kwargs):
                raise AssertionError("not called")

        eligible = dict(
            do_tensor_parallel_all_gather=True,
            use_attn_tp_group=False,
            do_tensor_parallel_all_gather_dp_attn=False,
            use_tp_lm_head_all_to_all=False,
            _lm_head_vp_group=None,
            return_full_logits=False,
            final_logit_softcapping=None,
            rl_on_policy_target=None,
            beam_trie_output_head=None,
            valid_vocab_size=None,
        )
        # A padded vocabulary is masked only when the shards are gathered.
        padded = dict(eligible, valid_vocab_size=100)
        # An LM head split over a vocab-parallel group holds a VP-relative shard.
        vocab_parallel = dict(eligible, _lm_head_vp_group=object())
        for case, cls, attrs, expected in (
            ("stock", _Stock, eligible, True),
            ("_get_logits override", _PostProcessed, eligible, False),
            ("padded vocabulary", _Stock, padded, False),
            ("LM-head VP group", _Stock, vocab_parallel, False),
        ):
            with self.subTest(case=case):
                head = cls()
                for name, value in attrs.items():
                    setattr(head, name, value)
                enabled = LogitsProcessor.enable_decode_vocab_shards(head)
                self.assertIs(enabled, expected)


class TestCandidateFiltering(CustomTestCase):
    def _check(self, device, tp, pack):
        gen = torch.Generator(device="cpu").manual_seed(3)
        rows, vocab, k = len(_ROWS["temps"]), 4096 + 7, 64
        # bf16 logits, as the LM head produces; ties are possible but only
        # matter at the top-k cut, where both sides keep tokens of equal value
        logits = (torch.randn(rows, vocab, generator=gen) * 3).bfloat16().to(device)
        info = _info(**_ROWS, device=device)
        gathered = torch.stack(
            [pack(logits, s, info.temperatures, k) for s in _shards(vocab, tp)]
        )
        values, ids, lse = merge_shard_candidates(gathered, k)
        probs = filter_candidate_probs(values, lse, info)
        ref_probs, ref_ids = _stock_filtered(logits, info)
        ref_probs, ref_ids = ref_probs[:, :k], ref_ids[:, :k]
        torch.testing.assert_close(probs, ref_probs, rtol=2e-5, atol=1e-7)
        # the same kept tokens, except that a tie at the cut may keep either
        # of two equal logits (bf16 has many ties)
        full = logits.float()
        for r in range(rows):
            kept = set(ids[r][probs[r] > 0].tolist())
            ref_kept = set(ref_ids[r][ref_probs[r] > 0].tolist())
            self.assertEqual(len(kept), len(ref_kept), f"row {r}")
            cut = full[r, list(ref_kept)].min()
            for token in kept ^ ref_kept:
                self.assertEqual(float(full[r, token]), float(cut), f"row {r}")
        # the rows keep what they should (the test would pass trivially otherwise)
        kept_counts = (probs > 0).sum(-1).tolist()
        self.assertEqual(kept_counts[0], 20)
        self.assertEqual(kept_counts[5], 1)
        self.assertEqual(kept_counts[6], 1)
        self.assertLess(kept_counts[4], 64)

    def test_matches_stock_filter_cpu(self):
        for tp in (2, 4):
            with self.subTest(tp=tp):
                self._check("cpu", tp, _pack_reference)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_matches_stock_filter_cuda(self):
        for tp in (2, 4):
            with self.subTest(tp=tp):
                self._check("cuda", tp, _pack)

    def test_ties_at_the_cut_keep_the_lower_token_ids(self):
        """As a stable full-vocabulary sort: of the tied 4s, top_k = 3 keeps
        the two with the lowest token ids, in the kernel and the reference."""
        cases = [("cpu", _pack_reference)]
        if torch.cuda.is_available():
            cases.append(("cuda", _pack))
        for device, pack in cases:
            logits = torch.tensor(
                [[5.0, 4, 1, 4, 0, 4, 0, 0, 0, 4, 0, 4, 3, 0, 0, 0]], device=device
            )
            rows, k = 400, 4
            info = _info([1.0] * rows, [3] * rows, [1.0] * rows, [0.0] * rows, device)
            gathered = torch.stack(
                [pack(logits, s, info.temperatures[:1], k) for s in _shards(16, 2)]
            ).repeat(1, rows, 1)
            with self.subTest(device=device):
                tokens = sample_from_candidates(gathered, info, k)
                self.assertEqual(set(tokens.tolist()), {0, 1, 3})


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class TestShardKernels(CustomTestCase):
    def test_shard_logsumexp(self):
        gen = torch.Generator(device="cuda").manual_seed(5)
        for rows, width, valid in [
            (1, 124160, 124160),
            (64, 124160, 124100),
            (3, 300, 1),
        ]:
            logits = torch.randn(rows, width, generator=gen, device="cuda") * 4
            logits[0, : valid // 2] = float("-inf")
            temps = torch.rand(rows, 1, generator=gen, device="cuda") + 0.3
            for dtype in (torch.bfloat16, torch.float32):
                x = logits.to(dtype)
                got = shard_logsumexp(x, valid, temps)
                ref = torch.logsumexp(x[:, :valid].float() / temps, dim=-1)
                torch.testing.assert_close(got, ref, rtol=1e-5, atol=1e-5)

    def test_kernel_matches_reference_draw(self):
        """Given the same uniforms, the fused kernel picks the reference token."""
        gen = torch.Generator(device="cpu").manual_seed(7)
        for tp, k in [(2, 20), (4, 64), (2, 256)]:
            rows, vocab = 512, 4096
            logits = (torch.randn(rows, vocab, generator=gen) * 3).cuda()
            info = _info(
                temps=(torch.rand(rows, generator=gen) + 0.4).tolist(),
                top_ks=torch.randint(1, k + 1, (rows,), generator=gen).tolist(),
                top_ps=(torch.rand(rows, generator=gen) * 0.9 + 0.1).tolist(),
                min_ps=(torch.rand(rows, generator=gen) * 0.3).tolist(),
                device="cuda",
            )
            gathered = torch.stack(
                [_pack(logits, s, info.temperatures, k) for s in _shards(vocab, tp)]
            )
            uniform = torch.rand(rows, k, generator=gen).cuda()
            with self.subTest(tp=tp, k=k):
                got = sample_from_candidates(gathered, info, k, uniform)
                ref = sample_from_candidates(
                    gathered.cpu(), _cpu(info), k, uniform.cpu()
                )
                # exp/log differ in the last ulp between the kernel and torch,
                # which can flip a near-tie; anything more is a real bug
                mismatches = int((got.cpu() != ref).sum())
                self.assertLessEqual(mismatches, 2)

    def test_shortlist_ties_keep_the_lower_token_ids(self):
        """More values than slots tie at the k-th place: a shard's candidates
        are the first k of a stable descending sort, and the merged ones and
        the draws match a stable sort of the full vocabulary."""
        gen = torch.Generator(device="cpu").manual_seed(13)

        def tied_rows(vocab):
            x = (torch.randn(6, vocab, generator=gen) * 3).bfloat16()
            x[1] = 0.5  # all equal
            x[2] = -5.0
            x[2, vocab // 3 :] = 1.0  # ties from inside one shard to the end
            x[3] = torch.randint(0, 4, (vocab,), generator=gen).bfloat16()
            x[4, -300:] = 9.0  # ties at both ends of the row
            x[4, :300] = 9.0
            return x.cuda()

        def by_value_then_id(values, ids):
            ids, order = ids.sort(dim=-1, stable=True)
            values = values.gather(-1, order)
            values, order = values.sort(dim=-1, descending=True, stable=True)
            return values, ids.gather(-1, order)

        for vocab, tp, k in [(248320, 2, 20), (248320, 2, 256), (9000, 4, 256)]:
            logits = tied_rows(vocab)
            rows = logits.shape[0]
            temps = torch.ones(rows, 1, device="cuda")
            ref_values, ref_ids = logits.float().sort(
                dim=-1, descending=True, stable=True
            )
            with self.subTest(vocab=vocab, tp=tp, k=k):
                packs, ref_packs = [], []
                for shard in _shards(vocab, tp):
                    packed = _pack(logits, shard, temps, k)
                    ref = _pack_reference(logits.cpu(), shard, temps.cpu(), k).cuda()
                    got = by_value_then_id(packed[:, :k], packed[:, k : 2 * k])
                    torch.testing.assert_close(got[0], ref[:, :k], rtol=0, atol=0)
                    torch.testing.assert_close(
                        got[1], ref[:, k : 2 * k], rtol=0, atol=0
                    )
                    torch.testing.assert_close(
                        packed[:, 2 * k], ref[:, 2 * k], rtol=1e-5, atol=1e-5
                    )
                    packs.append(packed)
                    ref_packs.append(ref)
                gathered = torch.stack(packs)
                values, ids, _ = merge_shard_candidates(gathered, k)
                self.assertTrue(torch.equal(values, ref_values[:, :k]))
                self.assertTrue(torch.equal(ids, ref_ids[:, :k]))
                info = _info(
                    [1.0] * rows, [k] * rows, [1.0] * rows, [0.0] * rows, "cuda"
                )
                uniform = torch.rand(rows, k, generator=gen).cuda()
                self.assertTrue(
                    torch.equal(
                        sample_from_candidates(gathered, info, k, uniform),
                        sample_from_candidates(
                            torch.stack(ref_packs), info, k, uniform
                        ),
                    )
                )

    def test_draws_follow_the_stock_distribution(self):
        """Many draws per row against the stock filtered distribution."""
        gen = torch.Generator(device="cpu").manual_seed(11)
        rows, vocab, k, tp, draws = len(_ROWS["temps"]), 8192, 64, 2, 20000
        # fp32 logits have no ties at the top-k cut, so either sampler's
        # support is unique (with bf16 ties, which tied token survives the cut
        # is an arbitrary choice in both)
        logits = (torch.randn(rows, vocab, generator=gen) * 2).cuda()
        info = _info(**_ROWS, device="cuda")
        gathered = torch.stack(
            [_pack(logits, s, info.temperatures, k) for s in _shards(vocab, tp)]
        )
        info_rep = _info(
            **{f: [v for v in vals for _ in range(draws)] for f, vals in _ROWS.items()},
            device="cuda",
        )
        tokens = sample_from_candidates(
            gathered.repeat_interleave(draws, dim=1), info_rep, k
        )
        self.assertEqual(tokens.dtype, torch.int32)
        tokens = tokens.view(rows, draws).long()
        ref_probs, ref_ids = _stock_filtered(logits, info)
        ref = torch.zeros(rows, vocab, device="cuda").scatter_(1, ref_ids, ref_probs)
        ref = ref / ref.sum(-1, keepdim=True)
        freq = (
            torch.zeros(rows, vocab, device="cuda").scatter_add_(
                1, tokens, torch.ones_like(tokens, dtype=torch.float32)
            )
            / draws
        )
        # never a token the stock sampler cannot draw
        self.assertTrue(bool((freq[ref == 0] == 0).all()))
        # total variation: ~sqrt(support / draws) noise; 0.05 is far above it
        tv = 0.5 * (freq - ref).abs().sum(-1)
        self.assertLess(float(tv.max()), 0.05, tv.tolist())


if __name__ == "__main__":
    unittest.main()
