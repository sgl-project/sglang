"""DSpark accept target distribution with top-p and no top-k: the tie-preserving row
softmax (SGLANG_DSPARK_TOP_P_FUSED_SOFTMAX) against torch's softmax, both followed
by the deterministic top-p renormalization, and the one-call chain
(SGLANG_DSPARK_TOP_P_ONE_CALL) against that renormalization on its own softmax and
against the torch-softmax path."""

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=40, stage="base-b-kernel-unit", runner_config="1-gpu-small")

import functools
import unittest
from types import SimpleNamespace

import torch

from sglang.kernels.ops.speculative.dspark.softmax_ties import softmax_temp_keep_ties
from sglang.kernels.ops.speculative.dspark.top_p_probs import (
    top_p_mask_logits,
    top_p_probs,
    top_p_probs_softmax,
)
from sglang.srt.layers import sampling_renorm
from sglang.srt.sampling.sampling_batch_info import SamplingFacts
from sglang.srt.speculative import dflash_utils
from sglang.test.test_utils import CustomTestCase

DEVICE = torch.device("cuda")
ROWS, VOCAB = 8, 200064
# Rows whose kept set may differ from the torch path. Measured on GB300: 51 of 480
# (near-uniform rows 46/96, FP32 random LM-like 5/96, BF16-valued, tied and one-hot 0).
MAX_DIFFERING_ROW_FRACTION = 0.15


def _logits(kind: str, seed: int) -> torch.Tensor:
    g = torch.Generator(device=DEVICE).manual_seed(seed)
    if kind == "lm":  # a few large values over a broad tail
        x = torch.randn(ROWS, VOCAB, device=DEVICE, generator=g) * 2.0
        top = torch.randint(0, VOCAB, (ROWS, 64), device=DEVICE, generator=g)
        x.scatter_add_(1, top, torch.rand(ROWS, 64, device=DEVICE, generator=g) * 14.0)
    elif kind == "one_hot":  # one token holds almost all the mass
        x = torch.randn(ROWS, VOCAB, device=DEVICE, generator=g)
        hot = torch.randint(0, VOCAB, (ROWS, 1), device=DEVICE, generator=g)
        x.scatter_(1, hot, 40.0)
    elif kind == "uniform":  # nearly flat
        x = torch.randn(ROWS, VOCAB, device=DEVICE, generator=g) * 1e-3
    elif kind == "ties":  # few distinct values, so whole groups sit at the threshold
        x = (
            torch.randint(0, 12, (ROWS, VOCAB), device=DEVICE, generator=g).float()
            * 0.5
        )
    elif kind == "lm_bf16":  # FP32 logits holding BF16 values: ties everywhere
        x = _logits("lm", seed).bfloat16().float()
    else:
        raise ValueError(kind)
    return x.contiguous()


def _target_probs(logits, top_p, temperature, *, fused=False, one_call=False):
    # Every tensor of a call lives on the logits' device.
    info = SimpleNamespace(
        temperatures=torch.full((1, 1), temperature, device=logits.device),
        top_ps=torch.full((1,), top_p, device=logits.device),
        top_ks=None,
        facts=SamplingFacts(need_top_p=True),
    )
    return dflash_utils.build_speculative_verify_target_probs(
        next_token_logits=logits,
        sampling_info=info,
        draft_token_num=ROWS,
        bs=1,
        fused_softmax=fused,
        one_call_top_p=one_call,
    ).view(ROWS, VOCAB)


KINDS = ("lm", "lm_bf16", "one_hot", "uniform", "ties")


def _other_devices():
    """Every GPU past the first. A call there runs under ``torch.cuda.device`` of
    that GPU: kernels launch on the current device, not the inputs' device."""
    return [torch.device("cuda", i) for i in range(1, torch.cuda.device_count())]


def _whole_tie_groups(logits_row, kept) -> bool:
    """The kept tokens are a union of whole groups of equal logits: the smallest kept
    logit is above the largest dropped one."""
    if bool(kept.all()) or not bool(kept.any()):
        return True
    return float(logits_row[kept].min()) > float(logits_row[~kept].max())


class TestTopPFusedSoftmax(CustomTestCase):
    # The option under test, as _target_probs keywords.
    PATH = dict(fused=True)

    def setUp(self):
        # More than one TP rank runs the deterministic renormalization.
        self._saved = dflash_utils.top_p_renorm_prob
        dflash_utils.top_p_renorm_prob = functools.partial(
            sampling_renorm._top_p_renorm_prob, deterministic=True
        )

    def tearDown(self):
        dflash_utils.top_p_renorm_prob = self._saved

    def _softmax(self, logits, temperature):
        return softmax_temp_keep_ties(
            logits=logits,
            temperatures=torch.full((1, 1), temperature, device=logits.device),
            rows_per_request=ROWS,
        )

    def test_softmax_matches_torch_and_keeps_ties(self):
        for kind in KINDS:
            for temperature in (0.7, 1.0, 1.3):
                logits = _logits(kind, 3)
                got = self._softmax(logits, temperature)
                want = torch.softmax(logits.double() / temperature, dim=-1)
                torch.testing.assert_close(got.double(), want, rtol=2e-6, atol=1e-12)
                # Equal logits, equal bits: within a row, as many distinct
                # probabilities as distinct logits (softmax is monotone), no more.
                for row in range(ROWS):
                    self.assertLessEqual(
                        got[row].unique().numel(), logits[row].unique().numel(), kind
                    )

    def test_softmax_is_bit_repeatable(self):
        """Every TP rank must form the same bits from the same logits."""
        for kind in KINDS:
            logits = _logits(kind, 3)
            runs = [self._softmax(logits, 0.8) for _ in range(4)]
            for other in runs[1:]:
                self.assertTrue(torch.equal(runs[0], other), kind)
            for device in _other_devices():
                with torch.cuda.device(device):
                    there = self._softmax(logits.to(device), 0.8)
                self.assertEqual(there.device, device)
                self.assertTrue(torch.equal(runs[0].cpu(), there.cpu()), (kind, device))
            a = _target_probs(logits, 0.95, 0.8, **self.PATH)
            b = _target_probs(logits, 0.95, 0.8, **self.PATH)
            self.assertTrue(torch.equal(a, b), kind)
            for device in _other_devices():
                with torch.cuda.device(device):
                    there = _target_probs(logits.to(device), 0.95, 0.8, **self.PATH)
                self.assertEqual(there.device, device)
                self.assertTrue(torch.equal(a.cpu(), there.cpu()), (kind, device))

    def test_kept_set_is_whole_tie_groups_and_close_to_torch_path(self):
        """The cut never falls inside a group of tied tokens, on either path. The two
        kept sets may still differ where the normalizer's last bits move the cut from
        one group boundary to the next; that is counted and bounded. Runs for each
        option against the same torch-softmax path."""
        rows = differing_rows = 0
        worst_prob_diff = 0.0
        per_kind = {}
        for kind in KINDS:
            kind_rows = kind_diff = 0
            for top_p in (0.5, 0.9, 0.95, 0.999):
                for temperature in (0.7, 1.0, 1.3):
                    logits = _logits(kind, 11)
                    ref = _target_probs(logits, top_p, temperature, fused=False)
                    new = _target_probs(logits, top_p, temperature, **self.PATH)
                    self.assertTrue(torch.isfinite(new).all())
                    torch.testing.assert_close(
                        new.sum(-1), torch.ones(ROWS, device=DEVICE), atol=1e-4, rtol=0
                    )
                    for row in range(ROWS):
                        kind_rows += 1
                        kept_ref, kept_new = ref[row] > 0, new[row] > 0
                        where = (kind, top_p, temperature, row)
                        self.assertTrue(_whole_tie_groups(logits[row], kept_new), where)
                        self.assertTrue(_whole_tie_groups(logits[row], kept_ref), where)
                        if bool((kept_ref ^ kept_new).any()):
                            kind_diff += 1
                        else:
                            worst_prob_diff = max(
                                worst_prob_diff,
                                float((ref[row] - new[row]).abs().max()),
                            )
            per_kind[kind] = f"{kind_diff}/{kind_rows}"
            rows += kind_rows
            differing_rows += kind_diff
        print(
            f"top-p kept set, {self.PATH} vs torch softmax: rows that differ {per_kind}"
            f" (total {differing_rows}/{rows}); same-set rows: max |dp| {worst_prob_diff:.2e}"
        )
        self.assertLessEqual(differing_rows / rows, MAX_DIFFERING_ROW_FRACTION)
        self.assertLess(worst_prob_diff, 1e-5)

    def test_switch_off_is_the_torch_softmax_path(self):
        logits = _logits("lm", 5)
        ref = dflash_utils.top_p_renorm_prob(
            torch.softmax(logits / torch.full((ROWS, 1), 1.3, device=DEVICE), dim=-1),
            torch.full((ROWS,), 0.9, device=DEVICE),
        )
        self.assertTrue(torch.equal(_target_probs(logits, 0.9, 1.3, fused=False), ref))


class TestTopPOneCall(TestTopPFusedSoftmax):
    """The one-call chain. Its softmax passes the tie-preserving softmax's tests; its
    kept set is exactly what the deterministic renormalization keeps on that softmax,
    and is held to the same bound against the torch-softmax path as the fused option."""

    PATH = dict(one_call=True)

    def _softmax(self, logits, temperature):
        return top_p_probs_softmax(
            logits=logits,
            temperatures=torch.full((1, 1), temperature, device=logits.device),
            rows_per_request=ROWS,
        )

    def test_kept_set_is_the_renorm_of_its_softmax(self):
        worst = 0.0
        for kind in KINDS:
            for top_p in (0.5, 0.9, 0.95, 0.999, 1.0):
                for temperature in (0.7, 1.0, 1.3):
                    logits = _logits(kind, 11)
                    ref = dflash_utils.top_p_renorm_prob(
                        self._softmax(logits, temperature),
                        torch.full((ROWS,), top_p, device=DEVICE),
                    )
                    new = _target_probs(logits, top_p, temperature, one_call=True)
                    where = (kind, top_p, temperature)
                    self.assertTrue(torch.equal(ref > 0, new > 0), where)
                    for row in range(ROWS):
                        self.assertTrue(
                            _whole_tie_groups(logits[row], new[row] > 0), where
                        )
                        # Tied tokens that are kept stay tied after the rescale.
                        self.assertLessEqual(
                            new[row].unique().numel(),
                            logits[row].unique().numel() + 1,
                            where,
                        )
                    # The kept mass is added in another order: last bits only.
                    torch.testing.assert_close(new, ref, rtol=2e-6, atol=0)
                    worst = max(worst, float((new - ref).abs().max()))
        print(f"one-call top-p vs renorm of its softmax: max |dp| {worst:.2e}")

    def test_requests_take_their_own_temperature_and_top_p(self):
        logits = _logits("lm_bf16", 7)
        temperatures = torch.tensor([[0.7], [1.3]], device=DEVICE)
        top_ps = torch.tensor([0.9, 0.5], device=DEVICE)
        info = SimpleNamespace(
            temperatures=temperatures,
            top_ps=top_ps,
            facts=SamplingFacts(need_top_p=True),
        )
        got = dflash_utils.build_speculative_verify_target_probs(
            next_token_logits=logits,
            sampling_info=info,
            draft_token_num=ROWS // 2,
            bs=2,
            one_call_top_p=True,
        ).view(ROWS, VOCAB)
        half = ROWS // 2
        for request in range(2):
            rows = slice(request * half, (request + 1) * half)
            want = _target_probs(
                torch.cat([logits[rows]] * 2),
                float(top_ps[request]),
                float(temperatures[request]),
                one_call=True,
            )[:half]
            self.assertTrue(torch.equal(got[rows], want), request)

    def test_masked_logits_keep_the_same_tokens(self):
        for kind in KINDS:
            logits = _logits(kind, 13)
            probs = _target_probs(logits, 0.9, 1.3, one_call=True)
            args = dict(
                temperatures=torch.full((1, 1), 1.3, device=DEVICE),
                top_ps=torch.full((1,), 0.9, device=DEVICE),
                rows_per_request=ROWS,
            )
            thresholds = torch.empty(ROWS, device=DEVICE)
            masked = top_p_mask_logits(
                logits=logits, logit_thresholds=thresholds, **args
            )
            kept = probs > 0
            # The per-row logit threshold reproduces the kept set on the raw logits.
            self.assertTrue(torch.equal(logits >= thresholds[:, None], kept), kind)
            from_probs = torch.empty(ROWS, device=DEVICE)
            again = top_p_probs(logits=logits, logit_thresholds=from_probs, **args)
            self.assertTrue(torch.equal(again, probs), kind)
            self.assertTrue(torch.equal(from_probs, thresholds), kind)
            self.assertTrue(torch.equal(masked[kept], logits[kept]), kind)
            self.assertTrue(bool(torch.isneginf(masked[~kept]).all()), kind)
            in_place = logits.clone()
            top_p_mask_logits(logits=in_place, out=in_place, **args)
            self.assertTrue(torch.equal(in_place, masked), kind)

    def test_plain_radix_keeps_the_same_tokens(self):
        """SGLANG_DSPARK_TOP_P_ONE_CALL_PLAIN_RADIX: float histograms add in no fixed
        order, so only a row whose kept mass is within rounding of top_p may move, and
        then by one group of tied tokens."""
        differing = rows_seen = 0
        for kind in KINDS:
            for top_p in (0.5, 0.9, 0.95, 0.999):
                logits = _logits(kind, 23)
                args = dict(
                    logits=logits,
                    temperatures=torch.ones(1, 1, device=DEVICE),
                    top_ps=torch.full((1,), top_p, device=DEVICE),
                    rows_per_request=ROWS,
                )
                want = top_p_probs(plain_radix=False, **args)
                got = top_p_probs(plain_radix=True, **args)
                soft = self._softmax(logits, 1.0).double()
                for row in range(ROWS):
                    rows_seen += 1
                    kept, ref = got[row] > 0, want[row] > 0
                    self.assertTrue(_whole_tie_groups(logits[row], kept), kind)
                    if torch.equal(kept, ref):
                        torch.testing.assert_close(
                            got[row], want[row], rtol=2e-6, atol=0
                        )
                        continue
                    differing += 1
                    # One more or one fewer tie group: the kept masses straddle top_p.
                    smaller = min(
                        float(soft[row][kept].sum()), float(soft[row][ref].sum())
                    )
                    self.assertAlmostEqual(
                        smaller, top_p, delta=top_p * 1e-5, msg=(kind, top_p)
                    )
                    union = kept | ref
                    self.assertTrue(bool(union.eq(kept).all() or union.eq(ref).all()))
                    # Exactly one tie group apart: the tokens in one set and not the
                    # other share a single probability.
                    self.assertEqual(
                        soft[row][kept ^ ref].unique().numel(), 1, (kind, top_p)
                    )
                    # Each row is still the renorm of the softmax over its own set.
                    for probs, mask in ((got[row], kept), (want[row], ref)):
                        torch.testing.assert_close(
                            probs[mask].double(),
                            soft[row][mask] / soft[row][mask].sum(),
                            rtol=2e-6,
                            atol=0,
                        )
        print(
            f"plain radix: {differing} of {rows_seen} rows keep a different tie group"
        )
        self.assertLessEqual(differing, rows_seen * MAX_DIFFERING_ROW_FRACTION)

    def test_other_logits_fall_back(self):
        logits = _logits("lm", 5)
        ref = _target_probs(logits.bfloat16(), 0.9, 1.3)
        got = _target_probs(logits.bfloat16(), 0.9, 1.3, one_call=True)
        self.assertTrue(torch.equal(got, ref))

    # The switch-off check belongs to the parent.
    test_switch_off_is_the_torch_softmax_path = None


if __name__ == "__main__":
    unittest.main()
