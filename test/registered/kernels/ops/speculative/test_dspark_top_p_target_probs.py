"""DSpark accept target distribution with top-p and no top-k: the tie-preserving row
softmax (SGLANG_DSPARK_TOP_P_FUSED_SOFTMAX) against torch's softmax, both followed
by the deterministic top-p renormalization."""

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=40, stage="base-b-kernel-unit", runner_config="1-gpu-small")

import functools
import unittest
from types import SimpleNamespace

import torch

from sglang.kernels.ops.speculative.dspark.softmax_ties import softmax_temp_keep_ties
from sglang.srt.layers import sampling_renorm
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


def _target_probs(logits, top_p, temperature, *, fused):
    info = SimpleNamespace(
        temperatures=torch.full((1, 1), temperature, device=DEVICE),
        top_ps=torch.full((1,), top_p, device=DEVICE),
        top_ks=None,
        need_top_k_sampling=False,
        need_top_p_sampling=True,
    )
    return dflash_utils.build_speculative_verify_target_probs(
        next_token_logits=logits,
        sampling_info=info,
        draft_token_num=ROWS,
        bs=1,
        fused_softmax=fused,
    ).view(ROWS, VOCAB)


KINDS = ("lm", "lm_bf16", "one_hot", "uniform", "ties")


def _whole_tie_groups(logits_row, kept) -> bool:
    """The kept tokens are a union of whole groups of equal logits: the smallest kept
    logit is above the largest dropped one."""
    if bool(kept.all()) or not bool(kept.any()):
        return True
    return float(logits_row[kept].min()) > float(logits_row[~kept].max())


class TestTopPFusedSoftmax(CustomTestCase):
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
            for index in range(1, torch.cuda.device_count()):
                there = self._softmax(logits.to(torch.device("cuda", index)), 0.8)
                self.assertTrue(torch.equal(runs[0].cpu(), there.cpu()), (kind, index))
            a = _target_probs(logits, 0.95, 0.8, fused=True)
            b = _target_probs(logits, 0.95, 0.8, fused=True)
            self.assertTrue(torch.equal(a, b), kind)

    def test_kept_set_is_whole_tie_groups_and_close_to_torch_path(self):
        """The cut never falls inside a group of tied tokens, on either path. The two
        kept sets may still differ where the normalizer's last bits move the cut from
        one group boundary to the next; that is counted and bounded."""
        rows = differing_rows = 0
        worst_prob_diff = 0.0
        per_kind = {}
        for kind in KINDS:
            kind_rows = kind_diff = 0
            for top_p in (0.5, 0.9, 0.95, 0.999):
                for temperature in (0.7, 1.0, 1.3):
                    logits = _logits(kind, 11)
                    ref = _target_probs(logits, top_p, temperature, fused=False)
                    new = _target_probs(logits, top_p, temperature, fused=True)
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
            f"top-p kept set, tie-preserving vs torch softmax: rows that differ {per_kind}"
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


if __name__ == "__main__":
    unittest.main()
