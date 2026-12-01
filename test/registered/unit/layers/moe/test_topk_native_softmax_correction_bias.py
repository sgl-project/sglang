"""``fused_topk`` with softmax scoring and a selection bias, on the torch route (ERNIE-4.5).

Without CUDA or ROCm (XPU, MUSA, CPU without AMX) ``fused_topk`` hands softmax routing with
a bias to ``fused_topk_torch_native``, which ``forward_native`` also reaches. The reference
router (transformers ``Ernie4_5_MoeTopKRouter``) ranks experts by ``softmax(logits) + bias``
in fp32 and weights the chosen experts by their unbiased probabilities, renormalized.
"""

import unittest
from unittest.mock import patch

import torch

from sglang.srt.layers.moe import topk as topk_module
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

NUM_TOKENS = 2048
# ERNIE-4.5-21B-A3B: 64 routed experts, top-6
NUM_EXPERTS = 64
TOPK = 6
# Rows whose reference top-k is decided by less than 1e-5 (about 2.6 fp32 ulps at the
# bias offset) may be ordered differently by another summation order.
NEAR_TIE = 1e-5
MAX_NEAR_TIE_SHARE = 0.03
# A bf16 softmax flips the selection of ~1% of random rows, so a few chunks give enough.
MINED_ROWS = 16
MAX_MINING_CHUNKS = 20


def _inputs(logits_dtype, seed=0):
    gen = torch.Generator().manual_seed(seed)
    logits = torch.randn(NUM_TOKENS, NUM_EXPERTS, generator=gen).to(logits_dtype)
    # Like ERNIE-4.5-21B-A3B layer 1: a large common offset and a small
    # per-expert spread. Only the spread changes the selection.
    bias = 62.85 + 1e-3 * torch.randn(NUM_EXPERTS, generator=gen)
    hidden = torch.zeros(NUM_TOKENS, 8, dtype=torch.bfloat16)
    return hidden, logits, bias


def _reference(logits, bias, renormalize=True):
    probs = logits.float().softmax(dim=-1)
    ids = (probs + bias.float().view(1, -1)).topk(TOPK, dim=-1).indices
    weights = probs.gather(1, ids)
    if renormalize:
        weights = weights / weights.sum(dim=-1, keepdim=True)
    return weights, ids


def _decided_rows(logits, bias):
    biased = logits.float().softmax(dim=-1) + bias.float().view(1, -1)
    top = biased.topk(TOPK + 1, dim=-1).values
    return top[:, TOPK - 1] - top[:, TOPK] > NEAR_TIE


def _sorted_by_id(weights, ids):
    ids, order = ids.long().sort(dim=-1)
    return weights.float().gather(1, order), ids


@unittest.skipIf(
    topk_module._is_cpu and topk_module._is_cpu_amx_available,
    "fused_topk is the AMX kernel here, not the torch fallback",
)
class TestFusedTopkSoftmaxCorrectionBias(CustomTestCase):
    def setUp(self):
        # Take the non-CUDA branch even when a GPU is visible.
        for flag in ("_is_cuda", "_is_hip"):
            patcher = patch.object(topk_module, flag, False)
            patcher.start()
            self.addCleanup(patcher.stop)

    def _route(self, hidden, logits, bias, renormalize=True):
        weights, ids = topk_module.fused_topk(
            hidden,
            logits,
            TOPK,
            renormalize,
            correction_bias=bias,
            scoring_func="softmax",
        )
        self.assertEqual(ids.dtype, torch.int32)
        return weights, ids

    def _assert_matches_reference(self, weights, ids, ref_weights, ref_ids, rows):
        # The skipped rows are a bounded share, so the test cannot pass vacuously.
        self.assertGreater(rows.float().mean().item(), 1 - MAX_NEAR_TIE_SHARE)
        weights, ids = _sorted_by_id(weights, ids)
        ref_weights, ref_ids = _sorted_by_id(ref_weights, ref_ids)
        torch.testing.assert_close(ids[rows], ref_ids[rows], rtol=0, atol=0)
        torch.testing.assert_close(weights[rows], ref_weights[rows])

    def test_bias_shapes_route_alike(self):
        # ERNIE-4.5 passes a (1, E) bias on CUDA, ERNIE-4.5-VL an (E,) one.
        hidden, logits, bias = _inputs(torch.float32)
        flat_weights, flat_ids = self._route(hidden, logits, bias)
        row_weights, row_ids = self._route(hidden, logits, bias.view(1, -1))
        torch.testing.assert_close(row_ids, flat_ids, rtol=0, atol=0)
        torch.testing.assert_close(row_weights, flat_weights, rtol=0, atol=0)
        self._assert_matches_reference(
            row_weights,
            row_ids,
            *_reference(logits, bias),
            rows=_decided_rows(logits, bias),
        )

    def _rows_that_a_bf16_softmax_gets_wrong(self, bias):
        # Rows with a decided fp32 top-k whose top-k from a bf16 softmax differs, mined
        # from a seeded stream until enough exist, so no input stream can lack them.
        gen = torch.Generator().manual_seed(1)
        mined = []
        for _ in range(MAX_MINING_CHUNKS):
            logits = torch.randn(NUM_TOKENS, NUM_EXPERTS, generator=gen).to(
                torch.bfloat16
            )
            shortcut = (logits.softmax(dim=-1).float() + bias).topk(TOPK, dim=-1)
            _, ref_ids = _reference(logits, bias)
            flipped = (
                shortcut.indices.sort(dim=-1).values != ref_ids.sort(dim=-1).values
            ).any(dim=-1)
            mined.append(logits[flipped & _decided_rows(logits, bias)])
            if sum(len(m) for m in mined) >= MINED_ROWS:
                break
        logits = torch.cat(mined)[:MINED_ROWS]
        self.assertEqual(len(logits), MINED_ROWS)
        return logits

    def test_bf16_logits_get_an_fp32_softmax(self):
        # bf16 probabilities keep ~3 digits; the bias spread is ~1e-3 of a ~62.85 offset.
        _, _, bias = _inputs(torch.bfloat16)
        logits = self._rows_that_a_bf16_softmax_gets_wrong(bias)
        hidden = torch.zeros(len(logits), 8, dtype=torch.bfloat16)
        ref_weights, ref_ids = _reference(logits, bias)
        for bias_shape in ((NUM_EXPERTS,), (1, NUM_EXPERTS)):
            weights, ids = self._route(hidden, logits, bias.view(bias_shape))
            weights, ids = _sorted_by_id(weights, ids)
            ref_w, ref_i = _sorted_by_id(ref_weights, ref_ids)
            torch.testing.assert_close(ids, ref_i, rtol=0, atol=0)
            torch.testing.assert_close(weights, ref_w)

    def test_weights_are_the_unbiased_probabilities(self):
        hidden, logits, bias = _inputs(torch.bfloat16)
        for renormalize in (False, True):
            weights, ids = self._route(hidden, logits, bias, renormalize)
            expected = logits.float().softmax(dim=-1).gather(1, ids.long())
            if renormalize:
                expected = expected / expected.sum(dim=-1, keepdim=True)
            else:
                # probs + bias would be about 62.85
                self.assertLess(weights.max().item(), 1.0)
            torch.testing.assert_close(weights, expected)


if __name__ == "__main__":
    unittest.main()
