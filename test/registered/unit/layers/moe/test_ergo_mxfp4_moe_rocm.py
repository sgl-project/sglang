"""Ergo's routed experts and router on ROCm against the naive reference.

* the MXFP4 x BF16 Triton experts kernel against a dequantize-then-matmul
  reference, with routes to other ranks' experts;
* `ErgoMoEFeedForward` (router, Triton runner, per-route norm, shared expert)
  against `ergo_naive_reference._moe_ffn`, on random MXFP4 weights and on a
  real checkpoint layer (SGLANG_ERGO_PARTIAL_CKPT);
* all-reduce EP4 emulated on one GPU: the four ranks' routed outputs sum to the
  EP1 output;
* the router logits and top-k against the naive routing.
"""

import unittest

import torch

from sglang.srt.utils import is_hip
from sglang.test import ergo_layer_harness as harness
from sglang.test import ergo_naive_reference as naive
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.layer_ut_utils import init_single_process_dist
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=300, suite="base-b-test-1-gpu-small-amd-mi35x")

_TOKENS = (1, 5, 77, 600)


def _report(tag, err):
    print(
        f"[ergo-moe] {tag}: max_abs={err.max_abs:.3e} max_rel={err.max_rel:.3e} "
        f"cos={err.cos:.6f}",
        flush=True,
    )


def _dequant_experts(packed, scale):
    from sglang.srt.layers.quantization.mxfp4 import _dequant_mxfp4_to_bf16_torch

    return _dequant_mxfp4_to_bf16_torch(packed, scale)


def _reference_routes(x, w1, w1_scale, w2, w2_scale, topk_ids):
    """[T, top_k, H] unweighted route rows; zero for ids outside [0, E)."""
    w1 = _dequant_experts(w1, w1_scale)
    w2 = _dequant_experts(w2, w2_scale)
    num_tokens, top_k = topk_ids.shape
    out = torch.zeros(
        (num_tokens, top_k, w2.shape[1]), dtype=torch.bfloat16, device=x.device
    )
    for t in range(num_tokens):
        for k in range(top_k):
            e = int(topk_ids[t, k])
            if 0 <= e < w1.shape[0]:
                up = x[t : t + 1] @ w1[e].t()
                h = torch.square(torch.relu(up.float())).to(torch.bfloat16)
                out[t, k] = (h @ w2[e].t())[0]
    return out


@unittest.skipUnless(is_hip(), "requires ROCm")
class TestMxfp4W4A16Kernel(CustomTestCase):
    def test_routes_match_dequantized_matmul(self):
        from sglang.kernels.ops.moe.mxfp4_w4a16_moe_rocm import (
            fused_experts_mxfp4_w4a16,
        )
        from sglang.srt.layers.quantization.mxfp4 import quantize_to_mxfp4

        gen = torch.Generator(device="cpu").manual_seed(0)
        num_experts, hidden, inter, top_k = 8, 512, 256, 4
        w1, w1_scale = quantize_to_mxfp4(
            torch.randn(num_experts, inter, hidden, generator=gen) * hidden**-0.5
        )
        w2, w2_scale = quantize_to_mxfp4(
            torch.randn(num_experts, hidden, inter, generator=gen) * inter**-0.5
        )
        w1, w1_scale, w2, w2_scale = (t.cuda() for t in (w1, w1_scale, w2, w2_scale))
        for num_tokens in (1, 3, 70, 400):
            x = torch.randn(num_tokens, hidden, generator=gen).bfloat16().cuda()
            # Ids past the local experts stand for another rank's experts.
            ids = torch.randint(
                -1, num_experts + 3, (num_tokens, top_k), generator=gen
            ).cuda()
            weights = torch.rand(num_tokens, top_k, generator=gen).cuda()
            expected = _reference_routes(x, w1, w1_scale, w2, w2_scale, ids)
            routes = fused_experts_mxfp4_w4a16(
                x, w1, w2, w1_scale, w2_scale, weights, ids,
                activation="relu2", is_gated=False, no_combine=True,
            )
            err = harness.errors(routes, expected)
            _report(f"kernel routes T={num_tokens}", err)
            self.assertGreater(err.cos, 0.9999)
            self.assertLess(err.max_rel, 2e-2)
            nonlocal_rows = (ids < 0) | (ids >= num_experts)
            self.assertEqual(routes[nonlocal_rows].abs().max().item() if nonlocal_rows.any() else 0.0, 0.0)

            combined = fused_experts_mxfp4_w4a16(
                x, w1, w2, w1_scale, w2_scale, weights, ids,
                activation="relu2", is_gated=False, no_combine=False,
            )
            expected_sum = (expected.float() * weights.unsqueeze(-1)).sum(1)
            err = harness.errors(combined, expected_sum)
            _report(f"kernel combined T={num_tokens}", err)
            self.assertGreater(err.cos, 0.9999)


class _ErgoMoECase(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        init_single_process_dist(master_port=29651)

    def _build(self, config: dict, weights: dict, layer_id: int, *, ep_size=1, ep_rank=0):
        from sglang.srt.models.ergo import ErgoMoEFeedForward

        with harness.ergo_context(ep_size=ep_size, ep_rank=ep_rank):
            moe = ErgoMoEFeedForward(
                harness.ergo_config(config),
                layer_id=layer_id,
                quant_config=harness.mxfp4_config(),
                prefix=f"model.layers.{layer_id}.feed_forward",
            )
            harness.load_into(moe, weights, prefix="feed_forward.")
        # The experts stay MXFP4 for the Triton runner (no BF16 dequant).
        self.assertEqual(moe.experts.w13_weight.dtype, torch.uint8)
        return moe

    def _inputs(self, config, num_tokens, seed):
        gen = torch.Generator(device="cpu").manual_seed(seed)
        # Like ffn_norm's output: rows of RMS ~1.
        return torch.randn(num_tokens, config["hidden_size"], generator=gen).bfloat16().cuda()

    def _check_layer(self, config, weights, layer_id, tag, *, cos_min, rel_max):
        nconfig = harness.naive_config(config)
        state = harness.naive_layer_state(layer_id, weights)
        p = harness.naive_param(state, layer_id)
        ep1 = self._build(config, weights, layer_id)
        ranks = [
            self._build(config, weights, layer_id, ep_size=4, ep_rank=r) for r in range(4)
        ]
        for i, num_tokens in enumerate(_TOKENS):
            x = self._inputs(config, num_tokens, seed=100 + i)
            with torch.no_grad():
                expected = naive._moe_ffn(x, config=nconfig, p=p)
                with harness.ergo_context():
                    actual = ep1(x, forward_batch=_FakeBatch())
                err = harness.errors(actual, expected)
                _report(f"{tag} layer {layer_id} EP1 T={num_tokens}", err)
                self.assertGreater(err.cos, cos_min)
                self.assertLess(err.max_rel, rel_max)

                with harness.ergo_context():
                    routed_ep1 = ep1._routed_experts(x)
                partial = []
                for r, moe in enumerate(ranks):
                    with harness.ergo_context(ep_size=4, ep_rank=r):
                        partial.append(moe._routed_experts(x).float())
                err = harness.errors(sum(partial), routed_ep1)
                _report(f"{tag} layer {layer_id} EP4-sum vs EP1 routed T={num_tokens}", err)
                self.assertGreater(err.cos, 0.99999)


class _FakeBatch:
    """The forward mode the MoE forward reads (decode-or-idle / target verify)."""

    class forward_mode:  # noqa: N801
        @staticmethod
        def is_decode_or_idle():
            return False

        @staticmethod
        def is_target_verify():
            return False

        @staticmethod
        def is_decode():
            return False


@unittest.skipUnless(is_hip(), "requires ROCm")
class TestErgoMoERandom(_ErgoMoECase):
    def test_moe_layer_matches_naive(self):
        config = harness.SMALL_CONFIG
        weights = harness.random_layer_weights(config, layer_id=1, seed=1)
        self._check_layer(config, weights, 1, "random", cos_min=0.9995, rel_max=3e-2)

    def test_router_matches_naive(self):
        config = harness.SMALL_CONFIG
        weights = harness.random_layer_weights(config, layer_id=1, seed=2)
        moe = self._build(config, weights, 1)
        self._check_router(config, moe, weights)

    def _check_router(self, config, moe, weights, tag="random"):
        gate = weights["feed_forward.gate_kernel"].float().cuda()
        bias = weights["feed_forward.router_bias"].float().cuda()
        for i, num_tokens in enumerate(_TOKENS):
            x = self._inputs(config, num_tokens, seed=200 + i)
            with torch.no_grad(), harness.ergo_context():
                logits = moe.compute_router_logits(x)
                topk = moe.topk_router(x, logits)
            expected_logits = x.float() @ gate
            err = harness.errors(logits, expected_logits)
            _report(f"{tag} router logits T={num_tokens}", err)
            self.assertLess(err.max_abs, 1e-4)
            # Naive routing: top-k of sigmoid + bias, weights from the unbiased
            # scores, renormalized and scaled.
            scores = torch.sigmoid(expected_logits)
            ids = torch.topk(scores + bias, k=config["num_experts_per_tok"], dim=-1).indices
            w = scores.gather(1, ids)
            w = w / w.sum(-1, keepdim=True) * config["moe_routed_scaling_factor"]
            got_ids, order = topk.topk_ids.long().sort(dim=-1)
            exp_ids, exp_order = ids.sort(dim=-1)
            same = (got_ids == exp_ids).all(dim=-1)
            print(f"[ergo-moe] {tag} router top-k T={num_tokens}: "
                  f"{same.float().mean().item():.4f} of tokens pick the same experts",
                  flush=True)
            self.assertTrue(same.all())
            got_w = topk.topk_weights.float().gather(1, order)
            exp_w = w.gather(1, exp_order)
            err = harness.errors(got_w, exp_w)
            _report(f"{tag} router weights T={num_tokens}", err)
            self.assertLess(err.max_abs, 1e-4)


@unittest.skipUnless(is_hip(), "requires ROCm")
@unittest.skipUnless(
    harness.partial_checkpoint() is not None,
    f"set {harness.PARTIAL_CHECKPOINT_ENV} to a checkpoint dir with layers 0-3",
)
class TestErgoMoECheckpoint(TestErgoMoERandom):
    def test_moe_layer_matches_naive(self):
        ckpt = harness.partial_checkpoint()
        for layer_id in (1, 3):
            weights = ckpt.layer_weights(layer_id)
            weights = {k: v for k, v in weights.items() if k.startswith("feed_forward.")}
            self._check_layer(
                {**ckpt.config, "max_position_embeddings": 4096},
                weights, layer_id, "checkpoint", cos_min=0.999, rel_max=5e-2,
            )

    def test_router_matches_naive(self):
        ckpt = harness.partial_checkpoint()
        weights = ckpt.layer_weights(1)
        weights = {k: v for k, v in weights.items() if k.startswith("feed_forward.")}
        moe = self._build(ckpt.config, weights, 1)
        self._check_router(ckpt.config, moe, weights, tag="checkpoint")


if __name__ == "__main__":
    unittest.main()
