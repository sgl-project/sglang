"""Softmax routing with a selection bias (ERNIE-4.5 ``moe_statics``).

The reference router (transformers ``Ernie4_5_MoeTopKRouter``) ranks experts by
``softmax(logits) + bias`` in fp32 and weights the chosen experts by their
unbiased probabilities, renormalized. ``fused_topk`` must not drop the bias, nor
apply it to the logits as the fused router's default softmax mode does.
"""

import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import torch
from transformers.models.ernie4_5_moe.configuration_ernie4_5_moe import (
    Ernie4_5_MoeConfig,
)

from sglang.srt.layers.moe.topk import TopKConfig, select_experts
from sglang.srt.layers.moe.utils import MoeRunnerBackend
from sglang.srt.models import ernie4, ernie45_moe_vl
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=30, stage="base-b", runner_config="1-gpu-small")
register_amd_ci(est_time=60, stage="base-b", runner_config="1-gpu-small-amd")

NUM_TOKENS = 512
# ERNIE-4.5-21B-A3B: 64 routed experts, top-6
NUM_EXPERTS = 64
TOPK = 6
# Rows whose reference top-k is decided by less than ~3 fp32 ulps at the bias offset;
# the fused kernel's exp may order them differently.
NEAR_TIE = 1e-5
ONE_GPU = dict(
    tp_size=1,
    tp_rank=0,
    tp_group=None,
    attn_tp_size=1,
    attn_tp_rank=0,
    attn_tp_group=None,
    attn_dp_size=1,
    attn_dp_rank=0,
    attn_cp_size=1,
    attn_cp_rank=0,
    moe_ep_size=1,
    moe_ep_rank=0,
    moe_ep_group=None,
    moe_tp_size=1,
    moe_tp_rank=0,
    moe_dp_size=1,
    moe_dp_rank=0,
)


def _reference(logits, bias, topk):
    probs = logits.float().softmax(dim=-1)
    ids = (probs + bias.float().view(1, -1)).topk(topk, dim=-1).indices
    weights = probs.gather(1, ids)
    return weights / weights.sum(dim=-1, keepdim=True), ids


def _sorted_by_id(weights, ids):
    ids, order = ids.long().sort(dim=-1)
    return weights.float().gather(1, order), ids


def _decided_rows(logits, bias, topk):
    biased = logits.float().softmax(dim=-1) + bias.float().view(1, -1)
    top = biased.topk(topk + 1, dim=-1).values
    return top[:, topk - 1] - top[:, topk] > NEAR_TIE


class RoutingAssertions:
    def _assert_same_routing(self, weights, ids, ref_weights, ref_ids, rows=None):
        weights, ids = _sorted_by_id(weights, ids)
        ref_weights, ref_ids = _sorted_by_id(ref_weights, ref_ids)
        if rows is not None:
            self.assertGreater(rows.float().mean().item(), 0.97)
            weights, ids, ref_weights, ref_ids = (
                t[rows] for t in (weights, ids, ref_weights, ref_ids)
            )
        torch.testing.assert_close(ids, ref_ids, rtol=0, atol=0)
        torch.testing.assert_close(weights, ref_weights)


@unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
class TestTopkSoftmaxCorrectionBias(RoutingAssertions, CustomTestCase):
    DEVICE = "cuda"

    def _inputs(self, logits_dtype):
        gen = torch.Generator(device=self.DEVICE).manual_seed(0)
        logits = torch.randn(
            NUM_TOKENS, NUM_EXPERTS, generator=gen, device=self.DEVICE
        ).to(logits_dtype)
        # Like ERNIE-4.5-21B-A3B layer 1: a large common offset and a small
        # per-expert spread. Only the spread changes the selection.
        bias = 62.85 + 1e-3 * torch.randn(
            NUM_EXPERTS, generator=gen, device=self.DEVICE
        )
        hidden = torch.zeros(NUM_TOKENS, 8, dtype=torch.bfloat16, device=self.DEVICE)
        return hidden, logits, bias

    def _route(self, hidden, logits, bias, torch_native=False):
        config = TopKConfig(
            top_k=TOPK,
            renormalize=True,
            correction_bias=bias,
            torch_native=torch_native,
        )
        with get_context().override_server_args():
            out = select_experts(
                hidden_states=hidden, router_logits=logits, topk_config=config
            )
        return out.topk_weights, out.topk_ids

    def test_bias_changes_the_reference_selection(self):
        # Guard: without this the other tests could pass with the bias ignored.
        _, logits, bias = self._inputs(torch.float32)
        _, with_bias = _reference(logits, bias, TOPK)
        _, without_bias = _reference(logits, torch.zeros_like(bias), TOPK)
        changed = (
            (with_bias.sort(dim=-1).values != without_bias.sort(dim=-1).values)
            .any(dim=-1)
            .float()
            .mean()
            .item()
        )
        self.assertGreater(changed, 0.05)

    def test_select_experts_matches_reference(self):
        for logits_dtype in (torch.bfloat16, torch.float32):
            # ERNIE-4.5 passes a (1, E) bias on CUDA, ERNIE-4.5-VL an (E,) one
            for bias_shape in ((NUM_EXPERTS,), (1, NUM_EXPERTS)):
                for torch_native in (False, True):
                    with self.subTest(
                        logits_dtype=logits_dtype,
                        bias_shape=bias_shape,
                        torch_native=torch_native,
                    ):
                        hidden, logits, bias = self._inputs(logits_dtype)
                        bias = bias.view(bias_shape)
                        weights, ids = self._route(hidden, logits, bias, torch_native)
                        if not torch_native:
                            self.assertEqual(ids.dtype, torch.int32)
                        ref_weights, ref_ids = _reference(logits, bias, TOPK)
                        self._assert_same_routing(
                            weights,
                            ids,
                            ref_weights,
                            ref_ids,
                            rows=_decided_rows(logits, bias, TOPK),
                        )

    def test_zero_bias_matches_unbiased_routing(self):
        # fp32 logits: random bf16 rows often tie at the top-k boundary.
        hidden, logits, bias = self._inputs(torch.float32)
        zero_bias = torch.zeros_like(bias)
        weights, ids = self._route(hidden, logits, zero_bias)
        ref_weights, ref_ids = _reference(logits, zero_bias, TOPK)
        self._assert_same_routing(weights, ids, ref_weights, ref_ids)
        # and the fused kernel that serves gates without a bias agrees
        kernel_weights, kernel_ids = self._route(hidden, logits, None)
        self._assert_same_routing(weights, ids, kernel_weights, kernel_ids)


@contextmanager
def _default_dtype(dtype):
    # The weight loader builds modules with a bf16 default dtype.
    previous = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(previous)


# The real ERNIE-4.5 and ERNIE-4.5-VL MoE blocks, so the TopK arguments the models pass are
# the ones under test. Only the experts (they need the distributed runtime) are stubbed.
@unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
class TestErnieRouterWiring(RoutingAssertions, CustomTestCase):
    DEVICE = "cuda"
    HIDDEN = 64

    def _block(self, module, build):
        stub_experts = SimpleNamespace(runner_backend=MoeRunnerBackend.TRITON)
        with (
            torch.device(self.DEVICE),
            _default_dtype(torch.bfloat16),
            get_parallel().override(**ONE_GPU),
            get_context().override_server_args(),
            patch.object(
                module, "get_moe_impl_class", return_value=lambda **_: stub_experts
            ),
        ):
            return build()

    def _route(self, router, hidden, logits):
        with get_parallel().override(**ONE_GPU), get_context().override_server_args():
            return router(hidden, logits)

    def _load(self, param, gen):
        # Written in place, as weight loading does; ERNIE-4.5-21B-A3B layer 1: a large
        # common offset, a small spread.
        values = 62.85 + 1e-3 * torch.randn(
            param.shape, generator=gen, device=self.DEVICE
        )
        param.data.copy_(values)

    def _hidden(self, gen):
        return torch.randn(
            NUM_TOKENS, self.HIDDEN, generator=gen, device=self.DEVICE
        ).to(torch.bfloat16)

    def _check_router(self, router, hidden, logits, bias):
        ref_weights, ref_ids = _reference(logits, bias, TOPK)
        # Guard: this bias changes the selection, so ignoring it would show.
        _, no_bias_ids = _reference(logits, torch.zeros_like(bias), TOPK)
        changed = (
            (ref_ids.sort(dim=-1).values != no_bias_ids.sort(dim=-1).values)
            .any(dim=-1)
            .float()
            .mean()
            .item()
        )
        self.assertGreater(changed, 0.05)

        rows = _decided_rows(logits, bias, TOPK)
        # The module call is the fused router; forward_native is the torch route
        # that torch.compile takes at bs=1.
        for name, forward in (("fused", router), ("native", router.forward_native)):
            with self.subTest(route=name):
                out = self._route(forward, hidden, logits)
                self._assert_same_routing(
                    out.topk_weights, out.topk_ids, ref_weights, ref_ids, rows=rows
                )

    def test_ernie4_moe_routes_with_its_correction_bias(self):
        E = NUM_EXPERTS
        config = Ernie4_5_MoeConfig(
            hidden_size=self.HIDDEN,
            moe_num_experts=E,
            moe_k=TOPK,
            moe_intermediate_size=16,
            moe_num_shared_experts=0,
        )
        moe = self._block(ernie4, lambda: ernie4.Ernie4Moe(config, layer_id=1))
        gen = torch.Generator(device=self.DEVICE).manual_seed(0)
        moe.gate.weight.data.copy_(
            torch.randn(E, self.HIDDEN, generator=gen, device=self.DEVICE)
            / self.HIDDEN**0.5
        )
        self._load(moe.gate.e_score_correction_bias, gen)

        hidden = self._hidden(gen)
        logits = moe.gate(hidden)
        self._check_router(moe.topk, hidden, logits, moe.gate.e_score_correction_bias)

    def test_ernie45_vl_text_and_vision_routers_use_their_own_bias_row(self):
        E = NUM_EXPERTS
        config = SimpleNamespace(
            hidden_act="silu",
            hidden_size=self.HIDDEN,
            num_hidden_layers=2,
            moe_num_experts=[E, E],
            moe_k=TOPK,
            moe_intermediate_size=[16, 16],
            moe_num_shared_experts=0,
            moe_layer_start_index=[0, 0],
            moe_layer_end_index=[1, 1],
        )
        moe = self._block(
            ernie45_moe_vl,
            lambda: ernie45_moe_vl.Ernie4_5_VLMoeMoE(config, layer_id=1),
        )
        gen = torch.Generator(device=self.DEVICE).manual_seed(1)
        # The two rows differ, so a router reading the other row would show.
        for row in (0, 1):
            self._load(moe.e_score_correction_bias.data[row], gen)
        hidden = self._hidden(gen)

        for row, gate, router in (
            (0, moe.text_experts_gate, moe.text_experts_topk),
            (1, moe.vision_experts_gate, moe.vision_experts_topk),
        ):
            gate.weight.data.copy_(
                torch.randn(E, self.HIDDEN, generator=gen, device=self.DEVICE)
                / self.HIDDEN**0.5
            )
            logits, _ = gate(hidden.float())
            with self.subTest(router=("text", "vision")[row]):
                self._check_router(
                    router, hidden, logits, moe.e_score_correction_bias.data[row]
                )


if __name__ == "__main__":
    unittest.main()
