# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0.

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from sglang.srt.hardware_backend.npu.utils import init_npu_backend
from sglang.srt.models import dflash
from sglang.srt.models.dspine import DSpineDecoderLayer, DSpineDraftModel
from sglang.srt.speculative.dflash_worker_v2 import _SelectorDraftSampler
from sglang.srt.speculative.dspine_components import score_dspine_transitions
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.dspine_test_utils import (
    check_refinement_with_nearly_cancelled_residual,
)
from sglang.test.test_utils import CustomTestCase, published_topology

register_npu_ci(est_time=60, suite="extra-b-test-1-npu-a3")


class _Attention(nn.Identity):
    def forward(self, *, hidden_states, **kwargs):
        return hidden_states * 0.125


def _draft():
    config = SimpleNamespace(
        hidden_size=128,
        vocab_size=64,
        num_hidden_layers=2,
        block_size=4,
        is_causal=True,
        dflash_config={
            "mask_token_id": 63,
            "target_layer_ids": [0, 4],
            "selected_prefix_terminal": False,
            "draft_block_causal": True,
            "selected_prefix_feature_writes": True,
            "selected_prefix_feature_write_mode": "independent",
            "selected_prefix_feature_layers": [1, 2],
            "selected_prefix_code_bridge": {"code_size": 64, "rank": 32, "eps": 1e-6},
            "dspine_top_k": 4,
        },
    )
    # Isolate the bridge and selector from the attention cache and TP layers.
    with (
        patch.object(DSpineDecoderLayer, "attention_cls", _Attention),
        patch.object(dflash, "DFlashMLP", nn.Identity),
    ):
        model = DSpineDraftModel(config)
    weights = {}
    for name, tensor in model.state_dict().items():
        if name.endswith("_version") or tensor.ndim == 1:
            weights[name] = torch.ones_like(tensor)
        elif name.endswith("out.weight"):
            weights[name] = torch.zeros_like(tensor)
        else:
            weights[name] = torch.randn_like(tensor) * 0.05
    model.load_weights(weights.items())
    return model.bfloat16()


class TestDSpineNPU(CustomTestCase):
    def setUp(self):
        init_npu_backend()
        torch.manual_seed(42)

    def test_cancellation_repair_and_graph_replay(self):
        check_refinement_with_nearly_cancelled_residual(self, "npu")

    @torch.no_grad()
    def test_bridge_bf16(self):
        with published_topology():
            model = _draft()
        bridge = model.selected_prefix_bridge
        hidden = torch.randn(8, 128, dtype=torch.bfloat16)
        residual = torch.randn_like(hidden)
        ids = torch.randint(0, 64, (8,))
        expected = bridge._forward_eager(hidden, residual, ids, 1, model.norm)
        model.to("npu")
        actual = bridge(hidden.npu(), residual.npu(), ids.npu(), 1, model.norm)
        for a, b in zip(actual, expected):
            torch.testing.assert_close(
                a.cpu().float(), b.float(), atol=0.025, rtol=0.025
            )

    @torch.no_grad()
    def test_draft_lattice_and_greedy_replay(self):
        with published_topology():
            model = _draft().to("npu")
        head = nn.Embedding(64, 128, device="npu", dtype=torch.bfloat16)
        head.weight.mul_(0.05)
        model.prepare_refinement(head)
        selector = model.candidate_selector
        sampler = _SelectorDraftSampler(
            draft_model=model,
            block_size=4,
            max_bs=2,
            device=torch.device("npu"),
            sampling_enabled=False,
            sampling_params_table=None,
        )
        ids = torch.tensor([1, 63, 63, 63, 2, 63, 63, 63], device="npu")
        positions = torch.arange(8, device="npu")
        embeds = torch.randn(8, 128, dtype=torch.bfloat16, device="npu")
        req_pool_indices = torch.tensor([0, 1], dtype=torch.int64, device="npu")
        anchors = ids.view(2, 4)[:, 0]

        def propose():
            hidden = model(ids, positions, None, input_embeds=embeds).hidden_states
            sampler(hidden, ids, req_pool_indices)
            rows = hidden.view(2, 4, 128)[:, 1:]
            candidates, unary = model.compute_candidates(rows.reshape(-1, 128))
            candidates = candidates.view(2, 3, 4)
            scores = selector.build_lattice(
                candidate_ids=candidates,
                unary_logits=unary.view_as(candidates),
                hidden_states=rows,
                anchor_token_ids=anchors,
            )
            return (
                sampler.candidate_out.clone(),
                scores,
                sampler.out.view(2, 3).clone(),
                sampler.q_out.clone(),
            )

        for _ in range(3):
            propose()
        torch.npu.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph):
            captured = propose()
        embeds.add_(0.5)
        graph.replay()
        candidates, scores, tokens, probs = (t.cpu() for t in captured)
        expected_ids, _, _, _ = propose()
        torch.testing.assert_close(candidates, expected_ids.cpu())

        # Compare to CPU rank-space scoring on the current forward's strided rows.
        raw, rms, query = model.last_write_stash
        reference = score_dspine_transitions(
            candidates,
            raw.cpu().view(2, 4, -1)[:, 1:],
            rms.cpu().view(2, 4)[:, 1:],
            query.cpu().view(2, 4, -1)[:, 1:],
            anchors.cpu(),
            codebook=model.selected_prefix_bridge.codebook.cpu(),
            pred_gate=model.pred_gate_f32.cpu(),
            prev=model.prev_f32.cpu(),
            gate_bias=model.gate_bias_f32.cpu(),
            write=model.write_f32.cpu(),
            norm=model.norm_f32.cpu(),
            lm_head_weight=head.weight.cpu(),
            norm_eps=model.norm.variance_epsilon,
        )
        torch.testing.assert_close(scores, reference, atol=5e-3, rtol=5e-3)
        for batch in range(2):
            lane = 0
            for step in range(3):
                lane = reference[batch, step, lane].argmax()
                self.assertEqual(tokens[batch, step], candidates[batch, step, lane])
                torch.testing.assert_close(probs[batch, step], torch.eye(4)[lane])

    @torch.no_grad()
    def test_score_transitions_multi_tile(self):
        # Cross the 16 MiB scoring tile boundary (B * S > rows) with a partial tail tile.
        with published_topology():
            model = _draft().to("npu")
        head = nn.Embedding(64, 128, device="npu", dtype=torch.bfloat16)
        head.weight.mul_(0.05)
        model.prepare_refinement(head)
        b, s, k, h, r = 10, 7, 4, 128, 32
        candidates = torch.randint(0, 64, (b, s, k), device="npu")
        raw = torch.randn(b, s, h, dtype=torch.bfloat16, device="npu")
        rms = torch.rand(b, s, dtype=torch.float32, device="npu") + 0.5
        query = torch.randn(b, s, r, dtype=torch.float32, device="npu")
        anchors = torch.randint(0, 64, (b,), device="npu")
        actual = score_dspine_transitions(
            candidates,
            raw,
            rms,
            query,
            anchors,
            codebook=model.selected_prefix_bridge.codebook,
            pred_gate=model.pred_gate_f32,
            prev=model.prev_f32,
            gate_bias=model.gate_bias_f32,
            write=model.write_f32,
            norm=model.norm_f32,
            lm_head_weight=head.weight,
            norm_eps=model.norm.variance_epsilon,
        )
        reference = score_dspine_transitions(
            candidates.cpu(),
            raw.cpu(),
            rms.cpu(),
            query.cpu(),
            anchors.cpu(),
            codebook=model.selected_prefix_bridge.codebook.cpu(),
            pred_gate=model.pred_gate_f32.cpu(),
            prev=model.prev_f32.cpu(),
            gate_bias=model.gate_bias_f32.cpu(),
            write=model.write_f32.cpu(),
            norm=model.norm_f32.cpu(),
            lm_head_weight=head.weight.cpu(),
            norm_eps=model.norm.variance_epsilon,
        )
        torch.testing.assert_close(actual.cpu(), reference, atol=5e-3, rtol=5e-3)


if __name__ == "__main__":
    unittest.main()
