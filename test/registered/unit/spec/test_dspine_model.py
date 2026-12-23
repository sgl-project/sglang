# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0.

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from test_dspine import bridge_config, make_bridge
from torch import nn

from sglang.srt.models import dflash
from sglang.srt.models.dspine import DSpineDecoderLayer, DSpineDraftModel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import published_topology

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class ReferenceNorm(nn.Module):
    def __init__(self, hidden_size, eps):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = eps
        self.calls = 0

    def forward(self, hidden, residual=None):
        self.calls += 1
        state = hidden if residual is None else hidden + residual
        result = (
            state
            * torch.rsqrt(state.square().mean(-1, keepdim=True) + self.variance_epsilon)
            * self.weight
        )
        return result if residual is None else (result, state)


class ReferenceAttention(nn.Module):
    def __init__(self, *, config, layer_id, quant_config, prefix):
        super().__init__()

    def forward(self, *, hidden_states, **kwargs):
        return hidden_states * 0.125


class ReferenceMLP(nn.Linear):
    def __init__(self, *, config, quant_config, prefix):
        super().__init__(config.hidden_size, config.hidden_size, bias=False)


def draft():
    config = bridge_config()
    config.is_causal = True
    with (
        published_topology(),
        patch.object(DSpineDecoderLayer, "attention_cls", ReferenceAttention),
        patch.object(dflash, "RMSNorm", ReferenceNorm),
        patch.object(dflash, "DFlashMLP", ReferenceMLP),
    ):
        model = DSpineDraftModel(config)
    bridge_prefix = "selected_prefix_bridge."
    weights = [
        (
            name,
            torch.ones_like(param)
            if param.ndim == 1
            else torch.randn_like(param) * 0.1,
        )
        for name, param in model.named_parameters()
        if not name.startswith(bridge_prefix)
    ]
    weights.extend(
        (bridge_prefix + name, tensor)
        for name, tensor in make_bridge().state_dict().items()
    )
    model.load_weights(weights)
    head = nn.Linear(8, 13, bias=False)
    model.prepare_refinement(head)
    return model


class TestDSpineModel(unittest.TestCase):
    def test_input_embedding_precedence(self):
        model = draft()
        ids = torch.empty(0, dtype=torch.long)
        explicit = torch.empty(0, 8)
        local = torch.empty_like(explicit)
        shared = torch.empty_like(explicit)
        model.embed_tokens = lambda _: local
        model.forward_embed = lambda _: shared

        self.assertIs(model.forward(ids, ids, None, explicit).hidden_states, explicit)
        self.assertIs(model.forward(ids, ids, None).hidden_states, local)
        model.embed_tokens = None
        self.assertIs(model.forward(ids, ids, None).hidden_states, shared)
        del model.forward_embed
        with self.assertRaisesRegex(ValueError, "requires target input embeddings"):
            model.forward(ids, ids, None)

    def test_fused_next_norm_is_not_applied_twice(self):
        model = draft()
        ids = torch.tensor([2, 12, 12, 12, 7, 12, 12, 12])
        output = model.forward(
            ids, torch.arange(8), None, input_embeds=torch.randn(8, 8)
        )
        self.assertEqual(output.hidden_states.shape, (8, 8))
        self.assertEqual(
            [layer.input_layernorm.calls for layer in model.layers], [1, 0, 0]
        )
        self.assertEqual(model.norm.calls, 0)
        self.assertEqual(model.last_write_stash[0].shape, (8, 8))
        self.assertEqual(model.last_write_stash[1].shape, (8,))
        self.assertEqual(model.last_write_stash[2].shape, (8, 4))

    def test_refinement_uses_current_batch_and_rejects_stale_geometry(self):
        model = draft()
        for batch in (2, 1, 3):
            ids = torch.full((batch * 4,), 12)
            model.forward(
                ids,
                torch.arange(batch * 4),
                None,
                input_embeds=torch.randn(batch * 4, 8),
            )
            candidates = torch.arange(4).expand(batch, 3, 4)
            scores = model.candidate_selector.build_lattice(
                candidate_ids=candidates,
                unary_logits=torch.zeros_like(candidates),
                hidden_states=torch.empty(batch, 3, 8),
                anchor_token_ids=ids.view(batch, 4)[:, 0],
            )
            self.assertEqual(scores.shape, (batch, 3, 4, 4))
            self.assertTrue(torch.isfinite(scores).all())
        with self.assertRaisesRegex(ValueError, "current request blocks"):
            model.candidate_selector.build_lattice(
                candidate_ids=torch.zeros(1, 3, 4, dtype=torch.long),
                unary_logits=None,
                hidden_states=None,
                anchor_token_ids=torch.zeros(1, dtype=torch.long),
            )

    def test_shared_sampler_reports_the_realized_conditional_proposal(self):
        model = draft()
        torch.manual_seed(19)
        ids = torch.full((8,), 12)
        model.forward(ids, torch.arange(8), None, input_embeds=torch.randn(8, 8))
        candidates = torch.tensor([1, 3, 5, 7]).expand(2, 3, 4)
        scores = model.candidate_selector.build_lattice(
            candidate_ids=candidates,
            unary_logits=None,
            hidden_states=None,
            anchor_token_ids=ids.view(2, 4)[:, 0],
        )
        temperatures = torch.tensor([0.8, 1.0])
        greedy = torch.tensor([False, True])
        tokens, probabilities = model.candidate_selector.sample_path(
            candidate_ids=candidates,
            scores=scores,
            uniforms=torch.tensor([[0.1, 0.7, 0.4], [0.5, 0.5, 0.5]]),
            temperatures=temperatures,
            greedy_mask=greedy,
        )
        for b in range(2):
            previous = 0
            for step in range(3):
                index = int((candidates[b, step] == tokens[b, step]).nonzero()[0])
                if greedy[b]:
                    expected = torch.nn.functional.one_hot(
                        torch.tensor(index), 4
                    ).float()
                else:
                    expected = torch.softmax(
                        scores[b, step, previous] / temperatures[b], dim=-1
                    )
                torch.testing.assert_close(probabilities[b, step], expected)
                previous = index

    def test_backbone_reload_invalidation_preserves_shared_target_head(self):
        model = draft()
        head = model.lm_head.weight.clone()
        bridge = model.selected_prefix_bridge
        weights = [
            (f"selected_prefix_bridge.{name}", tensor.clone())
            for name, tensor in bridge.state_dict().items()
        ]
        # A complete bridge with no backbone must fail even after a valid load.
        with self.assertRaisesRegex(ValueError, "Missing or non-finite"):
            model.load_weights(weights)
        torch.testing.assert_close(model.lm_head.weight, head, atol=0, rtol=0)
        self.assertFalse(model._refinement_ready)
        self.assertIsNone(model.last_write_stash)

    def test_reload_cannot_overwrite_shared_target_head(self):
        model = draft()
        head = model.lm_head.weight.clone()
        with self.assertRaisesRegex(ValueError, "must not contain"):
            model.load_weights([("model.lm_head.weight", torch.zeros_like(head))])
        torch.testing.assert_close(model.lm_head.weight, head, atol=0, rtol=0)

    def test_complete_reload_refreshes_refinement_and_preserves_head(self):
        model = draft()
        weights = [
            (name, tensor.clone())
            for name, tensor in model.state_dict().items()
            if not name.startswith("lm_head.")
        ]
        names = (
            "pred_gate_f32",
            "prev_f32",
            "write_f32",
            "norm_f32",
            "normed_write_f32",
            "write_gram_f32",
            "sender_weight_f32",
        )
        pointers = {name: getattr(model, name).data_ptr() for name in names}
        previous_gram = model.write_gram_f32.clone()
        previous_normed = model.normed_write_f32.clone()
        previous_sender = model.sender_weight_f32.clone()
        for name, tensor in weights:
            if name in (
                "selected_prefix_bridge.prev.weight",
                "selected_prefix_bridge.feature_write_weights",
            ):
                tensor.add_(0.1)
        head = model.lm_head.weight.clone()
        model.load_weights(weights)
        self.assertTrue(model._refinement_ready)
        self.assertFalse(torch.equal(previous_gram, model.write_gram_f32))
        self.assertFalse(torch.equal(previous_normed, model.normed_write_f32))
        self.assertEqual(
            pointers, {name: getattr(model, name).data_ptr() for name in names}
        )
        self.assertFalse(torch.equal(previous_sender, model.sender_weight_f32))
        torch.testing.assert_close(model.lm_head.weight, head, atol=0, rtol=0)
        bridge = model.selected_prefix_bridge
        torch.testing.assert_close(
            model.sender_weight_f32,
            torch.cat((bridge.predecessor_gate.weight, bridge.prev.weight)),
        )

    def test_speculators_per_layer_weights_load_into_native_bridge(self):
        model = draft()
        bridge = model.selected_prefix_bridge
        native = {name: tensor.clone() for name, tensor in bridge.state_dict().items()}
        weights = {
            name: tensor.clone()
            for name, tensor in model.state_dict().items()
            if not name.startswith(("lm_head.", "selected_prefix_bridge."))
        }
        weights.update(
            {
                "transfer_embeddings": native["codebook"],
                "injection.receiver_gate.weight": native["gate.weight"],
                "injection.predecessor_gate.weight": native["predecessor_gate.weight"],
                "injection.message.weight": native["prev.weight"],
                "injection.gate_bias": native["gate.bias"],
                **{
                    f"injection.readouts.{i}.weight": bridge.layer_read_weight(
                        i
                    ).clone()
                    for i in range(bridge.num_layers)
                },
                **{
                    f"injection.writes.{i}.weight": weight
                    for i, weight in enumerate(native["feature_write_weights"])
                },
            }
        )
        model.load_weights(
            (f"model.{name}", tensor) for name, tensor in weights.items()
        )
        for name, tensor in bridge.state_dict().items():
            torch.testing.assert_close(tensor, native[name], atol=0, rtol=0)
        del weights["injection.readouts.1.weight"]
        with self.assertRaisesRegex(ValueError, "Missing DSPINE Speculators weights"):
            model.load_weights(weights.items())

    def test_sharded_refinement_matches_full_head_and_syncs_sampling(self):
        for ranges in (((0, 7), (7, 13)), ((0, 4), (4, 7), (7, 10), (10, 13))):
            with self.subTest(tp_size=len(ranges)):
                self._check_sharded_refinement(ranges)

    def _check_sharded_refinement(self, ranges):
        model = draft()
        model.candidate_selector.top_k = 4 if len(ranges) == 2 else 2
        input_ids = torch.tensor([2, 12, 12, 12, 7, 12, 12, 12])
        model.forward(input_ids, torch.arange(8), None, input_embeds=torch.randn(8, 8))
        ids_by_step = (
            [[0, 1, 7, 12], [2, 4, 8, 9], [1, 5, 7, 10]]
            if len(ranges) == 2
            else [[0, 12], [4, 8], [1, 10]]
        )
        candidates = torch.tensor([ids_by_step]).expand(2, -1, -1)
        lattice_inputs = dict(
            candidate_ids=candidates,
            unary_logits=None,
            hidden_states=None,
            anchor_token_ids=input_ids.view(2, 4)[:, 0],
        )
        selector = model.candidate_selector
        reference = selector.build_lattice(**lattice_inputs)
        full_weight = model.lm_head.weight.detach().clone()
        shared_uniforms = torch.rand(2, 3)
        sampling = dict(
            candidate_ids=candidates,
            scores=reference,
            temperatures=torch.tensor([1.0, 0.7]),
            greedy_mask=torch.tensor([True, False]),
        )
        expected_tokens, expected_q = selector.sample_path(
            uniforms=shared_uniforms, **sampling
        )

        partials = []

        class TPGroup:
            world_size = len(ranges)
            ranks = list(range(world_size))

            def all_reduce(self, scores):
                partials.append(scores.clone())
                return torch.stack(partials).sum(0)

            def broadcast(self, uniforms, src):
                self.broadcast_calls = getattr(self, "broadcast_calls", 0) + 1
                assert src == 0
                return shared_uniforms

        group = TPGroup()
        for start, end in ranges:
            # Include padding and a shard boundary not divisible by top_k.
            head = nn.Linear(8, 8, bias=False)
            with torch.no_grad():
                head.weight[: end - start].copy_(full_weight[start:end])
            head.org_vocab_size = 13
            head.tp_size = len(ranges)
            head.tp_group = group
            head.shard_indices = SimpleNamespace(
                org_vocab_start_index=start,
                org_vocab_end_index=end,
                num_org_elements=end - start,
            )
            model.prepare_refinement(head, tp_group=group)
            scores = selector.build_lattice(**lattice_inputs)
            other = (candidates < start) | (candidates >= end)
            self.assertTrue((~other).any())
            assert (
                torch.count_nonzero(partials[-1].masked_select(other.unsqueeze(-2)))
                == 0
            )
        torch.testing.assert_close(scores, reference)
        tokens, q = selector.sample_path(
            uniforms=1 - shared_uniforms, **(sampling | {"scores": scores})
        )
        torch.testing.assert_close(tokens, expected_tokens)
        torch.testing.assert_close(q, expected_q)
        self.assertEqual(group.broadcast_calls, 1)

        head.tp_group = SimpleNamespace(ranks=group.ranks[::-1])
        with self.assertRaisesRegex(ValueError, "matching target head and draft TP"):
            model.prepare_refinement(head, tp_group=group)

    def test_npu_head_format_checked_before_reusing_cached_head(self):
        model = draft()
        with (
            patch.object(nn.Parameter, "device", SimpleNamespace(type="npu")),
            patch.object(torch.ops.npu, "get_npu_format", create=True) as get_format,
        ):
            get_format.return_value = 2  # ND
            model.prepare_refinement(model.lm_head)
            get_format.return_value = 29  # FRACTAL_NZ
            with self.assertRaisesRegex(ValueError, "ND format"):
                model.prepare_refinement(model.lm_head)

    def test_padded_head_must_cover_exact_logical_vocabulary(self):
        model = draft()
        padded_head = nn.Linear(8, 16, bias=False)
        padded_head.org_vocab_size = 13
        model.prepare_refinement(padded_head)
        self.assertIs(model.lm_head, padded_head)

        for logical_vocab in (12, 16):
            padded_head.org_vocab_size = logical_vocab
            with (
                self.subTest(logical_vocab=logical_vocab),
                self.assertRaisesRegex(ValueError, "full logical vocabulary"),
            ):
                model.prepare_refinement(padded_head)

    def test_partial_blocks_are_rejected(self):
        model = draft()
        with self.assertRaisesRegex(ValueError, "complete trained request blocks"):
            model.forward(
                torch.zeros(3, dtype=torch.long),
                torch.arange(3),
                None,
                input_embeds=torch.randn(3, 8),
            )


if __name__ == "__main__":
    unittest.main()
