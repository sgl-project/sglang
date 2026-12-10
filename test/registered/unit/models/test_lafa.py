"""LAFA conditioning, checkpoint completeness and native proposal semantics."""

import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F
from torch import nn
from transformers import PretrainedConfig

from sglang.kernels.fused_op import get_fused_op_backend, set_fused_op_backend
from sglang.kernels.spec import KernelBackend
from sglang.srt.models.dflash import CandidateSelector
from sglang.srt.models.lafa import (
    LAFADraftModel,
    timestep_embedding,
    validate_lafa_config,
)
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=20, suite="base-a-test-cpu")


def config():
    return PretrainedConfig(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        vocab_size=32,
        rms_norm_eps=1e-6,
        hidden_act="silu",
        max_position_embeddings=32,
        rope_theta=10000.0,
        dflash_config=dict(
            block_size=4,
            selector_rank=4,
            selector_top_k=4,
            target_layer_ids=[0, 2],
            conv_kernel_size=2,
            conv_group_size=4,
        ),
        lafa_config=dict(
            block_size=4,
            input_embedding_scale=1.5,
            noise_scale_mult=0.1,
            adaln_share_layers=False,
            own_embed_tokens=True,
            own_lm_head=False,
            inference_steps=1,
            self_condition=False,
        ),
    )


def rmsnorm(x, norm):
    value = x.float()
    value = value * torch.rsqrt(
        value.square().mean(dim=-1, keepdim=True) + norm.variance_epsilon
    )
    return (value * norm.weight.float()).to(x.dtype)


def convolve(x, dynamic, base, block_size, group_size):
    """Independent causal per-block reference, including block boundaries."""
    blocks = x.view(-1, block_size, x.shape[-1])
    delta = dynamic.view(
        blocks.shape[0], block_size, base.shape[0], -1
    ).repeat_interleave(group_size, dim=-1)
    out = torch.zeros_like(blocks)
    for position in range(block_size):
        for tap in range(min(position + 1, base.shape[0])):
            out[:, position] = out[:, position] + blocks[:, position - tap] * base[tap]
            out[:, position] = torch.addcmul(
                out[:, position], blocks[:, position - tap], delta[:, position, tap]
            )
    return out.reshape_as(x)


class AttentionFixture(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(hidden, hidden) / hidden)

    def forward(self, *, positions, hidden_states, forward_batch, **kwargs):
        return F.linear(hidden_states, self.weight)


class TestLAFA(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.previous_backend = get_fused_op_backend()
        set_fused_op_backend(KernelBackend.TORCH)
        self.addCleanup(set_fused_op_backend, self.previous_backend)
        self.enterContext(get_context().override_server_args())
        self.enterContext(get_parallel().override(tp_size=1, tp_rank=0, tp_group=None))
        self.enterContext(
            patch("sglang.srt.layers.rotary_embedding.base._is_cpu", True)
        )
        torch.manual_seed(13)

    def model(self):
        model = LAFADraftModel(config())
        with torch.no_grad():
            for name, parameter in model.named_parameters():
                parameter.normal_(0, 0.04)
                if "norm" in name and name.endswith(".weight"):
                    parameter.fill_(1)
        return model

    def test_inference_policy_is_explicit(self):
        for field, value in (
            ("inference_steps", 2),
            ("inference_steps", True),
            ("self_condition", True),
            ("own_lm_head", True),
            ("own_embed_tokens", False),
            ("noise_scale_mult", float("nan")),
            ("noise_scale_mult", 0),
            ("input_embedding_scale", -1),
            ("block_size", True),
        ):
            with self.subTest(field=field, value=value):
                cfg = config()
                cfg.lafa_config[field] = value
                with self.assertRaises(ValueError):
                    validate_lafa_config(cfg)

    def test_only_flow_layers_request_a_causal_anchor(self):
        from sglang.srt.models.dflash import DFlash2DraftModel

        model = self.model()
        public_model = DFlash2DraftModel(config())
        for layer in model.layers:
            self.assertEqual(layer.self_attn.attn.causal_anchor_block_size, 4)
        for layer in public_model.layers:
            self.assertEqual(layer.self_attn.attn.causal_anchor_block_size, 0)

    def test_unsupported_attention_backend_is_rejected(self):
        model = self.model()
        with patch("sglang.srt.models.lafa.get_attn_backend", return_value=object()):
            with self.assertRaisesRegex(NotImplementedError, "requires FA3"):
                model.layers[0].self_attn(None, None, None)

    def test_missing_policy_field_and_block_override_are_rejected(self):
        cfg = config()
        del cfg.lafa_config["self_condition"]
        with self.assertRaisesRegex(ValueError, "missing"):
            validate_lafa_config(cfg)
        model = self.model()
        with self.assertRaisesRegex(ValueError, "checkpoint's block size"):
            model.set_block_size(8)
        model.set_block_size(4)

    def test_timestep_embedding_matches_training_formula(self):
        times = torch.tensor([1.0, 0.0, 0.25])
        frequencies = torch.tensor([10000 ** (-index / 128) for index in range(128)])
        expected = torch.cat(
            [
                torch.cos(times[:, None] * 1000 * frequencies),
                torch.sin(times[:, None] * 1000 * frequencies),
            ],
            dim=-1,
        )
        torch.testing.assert_close(
            timestep_embedding(times), expected, atol=1e-4, rtol=1e-4
        )

    def test_loaded_conditioning_uses_one_anchor_and_zero_time_proposals(self):
        model = self.model()
        state = {name: p.detach().clone() for name, p in model.named_parameters()}
        model.load_weights(iter(state.items()))
        times = torch.tensor([1.0, 0.0, 0.0, 0.0])
        condition = model.time_embed.mlp(timestep_embedding(times))
        for index, layer in enumerate(model.layers):
            expected = (
                model.adaln_layers[index].adaLN_modulation(condition).chunk(4, -1)
            )
            for i, (actual, reference) in enumerate(
                zip(layer.flow_modulation, expected)
            ):
                if i in (0, 2):
                    reference = 1 + reference
                torch.testing.assert_close(actual, reference)
        expected_sigma = (state["embed_tokens.weight"] * 1.5).std() * 0.1
        torch.testing.assert_close(model._flow_sigma, expected_sigma)
        self.assertTrue(model._flow_ready)

    def test_checkpoint_requires_complete_unique_parameters(self):
        for failure in ("missing", "duplicate", "unexpected", "partial_stack"):
            with self.subTest(failure=failure):
                model = self.model()
                state = [
                    (name, p.detach().clone()) for name, p in model.named_parameters()
                ]
                if failure == "missing":
                    state = [
                        (name, value)
                        for name, value in state
                        if name != "time_embed.mlp.0.weight"
                    ]
                elif failure == "duplicate":
                    state.append(state[0])
                elif failure == "unexpected":
                    state.append(("unused.weight", torch.ones(1)))
                else:
                    name = "layers.0.self_attn.qkv_proj.weight"
                    value = dict(state)[name]
                    state = [(n, v) for n, v in state if n != name]
                    state.extend(
                        [
                            ("layers.0.self_attn.q_proj.weight", value[:16]),
                            ("layers.0.self_attn.k_proj.weight", value[16:24]),
                        ]
                    )
                with self.assertRaises(ValueError):
                    model.load_weights(iter(state))

    def test_split_checkpoint_and_weight_reload_keep_cached_addresses(self):
        model = self.model()
        state = {}
        for name, parameter in model.named_parameters():
            value = parameter.detach().clone()
            if ".qkv_proj." in name:
                for part, tensor in zip(("q", "k", "v"), value.split((16, 8, 8))):
                    state[name.replace("qkv_proj", f"{part}_proj")] = tensor
            elif ".gate_up_proj." in name:
                for part, tensor in zip(("gate", "up"), value.chunk(2)):
                    state[name.replace("gate_up_proj", f"{part}_proj")] = tensor
            else:
                state[name] = value
        model.load_weights(iter(state.items()))
        cached = [model._flow_sigma] + [
            tensor for layer in model.layers for tensor in layer.flow_modulation
        ]
        pointers = [tensor.data_ptr() for tensor in cached]
        previous_sigma = model._flow_sigma.clone()
        state["embed_tokens.weight"] *= 2
        model.load_weights(iter(state.items()))
        self.assertEqual(pointers, [tensor.data_ptr() for tensor in cached])
        torch.testing.assert_close(model._flow_sigma, previous_sigma * 2)
        self.assertFalse(any("flow_scale" in name for name in model.state_dict()))

    def test_convolution_and_gated_layer_match_independent_reference(self):
        model = self.model()
        model.prepare_flow()
        layer = model.layers[0]
        layer.self_attn = AttentionFixture(16)
        hidden = torch.randn(8, 16)
        scales = layer.flow_modulation

        def branch(x, norm, scale, conv, operation):
            normalized = (rmsnorm(x, norm).view(2, 4, 16) * scale).reshape(8, 16)
            dynamic = F.linear(
                normalized.view(2, 4, 16), conv.kernel_projection.weight
            ).reshape(8, 2, 2, 4)
            value = convolve(normalized, dynamic[:, 0], conv.base_kernel[0], 4, 4)
            value = operation(value)
            return convolve(value, dynamic[:, 1], conv.base_kernel[1], 4, 4).view(
                2, 4, 16
            )

        attended = branch(
            hidden,
            layer.input_layernorm,
            scales[0],
            layer.attention_conv,
            lambda value: F.linear(value, layer.self_attn.weight),
        )
        residual = hidden.view(2, 4, 16) + scales[1] * attended

        def mlp(value):
            gate, up = F.linear(value, layer.mlp.gate_up_proj.weight).chunk(2, -1)
            return F.linear(F.silu(gate) * up, layer.mlp.down_proj.weight)

        processed = branch(
            residual.reshape(8, 16),
            layer.post_attention_layernorm,
            scales[2],
            layer.mlp_conv,
            mlp,
        )
        expected = (residual + scales[3] * processed).reshape(8, 16)
        actual, tail, conv_tail = layer(torch.arange(8), hidden, None)
        torch.testing.assert_close(actual, expected)
        self.assertIsNone(tail)
        self.assertIsNone(conv_tail)

    def test_forward_uses_own_anchor_embedding_and_redraws_noise(self):
        model = self.model()
        model.prepare_flow()
        captured = []

        class CaptureLayer(nn.Module):
            def forward(self, positions, hidden, forward_batch):
                captured.append(hidden.clone())
                return hidden, None, None

        model.layers = nn.ModuleList([CaptureLayer()])
        ids = torch.tensor([3, 1, 1, 1, 9, 1, 1, 1])
        for _ in range(2):
            model(ids, torch.arange(8), None, input_embeds=torch.zeros(8, 16))
        expected_anchor = model.embed_tokens(torch.tensor([3, 9])) * 1.5
        for value in captured:
            torch.testing.assert_close(value.view(2, 4, 16)[:, 0], expected_anchor)
        self.assertFalse(torch.equal(captured[0][1:4], captured[1][1:4]))
        with self.assertRaisesRegex(ValueError, "complete draft blocks"):
            model(ids[:3], torch.arange(3), None)

    def test_native_selector_honors_mixed_greedy_and_sampled_rows(self):
        selector = CandidateSelector(
            hidden_size=16, vocab_size=32, state_rank=4, top_k=4
        )
        candidate_ids = torch.arange(12).view(1, 3, 4).expand(2, -1, -1)
        scores = torch.randn(2, 3, 4, 4)
        uniforms = torch.tensor([[0.99, 0.99, 0.99], [0.12, 0.35, 0.77]])
        tokens, q = selector.sample_path(
            candidate_ids=candidate_ids,
            scores=scores,
            uniforms=uniforms,
            temperatures=torch.ones(2),
            greedy_mask=torch.tensor([True, False]),
        )
        previous = [0, 0]
        for position in range(3):
            for batch in range(2):
                row = scores[batch, position, previous[batch]]
                if batch == 0:
                    index = int(row.argmax())
                    expected_q = F.one_hot(torch.tensor(index), 4).float()
                else:
                    expected_q = row.softmax(-1)
                    index = min(
                        int((uniforms[batch, position] >= expected_q.cumsum(-1)).sum()),
                        3,
                    )
                self.assertEqual(
                    int(tokens[batch, position]),
                    int(candidate_ids[batch, position, index]),
                )
                torch.testing.assert_close(q[batch, position], expected_q)
                previous[batch] = index


if __name__ == "__main__":
    unittest.main()
