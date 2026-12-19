"""Unit tests for IQuest-Q1 auxiliary hidden-state capture."""

import unittest
from unittest.mock import patch

import torch
from torch import nn

from sglang.srt.configs.iquest_q1 import IQuestQ1Config
from sglang.srt.layers.layer_boundary import (
    append_stages,
    declare_attn,
    declare_ffn,
    layer_stack,
)
from sglang.srt.layers.layer_boundary.output import OutputTransform
from sglang.srt.layers.layer_boundary.residual.add_norm import UNFUSED_NORM_READOUT
from sglang.srt.layers.logits_processor import (
    LogitsProcessor,
    LogitsProcessorOutput,
)
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode
from sglang.srt.model_executor.model_runner_components.misc_utils import (
    resolve_aux_hidden_states_width,
)
from sglang.srt.models.iquest_q1 import (
    _NORM_REPLACES_RESIDUAL,
    IQuestQ1DecoderLayer,
    IQuestQ1ForCausalLM,
    IQuestQ1Model,
    IQuestQ1RMSNorm,
)
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, published_topology

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class _StubAttention(nn.Module):
    def __init__(self, hidden_size: int, seed: int):
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        self.weight = nn.Parameter(
            torch.randn(hidden_size, hidden_size, generator=gen) * 0.25
        )

    def forward(self, positions, hidden_states, forward_batch):
        return hidden_states @ self.weight


class _StubMLP(nn.Module):
    def __init__(self, hidden_size: int, seed: int):
        super().__init__()
        gen = torch.Generator().manual_seed(seed)
        self.weight = nn.Parameter(
            torch.randn(hidden_size, hidden_size, generator=gen) * 0.25
        )

    def forward(self, hidden_states):
        return hidden_states @ self.weight


def _build_stub_iquest_q1(
    num_layers: int = 8, hidden_size: int = 16, vocab_size: int = 32
):
    """Build an IQuestQ1ForCausalLM on CPU with real stage boundaries and norms."""
    config = IQuestQ1Config(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=4,
        rotary_dim=4,
        mlp_only_layers=[0],
        use_hybrid_layers=False,
        attn_out_scale=0.75,
        ffn_out_scale=0.5,
        first_layer_attn_out_scale=1.0,
        first_layer_ffn_out_scale=0.8,
        rms_norm_eps=1e-6,
    )
    gen = torch.Generator().manual_seed(123)

    model = IQuestQ1ForCausalLM.__new__(IQuestQ1ForCausalLM)
    nn.Module.__init__(model)
    model.config = config
    model.quant_config = None

    inner = IQuestQ1Model.__new__(IQuestQ1Model)
    nn.Module.__init__(inner)
    inner.config = config
    inner.embed_tokens = nn.Embedding(vocab_size, hidden_size)
    with torch.no_grad():
        inner.embed_tokens.weight.copy_(
            torch.randn(vocab_size, hidden_size, generator=gen) * 2.0
        )
    inner.norm = IQuestQ1RMSNorm(hidden_size, eps=config.rms_norm_eps)
    inner.layers_to_capture = []

    layers = nn.ModuleList()
    with layer_stack():
        for layer_id in range(num_layers):
            layer = IQuestQ1DecoderLayer.__new__(IQuestQ1DecoderLayer)
            nn.Module.__init__(layer)
            layer.attention_norm = IQuestQ1RMSNorm(hidden_size, eps=config.rms_norm_eps)
            layer.attn_out_norm = IQuestQ1RMSNorm(hidden_size, eps=config.rms_norm_eps)
            layer.feed_forward_norm = IQuestQ1RMSNorm(
                hidden_size, eps=config.rms_norm_eps
            )
            # Non-unit norm weights make pre-norm vs post-norm differences unmistakable.
            with torch.no_grad():
                layer.attention_norm.weight.fill_(1.3 + 0.1 * layer_id)
                layer.attn_out_norm.weight.fill_(0.9)
                layer.feed_forward_norm.weight.fill_(1.1)
            layer.self_attn = _StubAttention(hidden_size, seed=100 + layer_id)
            layer.mlp = _StubMLP(hidden_size, seed=200 + layer_id)
            layer.is_first_layer = layer_id == 0
            if layer.is_first_layer:
                layer.ffn_out_norm = IQuestQ1RMSNorm(
                    hidden_size, eps=config.rms_norm_eps
                )
                layer.attn_out_scale = config.first_layer_attn_out_scale
                layer.ffn_out_scale = config.first_layer_ffn_out_scale
            else:
                layer.attn_out_scale = config.attn_out_scale
                layer.ffn_out_scale = config.ffn_out_scale
            layer.attn_boundary, layer.ffn_boundary = append_stages(
                (
                    declare_attn(
                        read=(
                            UNFUSED_NORM_READOUT
                            if layer.is_first_layer
                            else _NORM_REPLACES_RESIDUAL
                        ),
                        output_transform=OutputTransform(layer._attn_output),
                    ),
                    layer.attention_norm,
                ),
                (
                    declare_ffn(
                        sparse=layer_id != 0,
                        next_layer_sparse=(layer_id + 1) != 0,
                        read=UNFUSED_NORM_READOUT,
                        output_transform=OutputTransform(layer._ffn_output),
                    ),
                    layer.feed_forward_norm,
                ),
            )
            layers.append(layer)
    inner.layers = layers
    model.model = inner
    model.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
    model.logits_processor = LogitsProcessor(config, logit_scale=config.logit_scale)
    return model


def _reference_layer_outputs(model: IQuestQ1ForCausalLM, input_ids: torch.Tensor):
    """Compute exact per-layer pre-norm outputs y_k directly from IQuest-Q1 math."""
    x = model.model.embed_tokens(input_ids)
    outputs = []
    for layer in model.model.layers:
        h = layer.attention_norm(x)
        attn_res = x if layer.is_first_layer else h
        attn_out = layer._attn_output(layer.self_attn(None, h, None))
        mid = attn_res + attn_out
        ffn_out = layer._ffn_output(layer.mlp(layer.feed_forward_norm(mid)))
        x = mid + ffn_out
        outputs.append(x)
    final_hidden = model.model.norm(x)
    return final_hidden, outputs


def _make_forward_batch(
    num_tokens: int,
    *,
    capture_hidden_mode: CaptureHiddenMode = CaptureHiddenMode.FULL,
    aux_buffer: torch.Tensor | None = None,
    device: str = "cpu",
):
    fb = ForwardBatch(
        forward_mode=ForwardMode.EXTEND,
        batch_size=1,
        input_ids=torch.zeros(num_tokens, dtype=torch.long, device=device),
        req_pool_indices=torch.zeros(1, dtype=torch.long, device=device),
        seq_lens=torch.tensor([num_tokens], dtype=torch.long, device=device),
        seq_lens_cpu=torch.tensor([num_tokens]),
        seq_lens_sum=num_tokens,
        out_cache_loc=torch.arange(num_tokens, dtype=torch.long, device=device),
        extend_num_tokens=num_tokens,
        extend_prefix_lens_cpu=[0],
        extend_seq_lens_cpu=[num_tokens],
        extend_seq_lens=torch.tensor([num_tokens], dtype=torch.long, device=device),
        extend_prefix_lens=torch.zeros(1, dtype=torch.long, device=device),
        extend_start_loc=torch.zeros(1, dtype=torch.long, device=device),
        capture_hidden_mode=capture_hidden_mode,
    )
    fb.aux_hidden_states_buffer = aux_buffer
    return fb


class TestIQuestQ1AuxHiddenCapture(CustomTestCase):
    def test_no_capture_returns_plain_tensor(self):
        with published_topology():
            model = _build_stub_iquest_q1(num_layers=8, hidden_size=16)
            self.assertFalse(model.capture_aux_hidden_states)
            self.assertEqual(model.get_aux_hidden_states_width(), 0)
            self.assertEqual(
                resolve_aux_hidden_states_width(
                    model=model,
                    spec_algorithm=SpeculativeAlgorithm.DFLASH,
                    is_draft_worker=False,
                ),
                0,
            )
            input_ids = torch.tensor([1, 5, 9, 2])
            fb = _make_forward_batch(len(input_ids))
            out = model.model(input_ids, torch.arange(len(input_ids)), fb)
            expected_final, _ = _reference_layer_outputs(model, input_ids)
            self.assertIsInstance(out, torch.Tensor)
            torch.testing.assert_close(out, expected_final, atol=1e-5, rtol=1e-5)

    def test_dflash_and_eagle3_capture_exact_pre_norm_layer_outputs(self):
        with published_topology():
            model = _build_stub_iquest_q1(num_layers=8, hidden_size=16)
            input_ids = torch.tensor([0, 3, 7, 11, 15])
            positions = torch.arange(len(input_ids))
            expected_final, ref_layers = _reference_layer_outputs(model, input_ids)

            # Baseline without capture for bit-exact final hidden check.
            base_final = model.model(
                input_ids, positions, _make_forward_batch(len(input_ids))
            )

            # Capture layer 0, middle layers, AND final layer (7).
            layer_ids = [0, 2, 5, 7]
            model.set_dflash_layers_to_capture(layer_ids)
            self.assertTrue(model.capture_aux_hidden_states)
            self.assertEqual(model.get_aux_hidden_states_width(), 4 * 16)
            self.assertEqual(
                resolve_aux_hidden_states_width(
                    model=model,
                    spec_algorithm=SpeculativeAlgorithm.DFLASH,
                    is_draft_worker=False,
                ),
                4 * 16,
            )

            fb = _make_forward_batch(len(input_ids))
            final_hidden, packed_aux = model.model(input_ids, positions, fb)

            # Main stream must remain bit-exact with capture off.
            torch.testing.assert_close(final_hidden, base_final, atol=0.0, rtol=0.0)
            torch.testing.assert_close(
                final_hidden, expected_final, atol=1e-5, rtol=1e-5
            )

            expected_aux = torch.cat([ref_layers[i] for i in layer_ids], dim=-1)
            self.assertEqual(packed_aux.shape, (len(input_ids), 4 * 16))
            torch.testing.assert_close(packed_aux, expected_aux, atol=1e-5, rtol=1e-5)

            # Explicitly confirm layer k output is PRE-attention_norm of layer k+1
            # (not the _NORM_REPLACES_RESIDUAL normalized residual).
            post_norm_layer_2 = model.model.layers[3].attention_norm(ref_layers[2])
            captured_layer_2 = packed_aux[:, 16:32]
            self.assertGreater(
                (captured_layer_2 - post_norm_layer_2).abs().max().item(), 0.1
            )

            # Default EAGLE3 layer selection ([2, 8//2, 8-3] = [2, 4, 5] -> layers [1, 3, 4]).
            model.set_eagle3_layers_to_capture(None)
            self.assertEqual(model.model.layers_to_capture, [2, 4, 5])
            self.assertEqual(model.get_aux_hidden_states_width(), 3 * 16)
            _, eagle_aux = model.model(
                input_ids, positions, _make_forward_batch(len(input_ids))
            )
            torch.testing.assert_close(
                eagle_aux,
                torch.cat([ref_layers[1], ref_layers[3], ref_layers[4]], dim=-1),
                atol=1e-5,
                rtol=1e-5,
            )

    def test_shared_cuda_graph_buffer_written_in_place(self):
        with published_topology():
            model = _build_stub_iquest_q1(num_layers=8, hidden_size=16)
            input_ids = torch.tensor([2, 4, 6])
            positions = torch.arange(len(input_ids))
            _, ref_layers = _reference_layer_outputs(model, input_ids)

            model.set_dflash_layers_to_capture([1, 4, 7])
            shared_buf = torch.full((len(input_ids), 3 * 16), -999.0)
            fb = _make_forward_batch(len(input_ids), aux_buffer=shared_buf)
            _, packed_aux = model.model(input_ids, positions, fb)

            self.assertIs(packed_aux, shared_buf)
            torch.testing.assert_close(
                shared_buf,
                torch.cat([ref_layers[1], ref_layers[4], ref_layers[7]], dim=-1),
                atol=1e-5,
                rtol=1e-5,
            )

    def test_tp_output_transform_completes_before_capture_snapshot(self):
        """Under TP > 1, OutputTransform forces all-reduce + transform before capture."""
        from sglang.srt.runtime_context import get_parallel

        class _FakeGroup:
            world_size = 2
            cpu_group = None

            def all_reduce(self, tensor):
                # Simulate summing two identical rank-local partials.
                return tensor * 2.0

        fake_tp = _FakeGroup()
        with (
            published_topology(tp_size=2),
            get_parallel().override(
                tp_group=fake_tp,
                attn_tp_group=fake_tp,
                moe_tp_group=fake_tp,
            ),
            patch(
                "sglang.srt.layers.layer_boundary.ops.tensor_model_parallel_all_reduce",
                side_effect=lambda x: x * 2.0,
            ),
            patch(
                "sglang.srt.layers.layer_boundary.ops.attention_tensor_model_parallel_all_reduce",
                side_effect=lambda x: x * 2.0,
            ),
        ):
            # Build layer 0 (dense, ffn_out_norm + scale) + layer 1 (MoE, scale) under TP=2.
            model = _build_stub_iquest_q1(num_layers=3, hidden_size=16)
            layer0 = model.model.layers[0]
            # Verify OutputTransform disables deferred all-reduce even when TP > 1.
            fb = _make_forward_batch(4)
            self.assertFalse(
                layer0.ffn_boundary.plan.path_for(fb).output.may_defer_to_next
            )

            input_ids = torch.tensor([1, 2, 3, 4])
            positions = torch.arange(4)
            x = model.model.embed_tokens(input_ids)
            # Manual reference with TP=2 reduction (2x partial) before OutputTransform:
            h0 = layer0.attention_norm(x)
            attn0 = layer0._attn_output(layer0.self_attn(positions, h0, fb) * 2.0)
            mid0 = x + attn0
            ffn0 = layer0._ffn_output(layer0.mlp(layer0.feed_forward_norm(mid0)) * 2.0)
            expected_y0 = mid0 + ffn0

            model.set_dflash_layers_to_capture([0])
            _, packed = model.model(input_ids, positions, _make_forward_batch(4))
            torch.testing.assert_close(packed, expected_y0, atol=1e-5, rtol=1e-5)

    def test_causal_lm_forward_passes_aux_to_logits_processor(self):
        with published_topology(
            enable_return_aux_hidden_states=True,
            speculative_algorithm="DFLASH",
            return_aux_hidden_state_layer_ids=[1, 4],
        ):
            model = _build_stub_iquest_q1(num_layers=8, hidden_size=16, vocab_size=32)
            model.set_dflash_layers_to_capture([1, 4])
            input_ids = torch.tensor([1, 2, 3, 4])
            positions = torch.arange(len(input_ids))
            expected_final, ref_layers = _reference_layer_outputs(model, input_ids)

            fb = _make_forward_batch(
                len(input_ids), capture_hidden_mode=CaptureHiddenMode.FULL
            )
            with patch.object(
                model.logits_processor,
                "_get_logits",
                side_effect=lambda states, lm_head, *args, **kwargs: lm_head(states),
            ):
                output = model(input_ids, positions, fb)

            self.assertIsInstance(output, LogitsProcessorOutput)
            torch.testing.assert_close(
                output.last_hidden_states, expected_final, atol=1e-5, rtol=1e-5
            )
            torch.testing.assert_close(
                output.hidden_states,
                torch.cat([ref_layers[1], ref_layers[4]], dim=-1),
                atol=1e-5,
                rtol=1e-5,
            )

    def test_layer_id_validation(self):
        with published_topology():
            model = _build_stub_iquest_q1(num_layers=8, hidden_size=16)
            with self.assertRaisesRegex(ValueError, "explicit layer_ids"):
                model.set_dflash_layers_to_capture(None)
            for bad in ([], [-1], [8], [2, 2], [4, 1]):
                with self.subTest(bad=bad):
                    with self.assertRaises(ValueError):
                        model.set_dflash_layers_to_capture(bad)
                    with self.assertRaises(ValueError):
                        model.set_eagle3_layers_to_capture(bad)

            small = _build_stub_iquest_q1(num_layers=4, hidden_size=16)
            with self.assertRaisesRegex(ValueError, "at least 7 layers"):
                small.set_eagle3_layers_to_capture(None)
            small.set_eagle3_layers_to_capture([0, 2, 3])
            self.assertEqual(small.model.layers_to_capture, [1, 3, 4])


if __name__ == "__main__":
    unittest.main()
