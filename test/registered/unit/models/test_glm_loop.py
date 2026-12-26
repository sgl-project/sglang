"""Unit tests for srt/models/glm_loop: the LoopLM slot sharing and schedule."""

import copy
import itertools
import sys
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from torch import nn

from sglang.srt.configs.glm_loop import (
    GlmLoopTextConfig,
    expand_glm_loop_config,
    resolve_glm_loop_layout,
    resolve_glm_loop_stage,
)
from sglang.srt.configs.model_config import dsa_layer_skips_topk
from sglang.srt.layers.attention.dsa import dsa_loop
from sglang.srt.layers.attention.dsa.dsa_loop import (
    SPARSE_TOPK_GRANULARITY,
    PaddedQueryBuffer,
    _current_bank_window,
    build_window_slots,
    kv_write_loc,
    window_offsets,
)
from sglang.srt.layers.cp.interleave import (
    InterleaveContextParallelMetadata,
    InterleaveCPStrategy,
)
from sglang.srt.layers.layer_boundary.residual import batch as residual_batch
from sglang.srt.layers.quantization.modelopt_quant import ModelOptMixedPrecisionConfig
from sglang.srt.layers.rotary_embedding.mrope import MRotaryEmbedding
from sglang.srt.mem_cache.memory_pool import KVWriteLoc, unwrap_write_loc
from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
from sglang.srt.model_executor.forward_batch_info import PPProxyTensors
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models import deepseek_nextn
from sglang.srt.models.deepseek_common.attention_forward_methods import forward_mla
from sglang.srt.models.deepseek_common.attention_forward_methods.forward_mla import (
    DeepseekMLAForwardMixin,
)
from sglang.srt.models.deepseek_nextn import DeepseekV3ForCausalLMNextN
from sglang.srt.models.glm5_next import (
    Glm5NextDecoderLayer,
    Glm5NextForConditionalGeneration,
    Glm5NextModel,
    swiglu_clamped,
)
from sglang.srt.models.glm_loop import (
    GlmLoopDecoderLayer,
    GlmLoopForConditionalGeneration,
    GlmLoopModel,
    GlmLoopSharedSlots,
    GlmLoopSlot,
    GlmLoopState,
    alias_module_parameters,
    blend_cycle_output,
    damp_beta,
    expand_glm_loop_quantization,
    glm_loop_damp_gate_cycles,
    iter_glm_loop_nextn_weights,
    iter_glm_loop_weights,
    remap_glm_loop_weight_name,
    serve_block_fp8_experts_as_mxfp8,
    stage_weight_name,
)
from sglang.srt.models.glm_loop_nextn import GlmLoopForConditionalGenerationNextN
from sglang.srt.models.glm_loop_pipeline import LoopHandoff, cycle0_topk_anchors
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

PRELUDE, LOOP, CYCLES, CODA = 3, 4, 2, 2
PHYSICAL = PRELUDE + LOOP + CODA


@pytest.mark.parametrize("limit", [None, 10.0])
def test_vision_swiglu_respects_optional_clamp(limit):
    """An absent clamp preserves large activations; an explicit limit still clips."""
    gate_up = torch.tensor([[20.0, -20.0, 4.0, -4.0, 30.0, -30.0, 2.0, -2.0]])
    expected_gate = torch.tensor([[20.0 if limit is None else 10.0, -20.0, 4.0, -4.0]])
    expected_up = torch.tensor(
        [[30.0, -30.0, 2.0, -2.0] if limit is None else [10.0, -10.0, 2.0, -2.0]]
    )
    actual = swiglu_clamped.__wrapped__(gate_up, limit)
    torch.testing.assert_close(
        actual, torch.nn.functional.silu(expected_gate) * expected_up
    )


def make_config(cycles=CYCLES, indexer_types=None, quantization_config=None):
    return GlmLoopTextConfig(
        architectures=["GlmLoopForConditionalGeneration"],
        num_hidden_layers=PHYSICAL,
        hidden_size=8,
        index_topk=2048,
        index_head_dim=128,
        index_n_heads=32,
        qk_rope_head_dim=8,
        loop_prelude_layers=PRELUDE,
        loop_layers=LOOP,
        loop_cycles=cycles,
        loop_coda_layers=CODA,
        loop_swa_window=128,
        layer_types=["indexed_attention"] * PHYSICAL,
        mlp_layer_types=["dense"] * 2 + ["sparse"] * (PHYSICAL - 2),
        indexer_types=indexer_types,
        # Three MRoPE pair counts covering qk_rope_head_dim / 2.
        rope_parameters={
            "rope_type": "default",
            "mrope_section": [1, 1, 2],
            "rope_theta": 1000000,
        },
        quantization_config=quantization_config,
    )


def make_layout():
    return resolve_glm_loop_layout(make_config())


class _TopKConfig:
    def __init__(self, correction_bias):
        self.correction_bias = correction_bias


class _Gate(nn.Module):
    def __init__(self, num_experts: int):
        super().__init__()
        self.e_score_correction_bias = nn.Parameter(torch.zeros(num_experts))


class _MoE(nn.Module):
    """The router-bias captures a real MoE block keeps outside its parameters."""

    def __init__(self, num_experts: int = 4):
        super().__init__()
        self.gate = _Gate(num_experts)
        self.topk = nn.Module()
        self.topk.topk_config = _TopKConfig(self.gate.e_score_correction_bias)
        self.correction_bias = self.gate.e_score_correction_bias.data


class _Attention(nn.Module):
    """The MLA tensors derived from kv_b_proj after loading."""

    def __init__(self):
        super().__init__()
        self.kv_b_proj = nn.Linear(4, 4, bias=False)
        self.w_kc = None
        self.w_vc = None
        self.w_scale = 1.0
        self.w_scale_k = None
        self.w_scale_v = None
        self.use_deep_gemm_bmm = False


class _QuantMethod:
    def __init__(self):
        self.weight_block_size = None


class _Dispatcher:
    def __init__(self):
        self.quant_config = {}

    def set_quant_config(self, quant_config):
        self.quant_config = quant_config


class _Experts(nn.Module):
    """A quantized module the loader's postprocess runs on."""

    def __init__(self, layer_id: int):
        super().__init__()
        self.w13_weight = nn.Parameter(torch.zeros(2, 4))
        self.quant_method = _QuantMethod()
        self.dispatcher = _Dispatcher()
        self.layer_id = layer_id


def _postprocess(experts: _Experts) -> None:
    """What an fp8 MoE postprocess leaves on the module it is handed."""
    experts._kernel_alpha = torch.ones(2)
    experts.quant_method.weight_block_size = [128, 128]
    experts.dispatcher.set_quant_config({"weight_dtype": torch.float8_e4m3fn})


class _Block(nn.Module):
    """A layer-shaped stand-in: nested parameters plus per-slot state."""

    def __init__(self, layer_id: int):
        super().__init__()
        self.inner = nn.Linear(4, 4, bias=True)
        self.scale = nn.Parameter(torch.full((2,), float(layer_id)))
        self.self_attn = _Attention()
        self.mlp = _MoE()
        self.experts = _Experts(layer_id)
        self.layer_id = layer_id


class TestLoopParameterAliasing(CustomTestCase):
    def test_alias_shares_storage_but_not_slot_state(self):
        """A later cycle runs the cycle-0 weights with its own KV layer id."""
        source, alias = _Block(0), _Block(1)
        alias_module_parameters(alias, source)

        for name, parameter in source.named_parameters():
            self.assertIs(parameter, dict(alias.named_parameters())[name], name)
        self.assertEqual(alias.layer_id, 1)

        # A later write through the source is seen by the alias: the loader
        # fills only the cycle-0 names.
        with torch.no_grad():
            source.inner.weight.fill_(7.0)
        self.assertTrue(torch.equal(alias.inner.weight, source.inner.weight))

    def test_alias_requires_identical_parameter_trees(self):
        class Other(nn.Module):
            def __init__(self):
                super().__init__()
                self.inner = nn.Linear(4, 4, bias=False)

        with self.assertRaises(RuntimeError):
            alias_module_parameters(Other(), _Block(0))

    def test_later_cycle_omits_the_source_indexer(self):
        """A full cycle-0 slot owns an indexer; its paired slot reuses Top-K."""
        layout = make_layout()
        layers = nn.ModuleList(
            [_Block(slot) for slot in range(layout.effective_layers)]
        )
        for dst, src in layout.alias_pairs:
            layers[src].self_attn.indexer = nn.Linear(4, 4, bias=False)
            layers[dst].self_attn.indexer = None
            alias_module_parameters(layers[dst], layers[src])

        shared = GlmLoopSharedSlots(layers, layout.alias_pairs)
        shared.snapshot_sources()
        source_slot, alias_slot = layout.alias_pairs[0][::-1]
        replacement = nn.Parameter(torch.full((4, 4), 9.0))
        layers[source_slot].self_attn.kv_b_proj.weight = replacement
        shared.rebind()

        self.assertIsNone(layers[alias_slot].self_attn.indexer)
        self.assertIs(layers[alias_slot].self_attn.kv_b_proj.weight, replacement)
        self.assertFalse(
            getattr(
                layers[source_slot].self_attn.indexer,
                "quantized_parameters_are_shared",
                False,
            )
        )

    def test_alias_modules_are_marked_for_the_loader(self):
        """The loader's module walk skips these, because running the
        quantization postprocess on an alias would transform the cycle-0
        storage a second time."""
        layout = make_layout()
        layers = nn.ModuleList(
            [_Block(slot) for slot in range(layout.effective_layers)]
        )
        GlmLoopSharedSlots(layers, layout.alias_pairs)

        alias_slots = {dst for dst, _ in layout.alias_pairs}
        for slot, layer in enumerate(layers):
            shared = [
                getattr(module, "quantized_parameters_are_shared", False)
                for module in layer.modules()
            ]
            if slot in alias_slots:
                self.assertTrue(all(flag is True for flag in shared), slot)
            else:
                self.assertTrue(all(flag is False for flag in shared), slot)

    def test_rebind_shares_post_quantization_parameters(self):
        """The postprocess may replace a Parameter; the alias must follow it."""
        layout = make_layout()
        layers = nn.ModuleList(
            [_Block(slot) for slot in range(layout.effective_layers)]
        )
        for dst, src in layout.alias_pairs:
            alias_module_parameters(layers[dst], layers[src])
        shared = GlmLoopSharedSlots(layers, layout.alias_pairs)
        shared.snapshot_sources()

        source_slot = layout.first_cycle_start
        repacked = nn.Parameter(torch.full((4, 4), 3.0))
        layers[source_slot].inner.weight = repacked
        derived_w_kc = torch.full((2, 2), 5.0)
        layers[source_slot].self_attn.w_kc = derived_w_kc
        layers[source_slot].self_attn.use_deep_gemm_bmm = True

        shared.rebind()

        alias_slot = layout.cycle_starts[1]
        alias = layers[alias_slot]
        self.assertIs(alias.inner.weight, repacked)
        self.assertEqual(alias.layer_id, alias_slot)
        # The derived MLA tensors are computed only for the slots that appear
        # in the checkpoint, so an alias must take the source's.
        self.assertIs(alias.self_attn.w_kc, derived_w_kc)
        self.assertTrue(alias.self_attn.use_deep_gemm_bmm)

    def test_rebind_repoints_the_router_bias_captures(self):
        """DeepseekV2MoE caches gate.e_score_correction_bias where
        named_parameters() cannot see it; an alias left pointing at its own
        uninitialized tensor would route on garbage, since the loader never
        fills a later-cycle name."""
        layout = make_layout()
        layers = nn.ModuleList(
            [_Block(slot) for slot in range(layout.effective_layers)]
        )
        for dst, src in layout.alias_pairs:
            alias_module_parameters(layers[dst], layers[src])
        source_slot, alias_slot = layout.first_cycle_start, layout.cycle_starts[1]
        with torch.no_grad():
            layers[source_slot].mlp.gate.e_score_correction_bias.fill_(2.0)

        shared = GlmLoopSharedSlots(layers, layout.alias_pairs)
        shared.snapshot_sources()
        shared.rebind()

        shared_bias = layers[source_slot].mlp.gate.e_score_correction_bias
        alias_mlp = layers[alias_slot].mlp
        self.assertIs(alias_mlp.topk.topk_config.correction_bias, shared_bias)
        self.assertEqual(
            alias_mlp.correction_bias.data_ptr(), shared_bias.data.data_ptr()
        )

    def test_rebind_mirrors_what_the_postprocess_left_on_the_source(self):
        """A kernel backend may keep per-layer constants as plain module
        attributes (FlashInfer TRT-LLM's SwiGLU tensors); an alias the
        postprocess skips crashed on its first forward without them."""
        layout = make_layout()
        layers = nn.ModuleList(
            [_Block(slot) for slot in range(layout.effective_layers)]
        )
        for dst, src in layout.alias_pairs:
            alias_module_parameters(layers[dst], layers[src])
        shared = GlmLoopSharedSlots(layers, layout.alias_pairs)
        shared.snapshot_sources()
        source_slot, alias_slot = layout.first_cycle_start, layout.cycle_starts[1]
        _postprocess(layers[source_slot].experts)

        shared.rebind()

        source, alias = layers[source_slot].experts, layers[alias_slot].experts
        self.assertIs(alias._kernel_alpha, source._kernel_alpha)
        self.assertEqual(alias.quant_method.weight_block_size, [128, 128])
        self.assertIsNot(alias.dispatcher, source.dispatcher)
        self.assertEqual(alias.dispatcher.quant_config, source.dispatcher.quant_config)
        # Construction-time identity is not something the postprocess touched.
        self.assertEqual(alias.layer_id, alias_slot)


class _LoopModel(GlmLoopModel):
    def __init__(self, start_layer, end_layer):
        nn.Module.__init__(self)
        self.start_layer, self.end_layer = start_layer, end_layer


def _wire_loop(model):
    """What GlmLoopModel.__init__ installs after the layers are built."""
    layout = model.loop_layout
    model.loop_stage = resolve_glm_loop_stage(
        layout, start=model.start_layer, end=model.end_layer
    )
    model.loop_state = GlmLoopState(
        layout, first_later_slot=model.loop_stage.first_later_slot
    )
    model.loop_handoff = LoopHandoff(
        layout=layout,
        stage=model.loop_stage,
        topk_anchors=cycle0_topk_anchors(model.config, layout),
    )
    model.loop_damp_gates = model._build_damp_gates(model.config)
    model._configure_loop_slots()


class _LoopLayer(GlmLoopDecoderLayer):
    def __init__(self, slot):
        nn.Module.__init__(self)
        self.layer_id = slot
        self.self_attn = _Attention()
        self.self_attn.loop_force_mla = False
        self.self_attn.attn_mqa = nn.Module()
        self.self_attn.attn_mqa.loop_force_mla = False


class TestLoopDampBlend(CustomTestCase):
    def _wired_model(self, cycles=CYCLES, indexer_types=None):
        config = make_config(cycles, indexer_types)
        layout = resolve_glm_loop_layout(config)
        model = _LoopModel(0, layout.effective_layers)
        model.config = config
        model.loop_layout = layout
        model.layers = nn.ModuleList(
            _LoopLayer(slot) for slot in range(model.end_layer)
        )
        _wire_loop(model)
        return model

    def test_pipeline_middle_stage_commits_the_cycle_before_the_coda(self):
        from sglang.srt.model_executor.forward_batch_info import PPProxyTensors

        model = self._wired_model()
        model.start_layer = model.loop_layout.first_cycle_start
        model.end_layer = model.loop_layout.first_coda_slot
        model.pp_group = SimpleNamespace(is_last_rank=False)
        hidden = torch.tensor([[4.0, 5.0]])
        residual = torch.tensor([[2.0, 3.0]])
        cycle_input = torch.tensor([[1.0, 2.0]])
        beta = torch.tensor([[0.25]])
        indices = torch.tensor([[1, 0]], dtype=torch.int32)
        model.loop_state.cycle_input, model.loop_state.beta = cycle_input, beta
        proxy = PPProxyTensors(
            dict(hidden_states=hidden, residual=residual, topk_indices=indices)
        )
        with patch.object(Glm5NextModel, "forward", return_value=proxy):
            output = model.forward(None, None, None)
        torch.testing.assert_close(
            output["hidden_states"],
            blend_cycle_output(hidden + residual, cycle_input, beta),
        )
        self.assertNotIn("residual", output.tensors)
        self.assertIs(output["topk_indices"], indices)
        self.assertIsNone(model.loop_state.cycle_input)

        model.start_layer = model.loop_layout.first_coda_slot
        model._configure_loop_slots()
        self.assertFalse(model.layers[model.start_layer].loop_region_entry)
        batch = SimpleNamespace(residual_stream=None)
        self.assertIs(
            model.receive_pipeline_input(output, batch), output["hidden_states"]
        )
        self.assertIsNotNone(batch.residual_stream)

    def test_loop_stage_shards_every_token_field_once_before_the_parent_forward(self):
        """A producer may pad its rows (8 physical rows for 7 tokens), and the
        parent forward reads Top-K indices from the proxy it is given: the loop
        stage must hand it hidden states, residual and Top-K indices cut to the
        same query shard of the logical rows."""
        from sglang.srt.model_executor.forward_batch_info import PPProxyTensors

        model = self._wired_model()
        model.start_layer = model.loop_layout.first_cycle_start
        model.end_layer = model.loop_layout.first_coda_slot
        model.pp_group = SimpleNamespace(is_last_rank=False)
        rows = 7
        hidden = torch.arange(8 * 2, dtype=torch.float32).reshape(8, 2)
        indices = torch.arange(8 * 2, dtype=torch.int32).reshape(8, 2)
        proxy = PPProxyTensors(
            dict(hidden_states=hidden, residual=hidden + 1, topk_indices=indices)
        )
        model.loop_state.cycle_input = torch.zeros(1, 2)
        model.loop_state.beta = torch.tensor([[0.25]])
        strategy = SimpleNamespace(shard_hidden_states=lambda value, _: value[1::2])
        batch = SimpleNamespace(attn_cp_metadata=SimpleNamespace(total_seq_lens=rows))
        seen = {}

        def parent_forward(_, input_ids, positions, forward_batch, **kwargs):
            seen.update(kwargs["pp_proxy_tensors"].tensors)
            return PPProxyTensors(dict(hidden_states=hidden, topk_indices=indices))

        with (
            patch.object(Glm5NextModel, "forward", parent_forward),
            patch("sglang.srt.models.glm_loop.is_cp_active", return_value=True),
            patch("sglang.srt.models.glm_loop.get_cp_strategy", return_value=strategy),
            patch("sglang.srt.models.glm_loop._gather_query_rows"),
        ):
            model.forward(None, None, batch, pp_proxy_tensors=proxy)
        for name, full in (
            ("hidden_states", hidden),
            ("residual", hidden + 1),
            ("topk_indices", indices),
        ):
            torch.testing.assert_close(seen[name], full[:rows][1::2])

    def test_inactive_cp_normalizes_producer_padding_for_first_layer(self):
        """Short prefills below threshold, CP1 and decode must trim producer
        padding across hidden_states, residual and topk_indices without mutating
        the caller's proxy dictionary."""
        from sglang.srt.layers.cp.base import ContextParallelStrategy
        from sglang.srt.layers.layer_boundary.stage import StageBoundary
        from sglang.srt.model_executor.forward_batch_info import PPProxyTensors
        from sglang.srt.models import glm5_next as gn
        from sglang.srt.models import glm_loop as gl

        class _Boundary:
            declaration = SimpleNamespace(
                previous=SimpleNamespace(
                    update=SimpleNamespace(applied_at_exit=False),
                    writes_at_handoff=False,
                )
            )
            from_pp = StageBoundary.from_pp

        class _ObserverLayer(nn.Module):
            def __init__(self, seen):
                super().__init__()
                self.seen = seen
                self.attn_boundary = _Boundary()

            def forward(self, pos, hidden, b, *args, prev_topk_indices=None, **kwargs):
                self.seen["hidden"] = hidden[:, 0].tolist()
                self.seen["positions"] = pos.tolist()
                self.seen["residual"] = (
                    None
                    if b.residual_stream.residual is None
                    else b.residual_stream.residual[:, 0].tolist()
                )
                self.seen["topk"] = (
                    None
                    if prev_topk_indices is None
                    else prev_topk_indices[:, 0].tolist()
                )
                return hidden, prev_topk_indices

        cases = (
            (ForwardMode.EXTEND, 4, 8),
            (ForwardMode.EXTEND, 2, 8),
            (ForwardMode.EXTEND, 1, 0),
            (ForwardMode.DECODE, 2, 0),
            (ForwardMode.DECODE, 4, 8),
        )
        for mode, cp, threshold in cases:
            for has_topk in (False, True):
                for has_residual in (True, False):
                    with self.subTest(
                        mode=mode.name,
                        cp=cp,
                        threshold=threshold,
                        has_topk=has_topk,
                        has_residual=has_residual,
                    ):
                        strategy = InterleaveCPStrategy(cp, min_tokens=threshold)
                        batch = SimpleNamespace(
                            attn_cp_metadata=None,
                            forward_mode=mode,
                            input_ids=torch.arange(7),
                            extend_seq_lens_cpu=[7] if mode.is_extend() else None,
                            global_num_token_non_padded_cpu=7,
                            can_run_tbo=False,
                            residual_stream=None,
                        )
                        self.assertFalse(strategy.can_apply(7, batch))
                        tensors = {"hidden_states": torch.arange(8.0).reshape(8, 1)}
                        if has_residual:
                            tensors["residual"] = torch.arange(10.0, 18.0).reshape(8, 1)
                        if has_topk:
                            tensors["topk_indices"] = torch.arange(
                                8, dtype=torch.int32
                            ).reshape(8, 1)
                        proxy = PPProxyTensors(tensors)
                        original = proxy.tensors.copy()

                        model = _LoopModel(1, 2)
                        model.loop_layout = SimpleNamespace(first_coda_slot=4)
                        model.loop_stage = SimpleNamespace(
                            receives_cycle=False, sends_cycle=False
                        )
                        model.loop_state = SimpleNamespace(reset=lambda: None)
                        model.pp_group = SimpleNamespace(
                            is_first_rank=False, is_last_rank=False
                        )
                        model.dflash_capture = False
                        model.layers_to_capture = []
                        model.config = SimpleNamespace()
                        seen = {}
                        model.layers = nn.ModuleList(
                            [nn.Identity(), _ObserverLayer(seen)]
                        )
                        if not has_residual:
                            model.layers[1].attn_boundary.declaration = SimpleNamespace(
                                previous=SimpleNamespace(
                                    update=SimpleNamespace(applied_at_exit=True),
                                    writes_at_handoff=False,
                                )
                            )

                        with (
                            patch.object(gl, "is_cp_active", return_value=False),
                            patch.object(gl, "get_cp_strategy", return_value=strategy),
                            patch.object(
                                ContextParallelStrategy,
                                "cp_rank",
                                new=property(lambda _: 1 if cp > 1 else 0),
                            ),
                            patch.object(gn, "BumpAllocator", return_value=None),
                            patch.object(
                                gn, "check_cuda_graph_backend", return_value=True
                            ),
                            patch.object(gn, "is_deepseek_dsa", return_value=True),
                            patch.object(
                                gn, "dsa_layer_skips_topk", return_value=has_topk
                            ),
                        ):
                            result = model.forward(
                                None, torch.arange(7), batch, pp_proxy_tensors=proxy
                            )

                        self.assertEqual(seen["hidden"], list(range(7)))
                        self.assertEqual(seen["positions"], list(range(7)))
                        self.assertEqual(
                            seen["residual"],
                            list(range(10, 17)) if has_residual else list(range(7)),
                        )
                        self.assertEqual(
                            seen["topk"], list(range(7)) if has_topk else None
                        )
                        self.assertEqual(len(result["hidden_states"]), 7)
                        self.assertTrue(
                            all(proxy.tensors[k] is v for k, v in original.items())
                        )

    def test_unsharded_handoff_trims_dirty_producer_padding_and_repads_to_receiver(
        self,
    ):
        """A receiver with EP/TP padding needs clean receiver-sized rows across
        both loop and coda boundaries, replacing any dirty producer tail."""
        from sglang.srt.model_executor.forward_batch_info import PPProxyTensors

        model = self._wired_model()
        model.start_layer = model.loop_layout.first_coda_slot
        model.end_layer = model.loop_layout.effective_layers
        model.pp_group = SimpleNamespace(is_first_rank=False, is_last_rank=True)

        # Direct coda receive_pipeline_input pads 7 logical rows to 8 positions.
        direct_batch = SimpleNamespace(residual_stream=None, positions=torch.arange(8))
        direct_proxy = PPProxyTensors(
            {"hidden_states": torch.arange(1.0, 8.0).reshape(7, 1)}
        )
        coda_hidden = model.receive_pipeline_input(direct_proxy, direct_batch)
        torch.testing.assert_close(
            coda_hidden[:, 0], torch.tensor([1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 0.0])
        )
        self.assertEqual(len(direct_proxy["hidden_states"]), 7)

        # Full forward normalization across differing/equal receiver padding,
        # MRoPE 2D positions, optional None fields and passthrough metadata.
        cases = (
            ("coda_pad_7_to_8", 7, 7, torch.arange(8)),
            ("mrope_pad_7_to_8", 7, 7, torch.zeros((3, 8), dtype=torch.int64)),
            ("equal_pad_cleans_dirty_tail", 8, 7, torch.arange(8)),
            ("wider_receiver_6_to_8", 6, 5, torch.arange(8)),
            ("narrower_receiver_10_to_8", 10, 7, torch.arange(8)),
        )
        for label, incoming_rows, logical_rows, positions in cases:
            with self.subTest(case=label):
                target_rows = positions.shape[-1]
                hidden = torch.full((incoming_rows, 2), 99.0)
                hidden[:logical_rows] = torch.arange(
                    1, logical_rows * 2 + 1, dtype=torch.float32
                ).reshape(logical_rows, 2)
                topk = torch.full((incoming_rows, 2), 77, dtype=torch.int32)
                topk[:logical_rows] = torch.arange(
                    logical_rows * 2, dtype=torch.int32
                ).reshape(logical_rows, 2)
                extra = torch.tensor([42.0])
                proxy = PPProxyTensors(
                    {
                        "hidden_states": hidden,
                        "residual": None,
                        "topk_indices": topk,
                        "metadata": extra,
                    }
                )
                original = proxy.tensors.copy()
                seen = {}

                def parent_forward(_, input_ids, pos, forward_batch, **kwargs):
                    seen.update(kwargs["pp_proxy_tensors"].tensors)
                    return kwargs["pp_proxy_tensors"]["hidden_states"]

                batch = SimpleNamespace(
                    _original_num_tokens=logical_rows,
                    residual_stream=None,
                )
                with (
                    patch.object(Glm5NextModel, "forward", parent_forward),
                    patch(
                        "sglang.srt.models.glm_loop.is_cp_active", return_value=False
                    ),
                ):
                    model.forward(None, positions, batch, pp_proxy_tensors=proxy)

                self.assertEqual(seen["hidden_states"].shape, (target_rows, 2))
                torch.testing.assert_close(
                    seen["hidden_states"][:logical_rows], hidden[:logical_rows]
                )
                torch.testing.assert_close(
                    seen["hidden_states"][logical_rows:],
                    torch.zeros((target_rows - logical_rows, 2)),
                )
                self.assertIsNone(seen["residual"])
                self.assertEqual(seen["topk_indices"].shape, (target_rows, 2))
                torch.testing.assert_close(
                    seen["topk_indices"][:logical_rows], topk[:logical_rows]
                )
                torch.testing.assert_close(
                    seen["topk_indices"][logical_rows:],
                    torch.full((target_rows - logical_rows, 2), -1, dtype=torch.int32),
                )
                self.assertIs(seen["metadata"], extra)
                self.assertTrue(all(proxy.tensors[k] is v for k, v in original.items()))

    def test_cp_sharding_handles_explicit_none_and_rejects_short_proxy(self):
        """An explicit None optional field passes through without TypeError,
        while a proxy shorter than total_seq_lens fails fast."""
        from sglang.srt.layers.cp.base import ContextParallelStrategy
        from sglang.srt.model_executor.forward_batch_info import PPProxyTensors
        from sglang.srt.models import glm_loop as gl

        strategy = InterleaveCPStrategy(2)
        batch = SimpleNamespace(attn_cp_metadata=strategy.build_metadata(7, [7]))
        proxy = PPProxyTensors(
            {
                "hidden_states": torch.arange(8.0).reshape(8, 1),
                "residual": None,
                "extra": torch.arange(8),
            }
        )
        with (
            patch.object(gl, "get_cp_strategy", return_value=strategy),
            patch.object(ContextParallelStrategy, "cp_rank", new=property(lambda _: 1)),
        ):
            sharded = gl._shard_query_rows(proxy, batch)
            self.assertIsNot(sharded, proxy)
            self.assertEqual(sharded["hidden_states"][:, 0].tolist(), [1.0, 3.0, 5.0])
            self.assertIsNone(sharded["residual"])
            self.assertIs(sharded["extra"], proxy["extra"])

            short_proxy = PPProxyTensors(
                {"hidden_states": torch.arange(5.0).reshape(5, 1)}
            )
            with self.assertRaises(ValueError):
                gl._shard_query_rows(short_proxy, batch)

    def test_draft_loader_classes_define_builds_visual(self):
        """The target loader reads builds_visual, and a NextN draft reaches it
        without running the target's constructor."""
        self.assertTrue(GlmLoopForConditionalGenerationNextN.builds_visual)

    def test_index_share_forces_mla_on_every_slot(self):
        """For prompts inside the Top-K width a slot may take the dense MHA
        path, which selects no Top-K: a loop opening on an IndexShare slot
        attended a missing Top-K, and prelude/coda slots left the reference's
        kernels, so short-prefill hidden states no longer matched it."""
        # Physical layer 3 opens the loop and shares the Top-K of layers 1-2.
        indexer_types = ["full", "full", "shared", "shared"] + ["full"] * 5
        model = self._wired_model(indexer_types=indexer_types)
        for layer in model.layers:
            self.assertTrue(layer.self_attn.loop_force_mla)
            self.assertTrue(layer.self_attn.attn_mqa.loop_force_mla)

        # Without IndexShare only the loop slots need MLA.
        full = self._wired_model(indexer_types=["full"] * PHYSICAL)
        forced = [layer.self_attn.loop_force_mla for layer in full.layers]
        start, coda = (
            full.loop_layout.first_cycle_start,
            full.loop_layout.first_coda_slot,
        )
        self.assertFalse(any(forced[:start]))
        self.assertTrue(all(forced[start:coda]))
        self.assertFalse(any(forced[coda:]))

    def test_slot_wiring_preserves_checkpoint_gate_names(self):
        """Registering the same gates on layers hides their loader names."""
        model = self._wired_model()

        parameters = dict(model.named_parameters())
        for cycle, gate in enumerate(model.loop_damp_gates):
            self.assertIs(parameters[f"loop_damp_gates.{cycle}.weight"], gate.weight)
            self.assertIs(parameters[f"loop_damp_gates.{cycle}.bias"], gate.bias)
        self.assertFalse(any(".loop_damp_gates." in name for name in parameters))

    def test_blend_interpolates_towards_the_cycle_output(self):
        """x_{k+1} = x_k + beta * (z_k - x_k), per token."""
        cycle_input = torch.tensor([[1.0, 1.0], [2.0, 2.0]])
        cycle_output = torch.tensor([[3.0, 3.0], [6.0, 6.0]])
        beta = torch.tensor([[0.5], [0.25]])

        blended = blend_cycle_output(cycle_output, cycle_input, beta)
        torch.testing.assert_close(blended, torch.tensor([[2.0, 2.0], [3.0, 3.0]]))
        # The endpoints are the two sides of the interpolation.
        torch.testing.assert_close(
            blend_cycle_output(cycle_output, cycle_input, torch.zeros(2, 1)),
            cycle_input,
        )
        torch.testing.assert_close(
            blend_cycle_output(cycle_output, cycle_input, torch.ones(2, 1)),
            cycle_output,
        )

    def test_blend_requires_the_saved_region_state(self):
        with self.assertRaises(RuntimeError):
            blend_cycle_output(torch.zeros(1, 2), None, torch.ones(1, 1))

    def test_damp_beta_normalizes_the_gate_input(self):
        """The gate reads a parameter-free RMSNorm of the cycle input, so a
        rescaled input gives the same beta."""
        gate = nn.Linear(4, 1, bias=True)
        with torch.no_grad():
            gate.weight.copy_(torch.tensor([[1.0, -1.0, 0.5, 0.0]]))
            gate.bias.fill_(0.25)
        cycle_input = torch.tensor([[1.0, 2.0, 3.0, 4.0], [0.5, 0.0, -1.0, 2.0]])

        beta = damp_beta(gate, cycle_input)
        self.assertEqual(beta.shape, (2, 1))
        self.assertTrue(((beta > 0) & (beta < 1)).all())
        torch.testing.assert_close(beta, damp_beta(gate, cycle_input * 10.0))

        expected = torch.sigmoid(gate(torch.nn.functional.rms_norm(cycle_input, (4,))))
        torch.testing.assert_close(beta, expected)


class _ToyKV:
    """The KV layers one stage keeps, behind the router's ``layer(slot).key()``."""

    def __init__(self, slots, num_token_slots):
        self.rows = {slot: torch.zeros(num_token_slots, 1, 4) for slot in slots}

    def layer(self, slot):
        return SimpleNamespace(key=lambda: self.rows[slot])


class _ToyPipelineLayer(_LoopLayer):
    """Reads and writes what a real slot does: its physical layer's weight, its
    own KV rows, cycle 0's KV for a later cycle, and the Top-K it is handed."""

    def __init__(self, slot, *, physical, selects_topk):
        super().__init__(slot)
        self.weight = 0.3 + 0.1 * physical
        self.selects_topk = selects_topk

    def attend(self, hidden, batch, topk):
        rows = batch.kv.rows
        rows[self.layer_id][batch.out_cache_loc] = hidden[:, None, :4] * self.weight
        bank_slot = self.layer_id
        if self.loop_slot.is_later_cycle:
            bank_slot = self.self_attn.attn_mqa.loop_prefix_layer_id
        elif self.selects_topk:
            # Offset by slot, so that no two selecting layers pick alike.
            topk = (hidden.argsort(dim=-1)[:, :2] + self.layer_id) % hidden.shape[1]
            topk = topk.to(torch.int32)
        bank = rows[bank_slot][: int(batch.out_cache_loc[-1]) + 1].mean(dim=(0, 1))
        picked = hidden.gather(1, topk.long()).sum(dim=-1, keepdim=True)
        # Small steps keep tanh far from saturation, where it would hide an error.
        step = torch.tanh(0.1 * (hidden * self.weight + bank.sum() + picked))
        return hidden + step, topk


def _toy_layer_forward(layer, _, hidden, batch, *args, prev_topk_indices, **kwargs):
    hidden, topk = layer.attend(hidden, batch, prev_topk_indices)
    # The toy stream is always complete: no residual is left to add.
    residual_batch.start(batch)
    return hidden, topk


def _toy_model_forward(model, _, positions, batch, *, input_embeds, pp_proxy_tensors):
    """The base model's stage loop and its half of the hand-off."""
    residual_batch.start(batch)
    hidden, topk = input_embeds, None
    if pp_proxy_tensors is not None:
        hidden = pp_proxy_tensors["hidden_states"]
        topk = pp_proxy_tensors.tensors.get("topk_indices")
    for slot in range(model.start_layer, model.end_layer):
        hidden, topk = model.layers[slot](
            positions, hidden, batch, prev_topk_indices=topk
        )
    if model.pp_group.is_last_rank:
        return hidden
    proxy = PPProxyTensors({"hidden_states": hidden})
    if dsa_layer_skips_topk(model.config, model.end_layer):
        proxy.tensors["topk_indices"] = topk
    return proxy


@contextmanager
def _toy_pipeline_patches():
    with (
        patch.object(Glm5NextModel, "forward", _toy_model_forward),
        patch.object(Glm5NextDecoderLayer, "forward", _toy_layer_forward),
        patch(
            "sglang.srt.models.glm_loop.get_parallel",
            lambda: SimpleNamespace(attn_dp_size=1),
        ),
        patch("sglang.srt.models.glm_loop.is_cp_active", return_value=False),
    ):
        yield


class TestLoopPipelineCuts(CustomTestCase):
    # The loop opens on the prelude's Top-K and one group ends mid-loop.
    INDEXER_TYPES = ["full", "shared", "full", "shared", "full", "shared", "full"]
    INDEXER_TYPES += ["full", "shared"]
    CHUNKS = (torch.arange(0, 5), torch.arange(5, 8))

    def _stage(self, config, start, end):
        layout = resolve_glm_loop_layout(config)
        model = _LoopModel(start, end)
        model.config, model.loop_layout = config, layout
        model.pp_group = SimpleNamespace(is_last_rank=end == layout.effective_layers)
        model.layers = nn.ModuleList(
            _ToyPipelineLayer(
                slot,
                physical=layout.effective_to_physical[slot],
                selects_topk=not dsa_layer_skips_topk(config, slot),
            )
            if start <= slot < end
            else nn.Identity()
            for slot in range(layout.effective_layers)
        )
        _wire_loop(model)
        for cycle, gate in enumerate(model.loop_damp_gates):
            nn.init.constant_(gate.weight, 0.2 + 0.3 * cycle)
            nn.init.constant_(gate.bias, 0.1)
        return model

    def _run(self, config, cuts):
        """The last stage's output for two chunks of one prompt; each stage only
        has the KV layers and the tensors its own hand-off gave it."""
        bounds = (0, *cuts, resolve_glm_loop_layout(config).effective_layers)
        stages = [
            self._stage(config, start, end) for start, end in zip(bounds, bounds[1:])
        ]
        pools = [
            _ToyKV(
                (*range(m.start_layer, m.end_layer), *m.loop_stage.borrowed_prefix), 8
            )
            for m in stages
        ]
        generator = torch.Generator().manual_seed(0)
        outputs = []
        for loc in self.CHUNKS:
            embeds = torch.randn(len(loc), 8, generator=generator)
            proxy = None
            for model, kv in zip(stages, pools):
                batch = SimpleNamespace(
                    residual_stream=None,
                    forward_mode=ForwardMode.EXTEND,
                    out_cache_loc=loc,
                    kv=kv,
                )
                with patch("sglang.srt.models.glm_loop.get_kv_layers", lambda: kv):
                    out = model.forward(
                        None, loc, batch, input_embeds=embeds, pp_proxy_tensors=proxy
                    )
                if isinstance(out, PPProxyTensors):
                    proxy = PPProxyTensors(
                        {name: value.clone() for name, value in out.tensors.items()}
                    )
            outputs.append(out)
        return outputs

    def test_any_cut_computes_what_one_stage_computes(self):
        """A later cycle on another stage must see the cycle-0 KV of every
        chunk, the paired Top-K, and the open cycle's blend state; missing any
        of them still generates text, only a wrong one."""
        with torch.no_grad(), _toy_pipeline_patches():
            for cycles in (2, 3):
                config = make_config(cycles, list(self.INDEXER_TYPES))
                expand_glm_loop_config(config)
                slots = resolve_glm_loop_layout(config).effective_layers
                whole = self._run(config, cuts=())
                for cuts in itertools.combinations(range(1, slots), 2):
                    with self.subTest(cycles=cycles, cuts=cuts):
                        torch.testing.assert_close(
                            self._run(config, cuts), whole, rtol=0, atol=0
                        )

    def test_autotune_forward_runs_on_a_stage_inside_the_loop(self):
        """The kernel autotune builds only the generic hand-off; a stage that
        receives an open cycle dies at startup unless the loop fields it fills in
        have the layout a real hand-off has."""
        config = make_config(CYCLES, list(self.INDEXER_TYPES))
        expand_glm_loop_config(config)
        slots = resolve_glm_loop_layout(config).effective_layers
        loc = self.CHUNKS[0]
        with (
            torch.no_grad(),
            _toy_pipeline_patches(),
            patch(
                "sglang.srt.models.glm_loop.get_in_autotune_dummy_run",
                return_value=True,
            ),
        ):
            for start in range(1, slots):
                model = self._stage(config, start, slots)
                if not model.loop_stage.receives_cycle:
                    continue
                kv = _ToyKV(
                    (*range(start, slots), *model.loop_stage.borrowed_prefix), 8
                )
                batch = SimpleNamespace(
                    residual_stream=None,
                    forward_mode=ForwardMode.DECODE,
                    out_cache_loc=loc,
                    kv=kv,
                )
                proxy = PPProxyTensors({"hidden_states": torch.zeros(len(loc), 8)})
                with (
                    self.subTest(start=start),
                    patch("sglang.srt.models.glm_loop.get_kv_layers", lambda: kv),
                ):
                    out = model.forward(None, loc, batch, pp_proxy_tensors=proxy)
                    self.assertEqual(out.shape, (len(loc), 8))

    def test_each_stage_loads_every_layer_it_runs_once(self):
        """A stage that runs a layer only in a later cycle has no cycle-0 slot
        for the checkpoint's name; dropping that tensor leaves the layer on
        uninitialized weights."""
        layout = make_layout()
        cuts = (0, 5, 8, 10, layout.effective_layers)
        names = [
            f"model.language_model.layers.{physical}.{suffix}"
            for physical in range(layout.physical_layers)
            for suffix in ("mlp.gate.weight", "self_attn.indexer.wq_b.weight")
        ]
        for start, end in zip(cuts, cuts[1:]):
            stage = resolve_glm_loop_stage(layout, start=start, end=end)
            aliases = {slot for slot, _ in stage.alias_pairs}
            loaded = [
                stage_weight_name(name, layout=layout, stage=stage)
                for name, _ in iter_glm_loop_weights(
                    ((name, None) for name in names), layout
                )
            ]
            loaded = [name for name in loaded if name is not None]
            self.assertEqual(
                sorted(name for name in loaded if name.endswith("gate.weight")),
                sorted(
                    f"model.layers.{slot}.mlp.gate.weight"
                    for slot in range(start, end)
                    if slot not in aliases
                ),
            )
            for name in loaded:
                if "indexer" in name:
                    slot = int(name.split(".")[2])
                    self.assertFalse(
                        layout.is_loop_slot(slot) and layout.cycle_index(slot) > 0
                    )


class TestGlmLoopExpertLocation(CustomTestCase):
    def test_every_later_cycle_slot_shares_its_cycle_zero_placement(self):
        """Expert placement is per effective slot, but a later-cycle slot routes
        through its cycle-0 slot's expert weights; an unlisted pair would let a
        recorded placement send its tokens to the wrong experts."""
        config = make_config()
        expand_glm_loop_config(config)
        layout = resolve_glm_loop_layout(config)
        expert_config = (
            GlmLoopForConditionalGeneration.get_model_config_for_expert_location(config)
        )
        later_cycle_slots = [
            slot
            for slot in range(layout.first_cycle_start, layout.first_coda_slot)
            if layout.cycle_index(slot) > 0
        ]
        self.assertEqual(
            sorted(expert_config.shared_layers),
            [
                (slot, layout.first_cycle_start + layout.loop_offset(slot))
                for slot in later_cycle_slots
            ],
        )
        self.assertEqual(expert_config.num_layers, layout.effective_layers)


class TestGlmLoopWeightRemap(CustomTestCase):
    def setUp(self):
        self.layout = make_layout()

    def test_prefixes_and_regions(self):
        cases = {
            "model.language_model.embed_tokens.weight": "model.embed_tokens.weight",
            "model.visual.blocks.0.norm1.weight": "visual.blocks.0.norm1.weight",
            "lm_head.weight": "lm_head.weight",
            # prelude and cycle 0 keep their checkpoint ids
            "model.language_model.layers.0.input_layernorm.weight": "model.layers.0.input_layernorm.weight",
            "model.language_model.layers.3.mlp.gate.weight": "model.layers.3.mlp.gate.weight",
            # the coda shifts by (K-1) * L
            "model.language_model.layers.7.mlp.gate.weight": "model.layers.11.mlp.gate.weight",
            "model.language_model.layers.8.mlp.gate.weight": "model.layers.12.mlp.gate.weight",
            "loop_region_gate_1_0.weight": "model.loop_damp_gates.0.weight",
            "loop_region_gate_1_1.bias": "model.loop_damp_gates.1.bias",
        }
        for name, expected in cases.items():
            self.assertEqual(
                remap_glm_loop_weight_name(name, self.layout), expected, name
            )

    def test_mtp_layer_is_dropped_before_the_coda_shift(self):
        """A physical MTP id must not be read as a later-cycle slot.

        The draft lives at physical layer P+L+C, which is below the effective
        slot count; shifting it like a coda layer would land it on a cycle-1
        slot and silently overwrite shared weights.
        """
        mtp = f"model.language_model.layers.{self.layout.physical_layers}.enorm.weight"
        self.assertIsNone(remap_glm_loop_weight_name(mtp, self.layout))

        target = list(iter_glm_loop_weights([(mtp, None)], self.layout))
        self.assertEqual(target, [])

        draft = list(iter_glm_loop_nextn_weights([(mtp, None)], self.layout))
        self.assertEqual(
            draft,
            [(f"model.layers.{self.layout.effective_layers}.enorm.weight", None)],
        )

    def test_gate_names_are_validated(self):
        for name in (
            "loop_region_gate_2_0.weight",
            f"loop_region_gate_1_{CYCLES}.weight",
        ):
            with self.assertRaises(ValueError):
                remap_glm_loop_weight_name(name, self.layout)

    def test_damp_gate_completeness(self):
        complete = [
            "model.loop_damp_gates.0.weight",
            "model.loop_damp_gates.0.bias",
            "model.loop_damp_gates.1.weight",
            "model.loop_damp_gates.1.bias",
        ]
        self.assertEqual(glm_loop_damp_gate_cycles(complete), {0, 1})
        self.assertEqual(glm_loop_damp_gate_cycles([]), set())
        with self.assertRaises(ValueError):
            glm_loop_damp_gate_cycles(["model.loop_damp_gates.0.weight"])


class TestLoopState(CustomTestCase):
    def test_reset_drops_every_cycle_snapshot(self):
        """A snapshot that outlives its forward would pin KV-sized memory and
        be reused against the next batch's cache."""
        state = GlmLoopState(make_layout(), first_later_slot=None)
        state.cycle0_topk[2] = torch.zeros(3, 4)
        state.cycle_input = torch.zeros(3, 4)
        state.beta = torch.zeros(3, 1)
        state.current_bank.slots = torch.zeros(3, 128)
        state.current_bank.valid_rows = torch.ones(3, dtype=torch.bool)
        state.query_buffer.take(
            num_rows=3, num_heads=64, head_dim=576, dtype=torch.bfloat16, device="cpu"
        )

        state.reset()
        self.assertEqual(state.cycle0_topk, [None] * LOOP)
        self.assertIsNone(state.cycle_input)
        self.assertIsNone(state.beta)
        # The builder slot rebuilds the window in every forward; the reset
        # only stops the last batch's slots from staying pinned.
        self.assertIsNone(state.current_bank.slots)
        self.assertIsNone(state.current_bank.valid_rows)
        # So would the padded query, which carries the last slot's real heads.
        self.assertIsNone(state.query_buffer.query)


class TestLoopMxfp8Experts(CustomTestCase):
    def test_expert_parallel_experts_default_to_mxfp8(self):
        """Expert-parallel layouts, the ones validated, serve block-FP8 experts
        as MXFP8 by default; a plain-TP MoE keeps FP8, and an explicit setting
        always wins."""
        from sglang.srt.models import glm_loop

        for ep_size, expected in ((8, True), (4, True), (1, False)):
            for requested in (None, True, False):
                with (
                    self.subTest(ep_size=ep_size, requested=requested),
                    patch.object(
                        glm_loop,
                        "get_parallel",
                        lambda ep_size=ep_size: SimpleNamespace(moe_ep_size=ep_size),
                    ),
                ):
                    config = SimpleNamespace(block_fp8_moe_as_mxfp8=requested)
                    serve_block_fp8_experts_as_mxfp8(config)
                    self.assertIs(
                        config.block_fp8_moe_as_mxfp8,
                        expected if requested is None else requested,
                    )
                    # An unquantized checkpoint has no config to decide for.
                    serve_block_fp8_experts_as_mxfp8(None)


class TestLoopMixedPrecisionSlots(CustomTestCase):
    def test_each_slot_takes_its_physical_layers_quantization_once(self):
        """Every slot quantizes and is excluded like its physical layer, whether the
        ModelOpt per-layer map comes from config.json or hf_quant_config.json;
        the MTP layer's entries reach no target slot."""
        layout = make_layout()
        algos = {p: "NVFP4" if p % 2 else "FP8_PB_WO" for p in range(PHYSICAL)}
        algos[PHYSICAL] = "MXFP8"
        quantized_layers = {
            f"model.language_model.layers.{p}.self_attn.o_proj": {
                "quant_algo": algo,
                "group_size": 16 if algo == "NVFP4" else 128,
            }
            for p, algo in algos.items()
        }
        loop_layer, first_coda = PRELUDE + 1, PRELUDE + LOOP
        ignore = [
            f"model.language_model.layers.{p}.mlp.shared_experts.down_proj"
            for p in (loop_layer, first_coda, PHYSICAL)
        ]
        whole_layers = (PRELUDE + 2, first_coda + 1, PHYSICAL)
        ignore += [f"model.language_model.layers.{p}" for p in whole_layers]
        flat = {
            "quant_algo": "MIXED_PRECISION",
            "kv_cache_quant_algo": None,
            "quantized_layers": quantized_layers,
        }
        sources = {
            "config.json": make_config(
                quantization_config=dict(
                    flat, quant_method="modelopt_mixed", ignore=ignore
                )
            ).quantization_config,
            "hf_quant_config.json": {
                "quantization": dict(flat, exclude_modules=ignore),
            },
        }
        slots = range(layout.effective_layers)
        for source, raw in sources.items():
            with self.subTest(source=source):
                quant_config = ModelOptMixedPrecisionConfig.from_config(
                    copy.deepcopy(raw)
                )
                quant_config.apply_weight_name_mapper(
                    GlmLoopForConditionalGeneration.hf_to_sglang_mapper
                )
                quant_config = expand_glm_loop_quantization(quant_config, layout)
                self.assertEqual(
                    [
                        quant_config.resolve_quant_algo(
                            f"model.layers.{slot}.self_attn.o_proj"
                        )
                        for slot in slots
                    ],
                    [algos[p] for p in layout.effective_to_physical],
                )
                self.assertEqual(
                    [
                        slot
                        for slot in slots
                        if quant_config.is_layer_excluded(
                            f"model.layers.{slot}.mlp.shared_experts.down_proj"
                        )
                    ],
                    [loop_layer, loop_layer + LOOP, first_coda + LOOP],
                )
                self.assertEqual(
                    [
                        slot
                        for slot in slots
                        if f"model.layers.{slot}" in quant_config.exclude_modules
                    ],
                    [PRELUDE + 2, PRELUDE + 2 + LOOP, first_coda + 1 + LOOP],
                )


class TestLoopPrefillGraphInputs(CustomTestCase):
    def test_breakable_prefill_graph_binds_the_cp_local_embeddings(self):
        """Under prefill CP a breakable prefill graph hands the model body
        CP-local embeddings beside CP-local positions, binding them by
        parameter name. A forward that hides the parameter behind ``*args``
        embeds the whole batch's input_ids instead, which the rotary
        embedding rejects against the shard's positions."""
        from sglang.srt.model_executor.runner.prefill_cuda_graph_runner import (
            _build_layer_model_forward_kwargs,
        )

        model = GlmLoopModel
        embeds = torch.zeros(2, 4)
        kwargs = _build_layer_model_forward_kwargs(
            model, SimpleNamespace(input_embeds=embeds), None
        )
        self.assertIs(kwargs["input_embeds"], embeds)


@patch("sglang.srt.layers.rotary_embedding.base._is_cpu", True)
def _mrope():
    return MRotaryEmbedding(
        head_size=64,
        rotary_dim=64,
        max_position_embeddings=256,
        base=1000000,
        is_neox_style=False,
        dtype=torch.bfloat16,
        mrope_section=[8, 12, 12],
        mrope_interleaved=True,
        mrope_interleaved_glm=True,
    )


class TestLoopPaddedQuery(CustomTestCase):
    """Which query paths may assemble into the shared head-padded buffer."""

    def _attention(self, **overrides):
        attention = SimpleNamespace(
            loop_query_buffer=PaddedQueryBuffer(),
            needs_unfused_mla_qkv=False,
            use_deep_gemm_bmm=False,
            w_kc=torch.zeros(1, dtype=torch.bfloat16),
            current_attention_backend="dsa",
            rotary_emb=_mrope(),
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            num_local_heads=8,
            attn_mqa=SimpleNamespace(tp_q_head_num=8),
            lora_backend=None,
            kv_b_proj=SimpleNamespace(lora_backend=None),
        )
        vars(attention).update(overrides)
        return attention

    def _take(self, attention, *, padded_heads=64, **kwargs):
        backend = SimpleNamespace(
            loop_padded_query_heads=lambda forward_batch, layer: padded_heads
        )
        with patch.multiple(
            forward_mla,
            get_attn_backend=lambda: backend,
            DeepseekSparseAttnBackend=type(backend),
            is_kv_b_lora_active=lambda module: False,
        ):
            return DeepseekMLAForwardMixin._loop_padded_query(
                attention,
                _ForwardBatch(),
                torch.zeros(3, 8, 192, dtype=torch.bfloat16),
                uses_other_query_path=kwargs.get("uses_other_query_path", False),
                llama_4_scaling=kwargs.get("llama_4_scaling"),
            )

    def test_the_serving_path_assembles_into_the_buffer(self):
        query = self._take(self._attention())
        self.assertEqual(tuple(query.shape), (3, 64, 576))
        self.assertEqual(query.count_nonzero().item(), 0)

    def test_every_other_query_path_keeps_its_own_layout(self):
        """Each of these writes or reads q_nope_out and q_pe its own way; taking
        the padded buffer would hand the kernel an unwritten query or drop the
        other path's work, so a new path must opt out here, not silently join."""
        excluded = {
            "another query path (q replicate, bmm fusion, born-fp8 q, CP)": dict(
                uses_other_query_path=True
            ),
            "llama 4 scaling, applied to q_nope_out and q_pe apart": dict(
                llama_4_scaling=torch.ones(1)
            ),
        }
        for reason, kwargs in excluded.items():
            with self.subTest(reason=reason):
                self.assertIsNone(self._take(self._attention(), **kwargs))

        attributes = {
            "custom QKV preparation must receive materialized queries": dict(
                needs_unfused_mla_qkv=True
            ),
            "DeepGEMM bmm writes its own masked layout": dict(use_deep_gemm_bmm=True),
            "an fp8 w_kc runs bmm_fp8, which cannot write in place": dict(
                w_kc=torch.zeros(1, dtype=torch.float8_e4m3fn)
            ),
            "1-D RoPE rotates q_pe in place, not into the buffer": dict(
                rotary_emb=None
            ),
        }
        for reason, overrides in attributes.items():
            with self.subTest(reason=reason):
                self.assertIsNone(self._take(self._attention(**overrides)))

        # The backend answers None for a kernel that reads the layer's own heads
        # (trtllm short of FlashMLA's fp8 decode, a KV index pool, DCP, the dense
        # MHA one-shot).
        self.assertIsNone(self._take(self._attention(), padded_heads=None))


def _build_slots(layout, state, index_topk=2048):
    """The schedule the model installs, without building real layers."""
    last_cycle = layout.cycles - 1
    slots = []
    for slot in range(layout.effective_layers):
        cycle = layout.cycle_index(slot) if layout.is_loop_slot(slot) else None
        slots.append(
            GlmLoopSlot(
                state,
                slot=slot,
                offset=layout.loop_offset(slot) if cycle is not None else 0,
                index_topk=index_topk,
                is_cycle0=cycle == 0,
                is_later_cycle=cycle is not None and cycle > 0,
                is_last_cycle=cycle == last_cycle,
            )
        )
    return slots


class _ForwardBatch:
    """Only what the schedule reads: whether the batch is idle."""

    def __init__(self, idle=False):
        self.forward_mode = SimpleNamespace(is_idle=lambda: idle)
        self.input_ids = torch.zeros(1, dtype=torch.int32)


# A slot that skips the indexer answers with the Top-K it was handed.
SHARED = object()


class TestLoopTopkSchedule(CustomTestCase):
    """Drive every slot in order, as the model's layer loop does."""

    def setUp(self):
        self.layout = make_layout()
        self.state = GlmLoopState(self.layout, first_later_slot=None)
        self.slots = _build_slots(self.layout, self.state)
        self.batch = _ForwardBatch()

    def _run(self, indexer_topk):
        """Return each slot's attended Top-K.

        ``indexer_topk[slot]`` is what that slot's attention produced: a fresh
        tensor, ``SHARED`` for a layer that echoes what it was handed, or
        ``None`` for one that produced no Top-K at all.
        """
        attended = []
        chain = None
        for slot, schedule in enumerate(self.slots):
            incoming = schedule.before(chain)
            attended.append(incoming)
            produced = indexer_topk[slot]
            if produced is SHARED:
                produced = incoming
            chain = schedule.after(produced, self.batch)
        return attended

    def test_attention_output_preserves_paired_topk(self):
        """Cycle-0 indices must reach their paired slot independently of the next layer."""
        values = torch.tensor([[2.0, -1.0]])
        indices = torch.tensor([[4, 1]], dtype=torch.int64)
        cases = [
            (True, None, "indices"),
            (True, False, "indices"),
            (True, True, "indices"),
            (False, None, "tensor"),
            (False, False, "no_indices"),
            (False, True, "indices"),
        ]
        for loop_return_topk, next_skip_topk, expected in cases:
            with self.subTest(loop=loop_return_topk, next_skip=next_skip_topk):
                module = SimpleNamespace(
                    o_proj=lambda x: (x * 2, None),
                    loop_return_topk=loop_return_topk,
                    next_skip_topk=next_skip_topk,
                )
                result = forward_mla._finish_absorb_output(
                    module, values, None, indices
                )
                if expected == "tensor":
                    self.assertIsInstance(result, torch.Tensor)
                    torch.testing.assert_close(result, values * 2)
                else:
                    self.assertIsInstance(result, tuple)
                    torch.testing.assert_close(result[0], values * 2)
                    self.assertIs(result[1], indices if expected == "indices" else None)

    def test_each_later_cycle_attends_its_paired_cycle_zero_topk(self):
        anchors = {slot: torch.tensor([[slot]]) for slot in range(len(self.slots))}
        attended = self._run([anchors[slot] for slot in range(len(self.slots))])

        for later_slot, cycle0_slot in self.layout.alias_pairs:
            torch.testing.assert_close(
                attended[later_slot], anchors[cycle0_slot], check_stride=False
            )

    def test_index_share_anchor_is_held_by_reference(self):
        """Every slot of an anchor group, in both cycles, reads the indexer's
        own tensor; no copy of an index_topk-wide tensor is made."""
        # Only the first loop slot runs the indexer; the rest of cycle 0 share.
        produced = [SHARED] * len(self.slots)
        anchor = torch.tensor([[7, 8]])
        produced[self.layout.first_cycle_start] = anchor

        attended = self._run(produced)

        kept = anchor.clone()
        for offset in range(1, self.layout.loop_layers):
            self.assertIs(attended[self.layout.first_cycle_start + offset], anchor)
        for later_slot, _ in self.layout.alias_pairs:
            self.assertIs(attended[later_slot], anchor)
        self.assertTrue(torch.equal(anchor, kept))

    def test_snapshots_are_released_after_the_last_cycle(self):
        """Holding them would pin one index_topk-wide tensor per loop layer
        for the rest of the forward."""
        self._run([torch.tensor([[slot]]) for slot in range(len(self.slots))])
        self.assertEqual(self.state.cycle0_topk, [None] * self.layout.loop_layers)

    def test_prelude_and_coda_keep_the_adjacent_chain(self):
        produced = [SHARED] * len(self.slots)
        prelude_anchor = torch.tensor([[1]])
        coda_anchor = torch.tensor([[2]])
        produced[0] = prelude_anchor
        produced[self.layout.first_coda_slot] = coda_anchor
        produced[self.layout.first_cycle_start] = torch.tensor([[3]])

        attended = self._run(produced)

        for slot in range(1, self.layout.first_cycle_start):
            self.assertIs(attended[slot], prelude_anchor)
        for slot in range(self.layout.first_coda_slot + 1, len(self.slots)):
            self.assertIs(attended[slot], coda_anchor)

    def test_a_cycle_zero_slot_without_topk_is_an_error(self):
        """A missing Top-K means the slot took an MHA path, which cannot feed
        the paired cycle's two cache banks."""
        produced = [SHARED] * len(self.slots)
        produced[0] = torch.tensor([[0]])
        produced[self.layout.first_cycle_start] = None
        with self.assertRaises(RuntimeError):
            self._run(produced)

    def test_an_idle_rank_carries_an_empty_selection(self):
        """An idle DP rank runs every slot for the MoE collectives, so the
        paired cycles must still find a Top-K to reuse."""
        self.batch = _ForwardBatch(idle=True)
        attended = self._run([None] * len(self.slots))

        empty = attended[self.layout.cycle_starts[1]]
        self.assertEqual(empty.shape, (0, 2048))
        self.assertEqual(empty.dtype, torch.int32)


class TestLoopRopeFusion(CustomTestCase):
    def test_mrope_is_never_fused_into_the_trtllm_backend(self):
        """With an fp8 KV cache the trtllm path would fuse RoPE into its
        quantize kernel, which rotates by the 1-D positions (image tokens and
        the text after them carry 3-axis MRoPE positions) and rejects the
        MRoPE module's bf16 cos/sin cache, failing the server at startup."""
        rope = _mrope()
        attention = SimpleNamespace(rotary_emb=rope, current_attention_backend="dsa")
        self.assertFalse(
            DeepseekMLAForwardMixin._fuse_rope_for_trtllm_mla(
                attention, forward_batch=None
            )
        )


class TestLoopWindowSlots(CustomTestCase):
    def test_window_slot_write_carries_the_window_sub_pool_ids(self):
        """A later-cycle slot kept in the window sub-pool writes at that
        sub-pool's ids, which the hybrid SWA pool looks up by sub-pool name;
        every other slot writes at the batch's full ids."""
        full_to_window = torch.tensor([0, 7, 5, 9])
        backend = SimpleNamespace(
            runner_ids=None,
            kv_layers=SimpleNamespace(plays=lambda layer_id, kind: layer_id == 3),
            token_to_kv_pool=SimpleNamespace(
                WINDOW_SUB_POOL=SWAKVPool.WINDOW_SUB_POOL,
                translate_loc_from_full_to_swa=lambda loc: full_to_window[loc],
            ),
        )
        loc = KVWriteLoc(torch.tensor([2, 1, 3]), physical=True)

        self.assertIs(
            kv_write_loc(backend, layer=SimpleNamespace(layer_id=0), loc=loc), loc
        )
        write_loc = kv_write_loc(backend, layer=SimpleNamespace(layer_id=3), loc=loc)
        written, window_locs, _ = unwrap_write_loc(write_loc)
        self.assertTrue(write_loc.physical)
        self.assertIs(written, loc.loc)
        self.assertEqual(window_locs[SWAKVPool.WINDOW_SUB_POOL].tolist(), [5, 7, 9])

    def test_unified_window_write_takes_the_plans_ids(self):
        """On the unified arena the window sub-pool's write ids come from the
        iteration's plan, which the backend resolved once into this forward's
        metadata; a captured store must read those, not the pool's own table."""
        planned = {"window_128": torch.tensor([11, 12, 13])}
        backend = SimpleNamespace(
            runner_ids=SimpleNamespace(window_sub_pools=("window_128",)),
            forward_metadata=SimpleNamespace(window_locs=planned),
            kv_layers=SimpleNamespace(plays=lambda layer_id, kind: layer_id == 3),
            token_to_kv_pool=SimpleNamespace(),
        )
        loc = KVWriteLoc(torch.tensor([2, 1, 3]), physical=True)

        self.assertIs(
            kv_write_loc(backend, layer=SimpleNamespace(layer_id=0), loc=loc), loc
        )
        write_loc = kv_write_loc(backend, layer=SimpleNamespace(layer_id=3), loc=loc)
        _, window_locs, _ = unwrap_write_loc(write_loc)
        self.assertIs(window_locs["window_128"], planned["window_128"])

        backend.forward_metadata = SimpleNamespace(window_locs=None)
        with self.assertRaisesRegex(AssertionError, "no window write ids"):
            kv_write_loc(backend, layer=SimpleNamespace(layer_id=3), loc=loc)

    def test_window_is_causal_and_request_local(self):
        """Each query reads its own request's last `window` KV slots."""
        window = 4
        req_to_token = torch.tensor(
            [[10, 11, 12, 13, 14], [20, 21, 22, 23, 24]], dtype=torch.int32
        )
        positions = torch.tensor([0, 1, 2, 3], dtype=torch.int64)
        rows = torch.tensor([0, 0, 1, 1], dtype=torch.int64)

        slots = build_window_slots(
            req_to_token=req_to_token,
            rows=rows,
            positions=positions,
            valid_rows=torch.ones(4, dtype=torch.bool),
            offsets=window_offsets(window, torch.device("cpu"), leading_in_range=True),
        )

        self.assertEqual(slots.shape, (4, window))
        # The first column is the query's own slot and in-range slots lead the
        # row (the trtllm kernel reads only the leading entries); offsets
        # before the start of the sequence are masked with -1.
        expected = torch.tensor(
            [
                [10, -1, -1, -1],
                [11, 10, -1, -1],
                [22, 21, 20, -1],
                [23, 22, 21, 20],
            ],
            dtype=slots.dtype,
        )
        torch.testing.assert_close(slots, expected)

    def test_flashmla_window_ascends_like_the_reference(self):
        """FlashMLA accumulates its softmax in index order, so the window must
        reach it in the reference implementation's ascending order; reversing
        the row changed the later-cycle attention output in the last bits."""
        req_to_token = torch.tensor([[10, 11, 12, 13, 14]], dtype=torch.int32)
        slots = build_window_slots(
            req_to_token=req_to_token,
            rows=torch.zeros(3, dtype=torch.int64),
            positions=torch.tensor([0, 2, 4], dtype=torch.int64),
            valid_rows=torch.ones(3, dtype=torch.bool),
            offsets=window_offsets(3, torch.device("cpu"), leading_in_range=False),
        )
        torch.testing.assert_close(
            slots,
            torch.tensor([[-1, -1, 10], [10, 11, 12], [12, 13, 14]], dtype=slots.dtype),
        )

    def test_window_clamps_to_the_request_table(self):
        """A position past the table must not index out of bounds."""
        req_to_token = torch.tensor([[5, 6]], dtype=torch.int32)
        slots = build_window_slots(
            req_to_token=req_to_token,
            rows=torch.zeros(1, dtype=torch.int64),
            positions=torch.tensor([7], dtype=torch.int64),
            valid_rows=torch.ones(1, dtype=torch.bool),
            offsets=window_offsets(2, torch.device("cpu"), leading_in_range=True),
        )
        self.assertTrue((slots == -1).all())

    def test_padding_rows_read_slot_zero(self):
        """A graph or DP padding row must not gather another request's KV; its
        output is dropped after the merge."""
        req_to_token = torch.tensor([[10, 11], [20, 21]], dtype=torch.int32)
        slots = build_window_slots(
            req_to_token=req_to_token,
            rows=torch.tensor([1, 1], dtype=torch.int64),
            positions=torch.tensor([1, 1], dtype=torch.int64),
            valid_rows=torch.tensor([True, False]),
            offsets=window_offsets(2, torch.device("cpu"), leading_in_range=True),
        )
        torch.testing.assert_close(
            slots, torch.tensor([[21, 20], [0, 0]], dtype=slots.dtype)
        )

    def test_window_shape_mismatch_is_rejected(self):
        with self.assertRaises(ValueError):
            build_window_slots(
                req_to_token=torch.zeros((1, 4), dtype=torch.int32),
                rows=torch.zeros(2, dtype=torch.int64),
                positions=torch.zeros(1, dtype=torch.int64),
                valid_rows=torch.ones(1, dtype=torch.bool),
                offsets=window_offsets(2, torch.device("cpu"), leading_in_range=True),
            )

    def test_checkpoint_window_matches_the_kernel_granularity(self):
        """loop_swa_window is also the sparse kernel's index width, which must
        be a multiple of 2 * B_TOPK."""
        self.assertEqual(128 % SPARSE_TOPK_GRANULARITY, 0)
        self.assertEqual(2048 % SPARSE_TOPK_GRANULARITY, 0)

    def test_prefill_cp_window_covers_the_local_query_rows(self):
        """Under interleave prefill CP a rank's query holds every cp_size-th
        packed row while positions, request rows and cache locations stay
        global. Built from the global rows, the window is the first rows' and
        each later cycle attends another token's keys; each rank's window must
        be its interleaved share of the unsharded window, padding read slot 0."""
        lengths, prefixes = [5, 133, 3], [0, 2000, 7]
        rows = sum(([i] * n for i, n in enumerate(lengths)), [])
        positions = torch.tensor(
            sum((list(range(p, p + n)) for p, n in zip(prefixes, lengths)), [])
        )
        total = len(rows)
        batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            positions=positions,
            req_pool_indices=torch.arange(3),
            extend_seq_lens=torch.tensor(lengths),
            extend_seq_lens_cpu=lengths,
            out_cache_loc=torch.arange(1, total + 1),
            input_ids=torch.zeros(total, dtype=torch.int64),
            attn_cp_metadata=None,
        )
        backend = SimpleNamespace(
            runner_ids=None,
            req_to_token_pool=SimpleNamespace(
                req_to_token=torch.arange(3 * 2200).reshape(3, 2200) + 1
            ),
            loop_window_offsets=lambda window, leading_in_range: window_offsets(
                window, torch.device("cpu"), leading_in_range=leading_in_range
            ),
            kv_layers=SimpleNamespace(plays=lambda layer_id, role: False),
        )
        layer = SimpleNamespace(layer_id=1, loop_window=128, loop_current_bank=None)

        def window(num_rows):
            return _current_bank_window(
                backend,
                layer=layer,
                forward_batch=batch,
                num_rows=num_rows,
                dtype=torch.int32,
                leading_in_range=True,
            )

        full_slots, _, full_lengths = window(total)
        for cp_size in (2, 4, 8):
            strategy = InterleaveCPStrategy(cp_size)
            logical = [len(range(r, total, cp_size)) for r in range(cp_size)]
            # As pad_logical_token_to_physical aligns an interleave shard.
            padded = -(-max(logical) // cp_size) * cp_size
            batch.attn_cp_metadata = InterleaveContextParallelMetadata(
                per_rank_actual_token=[padded] * cp_size,
                per_rank_logical_token=logical,
                max_rank_len=[padded] * cp_size,
                total_seq_lens=total,
                bs=len(lengths),
            )
            for rank in range(cp_size):
                with (
                    patch.object(
                        InterleaveCPStrategy, "cp_rank", property(lambda self: rank)
                    ),
                    patch.object(dsa_loop, "is_cp_active", lambda fb: True),
                    patch.object(
                        dsa_loop,
                        "cp_shard_position_ids",
                        lambda values, fb: strategy.shard_position_ids(values, fb),
                    ),
                ):
                    slots, valid, lengths_out = window(padded)
                local = list(range(rank, total, cp_size))
                torch.testing.assert_close(slots[: len(local)], full_slots[local])
                torch.testing.assert_close(
                    lengths_out[: len(local)], full_lengths[local]
                )
                self.assertTrue(valid[: len(local)].all())
                self.assertFalse(valid[len(local) :].any())
                self.assertTrue((slots[len(local) :] == 0).all())
        batch.attn_cp_metadata = None


class TestLoopDraftWeights(CustomTestCase):
    def test_draft_loader_fuses_the_query_and_kv_down_projections(self):
        """The draft's fused q_a/kv_a projection is filled only when the shared
        GLM-5-Next loader runs with that fusion on. Without it the projection
        keeps uninitialized memory: target outputs stay correct, but the draft
        attention contributes nothing and MTP acceptance collapses."""
        config = make_config()
        layout = expand_glm_loop_config(config)

        class _Draft(GlmLoopForConditionalGenerationNextN):
            def __init__(self, config):
                nn.Module.__init__(self)
                self.config = config

        draft = _Draft(config)
        calls = []

        def shared_loader(model, weights, is_nextn=False):
            # The shared loader reads its fusion switch off the model instance.
            fused = getattr(model, "fuse_qkv_a_proj", False)
            calls.append((fused, [name for name, _ in weights], is_nextn))

        checkpoint = f"model.language_model.layers.{layout.physical_layers}.self_attn"
        with patch.object(
            Glm5NextForConditionalGeneration, "load_weights", shared_loader
        ):
            draft.load_weights(
                [
                    (f"{checkpoint}.q_a_proj.weight", None),
                    (f"{checkpoint}.kv_a_proj_with_mqa.weight", None),
                    ("model.language_model.layers.0.self_attn.q_a_proj.weight", None),
                ]
            )

        draft_layer = f"model.layers.{layout.effective_layers}.self_attn"
        self.assertEqual(
            calls,
            [
                (
                    True,
                    [
                        f"{draft_layer}.q_a_proj.weight",
                        f"{draft_layer}.kv_a_proj_with_mqa.weight",
                    ],
                    True,
                )
            ],
        )

    def test_draft_fused_projections_resolve_through_their_checkpoint_shards(self):
        """A MIXED_PRECISION checkpoint keys its quantization map by the q_a/kv_a
        and gate/up shards. A draft that resolves its fused projections as
        unquantized loads their FP8 bytes without the block scales: the server
        answers correctly while MTP acceptance collapses to one token."""
        config = make_config()
        mtp_layer = f"model.language_model.layers.{make_layout().physical_layers}"
        shards = (
            "self_attn.q_a_proj",
            "self_attn.kv_a_proj_with_mqa",
            "mlp.shared_experts.gate_proj",
            "mlp.shared_experts.up_proj",
        )
        quant_config = ModelOptMixedPrecisionConfig.from_config(
            {
                "quantization": {
                    "quant_algo": "MIXED_PRECISION",
                    "kv_cache_quant_algo": None,
                    "quantized_layers": {
                        f"{mtp_layer}.{shard}": {
                            "quant_algo": "FP8_PB_WO",
                            "group_size": 128,
                        }
                        for shard in shards
                    },
                },
                "packed_modules_mapping": (
                    GlmLoopForConditionalGenerationNextN.packed_modules_mapping
                ),
            }
        )
        quant_config.apply_weight_name_mapper(
            GlmLoopForConditionalGenerationNextN.get_hf_to_sglang_mapper(config)
        )
        self.assertEqual(
            [
                quant_config.resolve_quant_algo(f"model.decoder.{fused}")
                for fused in (
                    "self_attn.fused_qkv_a_proj_with_mqa",
                    "mlp.shared_experts.gate_up_proj",
                )
            ],
            ["FP8_PB_WO", "FP8_PB_WO"],
        )

    def test_draft_computes_on_the_reference_kernels(self):
        """The draft must compute like the reference: enorm/hnorm on RMSNorm (the
        JIT fused_eh_norm rounds some rows 1 ulp apart) and attention on MLA (the
        dense MHA one-shot runs a short prefill on other kernels). Either slip
        moves every draft hidden state. Other NextN drafts keep both fast paths."""
        built = []

        def model_nextn(config, quant_config, prefix="", *, fuse_eh_norm=True):
            attn = SimpleNamespace(
                loop_force_mla=False, attn_mqa=SimpleNamespace(loop_force_mla=False)
            )
            model = nn.Module()
            model.decoder = nn.Module()
            model.decoder.self_attn = attn
            built.append((fuse_eh_norm, attn))
            return model

        parallel = SimpleNamespace(pp_group=None, enable_dp_lm_head=False)
        with patch.multiple(
            deepseek_nextn,
            DeepseekModelNextN=model_nextn,
            ParallelLMHead=lambda *args, **kwargs: nn.Module(),
            LogitsProcessor=lambda *args, **kwargs: nn.Module(),
            get_parallel=lambda: parallel,
            get_num_fused_shared_experts=lambda: 0,
        ):
            GlmLoopForConditionalGenerationNextN(make_config())
            DeepseekV3ForCausalLMNextN(make_config())

        self.assertEqual(
            [
                (fused, attn.loop_force_mla, attn.attn_mqa.loop_force_mla)
                for fused, attn in built
            ],
            [(False, True, True), (True, False, False)],
        )


class _MlaModel(GlmLoopForConditionalGeneration):
    def __init__(self, quant_config):
        nn.Module.__init__(self)
        self._mla_weight_names = None
        self.quant_config = quant_config


class TestLoopMlaDerivationOrder(CustomTestCase):
    def test_mla_tensors_are_rederived_after_the_quantization_postprocess(self):
        """The loader requantizes block-FP8 kv_b_proj to DeepGEMM's UE8M0 scales
        after load_weights, which moves the weight by about one part in forty.
        MLA tensors derived only during loading therefore absorb a weight the
        attention no longer multiplies by, and the later-cycle slots then share
        that stale pair, so the derivation must run again before the slots are
        rebound."""
        model = _MlaModel(SimpleNamespace(get_name=lambda: "fp8"))
        order = []

        shared_slots = SimpleNamespace(rebind=lambda: order.append("rebind"))
        model.model = SimpleNamespace(shared_slots=shared_slots)

        def record_derivation(self, is_nextn=False, weight_names=None):
            order.append(("derive", tuple(weight_names or ())))

        with patch.object(
            Glm5NextForConditionalGeneration, "post_load_weights", record_derivation
        ):
            names = ["model.layers.0.self_attn.kv_b_proj.weight"]
            model.post_load_weights(weight_names=names)
            model.rebind_shared_parameters()

        self.assertEqual(
            order,
            [
                ("derive", tuple(names)),
                ("derive", tuple(names)),
                "rebind",
            ],
        )

    def test_an_unquantized_checkpoint_derives_once(self):
        """Without a quant config nothing requantizes kv_b_proj, so the extra
        derivation pass would be pure startup cost."""
        model = _MlaModel(None)
        order = []
        model.model = SimpleNamespace(
            shared_slots=SimpleNamespace(rebind=lambda: order.append("rebind"))
        )

        def record_derivation(self, is_nextn=False, weight_names=None):
            order.append("derive")

        with patch.object(
            Glm5NextForConditionalGeneration, "post_load_weights", record_derivation
        ):
            model.post_load_weights(weight_names=[])
            model.rebind_shared_parameters()

        self.assertEqual(order, ["derive", "rebind"])


class TestLoopHiSparsePrefixSlots(CustomTestCase):
    def test_later_cycle_reads_its_cycle_zero_slots_without_swapping_in(self):
        """The HiSparse coordinator rewrites one output buffer at every swap-in,
        so a later cycle must read the device slots its paired cycle-0 slot
        swapped in, not what a layer in between left there, and must not run
        a swap-in of its own over the cycle-0 buffer."""
        from sglang.srt.layers.attention.dsa_backend import DeepseekSparseAttnBackend

        output_buffer = torch.zeros(2, 4, dtype=torch.int32)
        swapped_in_layers = []

        def swap_in_selected_pages(req_pool_indices, seq_lens, topk, layer_id):
            swapped_in_layers.append(layer_id)
            output_buffer.fill_(layer_id)
            return output_buffer

        backend = SimpleNamespace()
        backend.hisparse_coordinator = SimpleNamespace(
            swap_in_selected_pages=swap_in_selected_pages
        )
        backend._hisparse_loop_prefix_layers = frozenset({4})
        backend._hisparse_loop_prefix_slots = {}

        def device_slots(layer_id, prefix_layer_id=None):
            return DeepseekSparseAttnBackend._hisparse_device_slots(
                backend,
                layer=SimpleNamespace(
                    layer_id=layer_id, loop_prefix_layer_id=prefix_layer_id
                ),
                req_pool_indices=None,
                seq_lens=None,
                topk_indices=None,
            )

        device_slots(4)
        device_slots(5)
        later_cycle_slots = device_slots(8, prefix_layer_id=4)

        self.assertTrue(torch.equal(later_cycle_slots, torch.full((2, 4), 4)))
        self.assertEqual(swapped_in_layers, [4, 5])


class TestInGraphStaticSwaWindowLocs(CustomTestCase):
    def test_in_graph_static_swa_translation_only_active_during_capture(self):
        from sglang.srt.layers.attention.dsa import dsa_loop
        from sglang.srt.layers.attention.dsa_backend import DeepseekSparseAttnBackend
        from sglang.srt.mem_cache.memory_pool import KVWriteLoc

        class _StaticPool:
            WINDOW_SUB_POOL = "window_128"

            def __init__(self):
                self.full_to_swa_index_mapping = torch.tensor([0, 11, 22, 33, 44])
                self.calls = 0

            def translate_loc_from_full_to_swa(self, kv_indices: torch.Tensor):
                self.calls += 1
                return self.full_to_swa_index_mapping[kv_indices]

        pool = _StaticPool()

        class _WindowBackend(DeepseekSparseAttnBackend):
            def __init__(self):
                self._is_multistep_draft = False
                self.runner_ids = None
                self.token_to_kv_pool = pool
                self.forward_metadata = SimpleNamespace(
                    window_locs=None, window_locs_src=None
                )

        backend = _WindowBackend()

        out_loc = torch.tensor([1, 3, 2, 4])
        fb = SimpleNamespace(out_cache_loc=out_loc)
        layer = SimpleNamespace(layer_id=8)
        fake_kv_layers = SimpleNamespace(plays=lambda layer_id, kind: True)

        # During CUDA graph capture, translate runs once in init_forward_metadata_in_graph
        # and every SWA layer reuses the graph-captured tensor.
        with (
            patch.object(DeepseekSparseAttnBackend, "kv_layers", new=fake_kv_layers),
            patch("torch.cuda.is_current_stream_capturing", return_value=True),
        ):
            backend.init_forward_metadata_in_graph(fb)
            self.assertEqual(pool.calls, 1)
            r1 = dsa_loop.kv_write_loc(backend, layer=layer, loc=KVWriteLoc(out_loc))
            r2 = dsa_loop.kv_write_loc(backend, layer=layer, loc=KVWriteLoc(out_loc))
            self.assertEqual(pool.calls, 1)
            self.assertTrue(
                torch.equal(
                    r1.window_locs["window_128"], torch.tensor([11, 33, 22, 44])
                )
            )
            self.assertIs(r1.window_locs["window_128"], r2.window_locs["window_128"])
            # Distinct tensor falls back to direct translation.
            other = torch.tensor([4, 2, 1, 3])
            r_other = dsa_loop.kv_write_loc(backend, layer=layer, loc=KVWriteLoc(other))
            self.assertEqual(pool.calls, 2)
            self.assertTrue(
                torch.equal(
                    r_other.window_locs["window_128"], torch.tensor([44, 22, 11, 33])
                )
            )

        # Outside capture (eager / post-capture), cached window_locs is never reused.
        with (
            patch.object(DeepseekSparseAttnBackend, "kv_layers", new=fake_kv_layers),
            patch("torch.cuda.is_current_stream_capturing", return_value=False),
        ):
            out_loc.copy_(torch.tensor([2, 4, 1, 3]))
            r_eager = dsa_loop.kv_write_loc(
                backend, layer=layer, loc=KVWriteLoc(out_loc)
            )
            self.assertEqual(pool.calls, 3)
            self.assertTrue(
                torch.equal(
                    r_eager.window_locs["window_128"], torch.tensor([22, 44, 11, 33])
                )
            )

        # Multistep draft backend never populates static SWA window_locs.
        backend._is_multistep_draft = True
        backend.forward_metadata = SimpleNamespace(
            window_locs=None, window_locs_src=None
        )
        with patch("torch.cuda.is_current_stream_capturing", return_value=True):
            backend.init_forward_metadata_in_graph(fb)
            self.assertIsNone(backend.forward_metadata.window_locs)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
