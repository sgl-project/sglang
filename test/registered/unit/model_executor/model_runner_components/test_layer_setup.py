"""Unit tests for model-runner layer discovery."""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from torch import nn

from sglang.srt.distributed.utils import get_pp_indices
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.model_executor.model_runner_components.layer_setup import (
    check_layer_types_hybrid_swa_split,
    compute_attention_and_moe_layers,
    resolve_layer_indices,
)
from sglang.srt.models.gemma4_causal import Gemma4ForCausalLM
from sglang.srt.models.gemma4_mm import Gemma4ForConditionalGeneration
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestComputeAttentionAndMoeLayers(CustomTestCase):
    def test_pipeline_placeholders_preserve_global_layer_ids(self):
        local_attention = SimpleNamespace()
        layer_model = SimpleNamespace(
            layers=[SimpleNamespace(), SimpleNamespace()]
            + [SimpleNamespace(self_attn=SimpleNamespace(attn=local_attention))]
        )

        attention_layers, _, _, _, mha_companion_layers = (
            compute_attention_and_moe_layers(layer_model)
        )

        self.assertEqual(attention_layers, [None, None, local_attention])
        self.assertEqual(mha_companion_layers, [None, None, None])

    def test_model_lists_its_attention_layers(self):
        attention = SimpleNamespace()
        # The attribute paths would find the decoy; the model's list wins.
        layers = [SimpleNamespace(self_attn=SimpleNamespace(attn=object())), object()]
        layer_model = SimpleNamespace(
            layers=layers, get_attention_layers=lambda: [attention, None]
        )

        attention_layers, *_ = compute_attention_and_moe_layers(layer_model)

        self.assertEqual(attention_layers, [attention, None])

        layer_model.get_attention_layers = lambda: [attention]
        with self.assertRaisesRegex(ValueError, "1 entries for 2 layers"):
            compute_attention_and_moe_layers(layer_model)


NUM_LAYERS = 36
GLOBAL_FULL_IDS = list(range(1, NUM_LAYERS, 2))
GLOBAL_SWA_IDS = list(range(0, NUM_LAYERS, 2))


def _hybrid_swa_model_config(*, architecture="Hybrid"):
    return SimpleNamespace(
        hf_config=SimpleNamespace(architectures=[architecture]),
        num_hidden_layers=NUM_LAYERS,
        num_attention_layers=NUM_LAYERS,
        num_nextn_predict_layers=None,
        is_hybrid_swa=True,
        full_attention_layer_ids=list(GLOBAL_FULL_IDS),
        swa_attention_layer_ids=list(GLOBAL_SWA_IDS),
    )


class TestResolveHybridSWALayerIds(CustomTestCase):
    def test_pipeline_stages_own_each_hybrid_layer_once(self):
        """Every hybrid layer belongs to exactly one pipeline stage."""
        for pp_size in (1, 8):
            with self.subTest(pp_size=pp_size), patch.dict(os.environ):
                os.environ.pop("SGLANG_PP_LAYER_PARTITION", None)
                full_ids = []
                swa_ids = []
                for rank in range(pp_size):
                    start, end = get_pp_indices(NUM_LAYERS, rank, pp_size)
                    model = SimpleNamespace(start_layer=start, end_layer=end)
                    layer_info = resolve_layer_indices(
                        model=model,
                        model_config=_hybrid_swa_model_config(),
                        is_draft_worker=False,
                    )
                    self.assertEqual(
                        sorted(
                            layer_info.full_attention_layer_ids
                            + layer_info.swa_attention_layer_ids
                        ),
                        list(range(start, end)),
                    )
                    full_ids.extend(layer_info.full_attention_layer_ids)
                    swa_ids.extend(layer_info.swa_attention_layer_ids)

                self.assertEqual(full_ids, GLOBAL_FULL_IDS)
                self.assertEqual(swa_ids, GLOBAL_SWA_IDS)

    def test_model_config_is_shared_and_never_modified(self):
        """Resolving one runner's view must not change the shared ModelConfig."""
        model_config = _hybrid_swa_model_config()
        for start, end in ((0, 4), (4, 9), (0, 1)):
            resolve_layer_indices(
                model=SimpleNamespace(start_layer=start, end_layer=end),
                model_config=model_config,
                is_draft_worker=False,
            )
            self.assertEqual(model_config.full_attention_layer_ids, GLOBAL_FULL_IDS)
            self.assertEqual(model_config.swa_attention_layer_ids, GLOBAL_SWA_IDS)

    def test_multi_layer_mtp_draft_owns_its_depth(self):
        """Each MTP draft runner owns the depth it serves, not layer 0."""
        model_config = _hybrid_swa_model_config(
            architecture="InklingForConditionalGenerationMTP"
        )
        model_config.swa_attention_layer_ids = [0, 2]
        model_config.full_attention_layer_ids = [1]
        model_config.num_nextn_predict_layers = 3

        for depth, swa, full in ((0, [0], []), (1, [], [1]), (2, [2], [])):
            with self.subTest(depth=depth):
                layer_info = resolve_layer_indices(
                    model=SimpleNamespace(mtp_layer_id_is_depth=True),
                    model_config=model_config,
                    is_draft_worker=True,
                    draft_model_idx=depth,
                )
                self.assertTrue(layer_info.draft_owns_its_depth)
                self.assertEqual(layer_info.swa_attention_layer_ids, swa)
                self.assertEqual(layer_info.full_attention_layer_ids, full)

    def test_single_block_mtp_draft_keeps_layer_range_view(self):
        """A draft whose block is always layer 0 is an ordinary [0, 1) slice."""
        model_config = _hybrid_swa_model_config(architecture="MiMoV2MTP")
        model_config.swa_attention_layer_ids = [0]
        model_config.full_attention_layer_ids = []

        layer_info = resolve_layer_indices(
            model=SimpleNamespace(),
            model_config=model_config,
            is_draft_worker=True,
            draft_model_idx=1,
        )

        self.assertFalse(layer_info.draft_owns_its_depth)
        self.assertEqual(layer_info.swa_attention_layer_ids, [0])
        self.assertEqual(layer_info.full_attention_layer_ids, [])


def _attention_layers(windows):
    """A model whose RadixAttention layers have the given {layer_id: window}."""
    model = nn.Module()
    model.layers = nn.ModuleList(
        RadixAttention(
            num_heads=1,
            head_dim=8,
            scaling=1.0,
            num_kv_heads=1,
            layer_id=layer_id,
            sliding_window_size=window,
        )
        for layer_id, window in windows.items()
    )
    return model


class TestCheckLayerTypesHybridSWASplit(CustomTestCase):
    def test_accepts_the_windows_the_model_builds(self):
        model = _attention_layers(
            {i: 4095 if i in GLOBAL_SWA_IDS else -1 for i in range(NUM_LAYERS)}
        )
        check_layer_types_hybrid_swa_split(
            model=model, model_config=_hybrid_swa_model_config()
        )

    def test_rejects_layers_whose_attention_disagrees(self):
        # Layer 0 should slide but attends fully; layer 1 should not slide.
        model = _attention_layers({0: -1, 1: 4095, 2: 4095, 3: -1})
        with self.assertRaisesRegex(
            ValueError, r"layers \[0, 1\] .*--disable-hybrid-swa-memory"
        ):
            check_layer_types_hybrid_swa_split(
                model=model, model_config=_hybrid_swa_model_config()
            )

    def test_checks_the_layers_one_pipeline_stage_builds(self):
        model = _attention_layers({34: 4095, 35: -1})
        check_layer_types_hybrid_swa_split(
            model=model, model_config=_hybrid_swa_model_config()
        )


PP_LAYERS = 30
PP_START, PP_END = 13, 27


def _pp_model_config():
    return SimpleNamespace(
        hf_config=SimpleNamespace(architectures=["Hybrid"]),
        num_hidden_layers=PP_LAYERS,
        num_attention_layers=PP_LAYERS,
        num_nextn_predict_layers=None,
        is_hybrid_swa=True,
        full_attention_layer_ids=list(range(1, PP_LAYERS, 2)),
        swa_attention_layer_ids=list(range(0, PP_LAYERS, 2)),
    )


class _Gemma4CausalLMStandIn:
    """Gemma4ForCausalLM's layer-range properties over a stand-in inner stack."""

    start_layer = Gemma4ForCausalLM.start_layer
    end_layer = Gemma4ForCausalLM.end_layer

    def __init__(self, stack):
        self.model = stack


class _Gemma4ConditionalGenerationStandIn:
    """Gemma4ForConditionalGeneration's layer-range properties over a stand-in stack."""

    start_layer = Gemma4ForConditionalGeneration.start_layer
    end_layer = Gemma4ForConditionalGeneration.end_layer

    def __init__(self, stack):
        self.language_model = stack


class TestPPWrappersReportTheirStackRange(CustomTestCase):
    """A PP wrapper reports its stack's range if every stage has both layer kinds."""

    def setUp(self):
        env = patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop("SGLANG_PP_LAYER_PARTITION", None)

    def _stack(self, start=PP_START, end=PP_END, pp_size=2):
        return SimpleNamespace(
            start_layer=start,
            end_layer=end,
            pp_group=SimpleNamespace(world_size=pp_size),
            config=SimpleNamespace(
                num_hidden_layers=PP_LAYERS,
                layer_types=["sliding_attention", "full_attention"] * (PP_LAYERS // 2),
            ),
        )

    def _check(self, model):
        layer_info = resolve_layer_indices(
            model=model, model_config=_pp_model_config(), is_draft_worker=False
        )
        self.assertEqual(
            (layer_info.start_layer, layer_info.end_layer), (PP_START, PP_END)
        )
        self.assertEqual(layer_info.num_effective_layers, PP_END - PP_START)
        self.assertEqual(
            sorted(
                layer_info.full_attention_layer_ids + layer_info.swa_attention_layer_ids
            ),
            list(range(PP_START, PP_END)),
        )

    def test_causal_lm_forwards_its_stack(self):
        model = _Gemma4CausalLMStandIn(self._stack())
        self._check(model)

    def test_multimodal_forwards_its_language_model(self):
        model = _Gemma4ConditionalGenerationStandIn(self._stack())
        self._check(model)

    def test_every_stage_covers_all_layers_when_one_has_a_single_kind(self):
        # Only the one-layer last stage lacks a kind; this model is the first.
        os.environ["SGLANG_PP_LAYER_PARTITION"] = "29,1"
        model = _Gemma4CausalLMStandIn(self._stack(0, 29))

        self.assertEqual((model.start_layer, model.end_layer), (0, PP_LAYERS))


if __name__ == "__main__":
    unittest.main()
