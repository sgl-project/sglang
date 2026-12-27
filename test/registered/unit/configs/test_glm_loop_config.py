"""Unit tests for srt/configs/glm_loop: the LoopLM expanded-slot layout."""

import subprocess
import sys

import pytest

from sglang.srt.configs.glm_loop import (
    GlmLoopConfig,
    GlmLoopTextConfig,
    expand_glm_loop_config,
    glm_loop_window_slots,
    is_glm_loop_config,
    resolve_glm_loop_layout,
)
from sglang.srt.configs.model_config import get_hybrid_layer_ids, is_hybrid_swa_model
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

# The shape of the GLM-5 LoopLM checkpoint, shrunk: 26/28/2/24 physical layers
# become 106 effective slots, and the indexer pattern is IndexShare4.
PRELUDE, LOOP, CYCLES, CODA = 3, 4, 2, 2
PHYSICAL = PRELUDE + LOOP + CODA
EFFECTIVE = PRELUDE + CYCLES * LOOP + CODA
# IndexShare-style anchor chain: every other physical layer computes its Top-K.
PHYSICAL_INDEXER_TYPES = [
    "full" if layer % 2 == 0 else "shared" for layer in range(PHYSICAL)
]


def text_config_kwargs(**overrides):
    kwargs = dict(
        architectures=["GlmLoopForConditionalGeneration"],
        num_hidden_layers=PHYSICAL,
        hidden_size=64,
        intermediate_size=128,
        moe_intermediate_size=32,
        num_attention_heads=8,
        n_routed_experts=8,
        q_lora_rank=16,
        kv_lora_rank=16,
        qk_nope_head_dim=16,
        qk_rope_head_dim=8,
        v_head_dim=16,
        index_topk=2048,
        index_head_dim=128,
        index_n_heads=32,
        loop_prelude_layers=PRELUDE,
        loop_layers=LOOP,
        loop_cycles=CYCLES,
        loop_coda_layers=CODA,
        loop_swa_window=128,
        layer_types=["indexed_attention"] * PHYSICAL,
        mlp_layer_types=["dense"] * 2 + ["sparse"] * (PHYSICAL - 2),
        indexer_types=list(PHYSICAL_INDEXER_TYPES),
        rope_parameters={
            "rope_type": "default",
            "mrope_section": [1, 1, 2],
            "rope_theta": 1000000,
        },
    )
    kwargs.update(overrides)
    return kwargs


def make_text_config(**overrides):
    return GlmLoopTextConfig(**text_config_kwargs(**overrides))


def test_vision_config_without_swiglu_limit_round_trips():
    """Omitting the vision clamp must load and serialize as an unclamped tower."""
    config = GlmLoopConfig(text_config=text_config_kwargs(), vision_config={})
    restored = GlmLoopConfig(**config.to_dict())
    assert restored.vision_config.swiglu_limit is None
    assert restored.text_config.swiglu_limit is None


def test_omitted_rope_layout_keys_keep_the_indexer_rope_interleaved():
    """The checkpoint states none of the RoPE layout keys, and the indexer reads
    indexer_rope_interleave with a non-interleaved fallback: the parsed config
    must carry the interleaved layout itself."""
    config = GlmLoopConfig(
        text_config=text_config_kwargs(),
        vision_config={"model_type": "glm_loop_vision", "depth": 2},
    )
    assert config.text_config.indexer_rope_interleave is True
    assert config.text_config.rope_interleave is True
    assert config.text_config.position_embedding_type == "mrope-interleave"


def test_config_does_not_import_a_transformers_glm_loop():
    """The pinned transformers release ships no GLM LoopLM config, and a build
    that ships one can change its schema under the checkpoint."""
    code = (
        "import sys\n"
        "sys.modules['transformers.models.glm_loop'] = None\n"
        "from sglang.srt.configs.glm_loop import GlmLoopConfig\n"
        "GlmLoopConfig()\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, timeout=600
    )
    assert result.returncode == 0, result.stderr[-4000:]


class TestGlmLoopLayout(CustomTestCase):
    def test_effective_slots_map_onto_physical_layers(self):
        """Each region's slot range resolves to the checkpoint layer it runs."""
        config = make_text_config()
        layout = resolve_glm_loop_layout(config)

        self.assertEqual(layout.physical_layers, PRELUDE + LOOP + CODA)
        self.assertEqual(layout.effective_layers, PRELUDE + CYCLES * LOOP + CODA)
        self.assertEqual(layout.cycle_starts, (PRELUDE, PRELUDE + LOOP))
        self.assertEqual(layout.first_coda_slot, PRELUDE + CYCLES * LOOP)
        self.assertEqual(
            layout.effective_to_physical,
            # prelude, cycle 0, cycle 1 (aliased), coda (shifted back)
            (0, 1, 2, 3, 4, 5, 6, 3, 4, 5, 6, 7, 8),
        )
        self.assertEqual(layout.alias_pairs, ((7, 3), (8, 4), (9, 5), (10, 6)))
        self.assertEqual(layout.region_boundaries, (3, 7, 11))

    def test_expansion_is_idempotent(self):
        """A re-parsed expanded config must not expand the layer count twice."""
        config = make_text_config()
        self.assertEqual(config.num_hidden_layers, PRELUDE + CYCLES * LOOP + CODA)
        self.assertEqual(config.loop_physical_num_hidden_layers, PRELUDE + LOOP + CODA)

        layout = expand_glm_loop_config(config)
        self.assertEqual(config.num_hidden_layers, layout.effective_layers)

        reparsed = GlmLoopTextConfig(**config.to_dict())
        self.assertEqual(reparsed.num_hidden_layers, layout.effective_layers)
        self.assertEqual(
            reparsed.loop_physical_num_hidden_layers, layout.physical_layers
        )

    def test_later_cycles_never_run_the_indexer(self):
        """A later cycle reuses cycle 0's Top-K, so it owns no indexer weights."""
        config = make_text_config()
        layout = resolve_glm_loop_layout(config)

        for slot in range(layout.first_cycle_start + LOOP, layout.first_coda_slot):
            self.assertEqual(config.indexer_types[slot], "shared", slot)
        # Cycle 0 and the coda keep the checkpoint's own anchor chain.
        kept = list(range(layout.first_cycle_start + LOOP)) + list(
            range(layout.first_coda_slot, layout.effective_layers)
        )
        for slot in kept:
            self.assertEqual(
                config.indexer_types[slot],
                PHYSICAL_INDEXER_TYPES[layout.effective_to_physical[slot]],
                slot,
            )

    def test_mlp_layer_types_derive_the_dense_prefix(self):
        config = make_text_config()
        self.assertEqual(config.first_k_dense_replace, 2)
        self.assertEqual(config.moe_layer_freq, 1)

    def test_mrope_layout_reaches_the_rope_factory(self):
        """position_embedding_type selects the GLM round-robin axis map."""
        config = make_text_config()
        self.assertEqual(config.rope_scaling["mrope_section"], [1, 1, 2])
        self.assertTrue(config.rope_scaling["mrope_interleaved_glm"])
        self.assertTrue(config.rope_scaling["mrope_interleaved"])
        self.assertIs(config.rope_scaling, config.rope_parameters)

    def test_rejected_layouts(self):
        for overrides, reason in (
            (
                dict(loop_layers=0, loop_coda_layers=CODA + LOOP),
                "loop_layers must be > 0",
            ),
            (dict(loop_cycles=0), "loop_cycles must be > 0"),
            (dict(loop_coda_layers=CODA + 1), "physical layer count must match"),
            (
                dict(
                    loop_coda_layers=0,
                    num_hidden_layers=PRELUDE + LOOP,
                    layer_types=["indexed_attention"] * (PRELUDE + LOOP),
                    mlp_layer_types=["dense"] * 2 + ["sparse"] * (PRELUDE + LOOP - 2),
                    indexer_types=["full"] * (PRELUDE + LOOP),
                ),
                "a coda-less K>1 model would drop its final damp blend",
            ),
            (
                dict(loop_prelude_layers=1, loop_coda_layers=CODA + 2),
                "loop must start after the dense prefix",
            ),
            (dict(loop_swa_window=None), "K>1 needs a window"),
            (
                dict(mlp_layer_types=["sparse", "dense"] + ["sparse"] * (PHYSICAL - 2)),
                "dense layers must be a prefix",
            ),
            (dict(first_k_dense_replace=3), "the dense prefix disagrees"),
            (dict(index_head_dim=96), "index_head_dim must be a power of two"),
            (dict(indexer_rope_interleave=False), "the indexer RoPE is interleaved"),
        ):
            with self.assertRaises(ValueError, msg=reason):
                make_text_config(**overrides)

    def test_single_cycle_model_runs_one_plain_pass(self):
        """K=1 has no later cycle, so it needs no window and keeps its layers."""
        config = make_text_config(loop_cycles=1, loop_swa_window=None)
        self.assertEqual(config.num_hidden_layers, PHYSICAL)

    def test_wrapper_mirrors_and_inherits(self):
        """The checkpoint declares architectures only at the wrapper level."""
        text = text_config_kwargs()
        architectures = text.pop("architectures")
        config = GlmLoopConfig(
            architectures=architectures,
            text_config=text,
            vision_config=dict(
                depth=2,
                hidden_size=32,
                num_heads=2,
                out_hidden_size=64,
                intermediate_size=64,
                patch_size=14,
                spatial_merge_size=2,
                temporal_patch_size=2,
                swiglu_limit=10.0,
            ),
        )
        self.assertEqual(config.text_config.architectures, architectures)
        self.assertTrue(is_glm_loop_config(config))
        self.assertTrue(is_glm_loop_config(config.text_config))
        self.assertEqual(config.num_hidden_layers, PRELUDE + CYCLES * LOOP + CODA)

    def test_quantization_exclusions_follow_the_slots(self):
        """A physical loop layer's exclusion must cover each of its aliases."""
        config = make_text_config(
            quantization_config={
                "quant_method": "fp8",
                "weight_block_size": [128, 128],
                "activation_scheme": "dynamic",
                "modules_to_not_convert": [
                    "model.language_model.layers.3.mlp.gate",
                    "model.language_model.layers.7.self_attn.q_a_layernorm",
                    "model.visual.blocks.0.attn.qkv",
                    "visual",
                ],
            }
        )
        excluded = config.quantization_config["modules_to_not_convert"]
        # Physical 3 is the first loop layer: slots 3 and 7 share its weights.
        self.assertIn("model.layers.3.mlp.gate", excluded)
        self.assertIn("model.layers.7.mlp.gate", excluded)
        # Physical 7 is the first coda layer, which shifts by (K-1) * L.
        self.assertIn("model.layers.11.self_attn.q_a_layernorm", excluded)
        self.assertNotIn("model.layers.7.self_attn.q_a_layernorm", excluded)
        self.assertIn("visual.blocks.0.attn.qkv", excluded)
        self.assertIn("visual", excluded)


class TestGlmLoopHybridSwaLayout(CustomTestCase):
    """Only the later-cycle slots go to the window sub-pool: their own KV is read
    over loop_swa_window, while every other slot is read at its Top-K."""

    LATER_CYCLES = tuple(range(PRELUDE + LOOP, PRELUDE + CYCLES * LOOP))
    TARGET = ["GlmLoopForConditionalGeneration"]

    def test_single_cycle_keeps_every_slot_at_full_length(self):
        config = make_text_config(loop_cycles=1, loop_swa_window=None)
        self.assertIsNone(glm_loop_window_slots(config))
        self.assertFalse(is_hybrid_swa_model(self.TARGET, config))

    def test_window_slots_are_the_later_cycles(self):
        config = make_text_config()
        self.assertEqual(glm_loop_window_slots(config), self.LATER_CYCLES)
        self.assertTrue(is_hybrid_swa_model(self.TARGET, config))
        swa, full = get_hybrid_layer_ids(self.TARGET, config)
        self.assertEqual(swa, list(self.LATER_CYCLES))
        self.assertEqual(
            full, [slot for slot in range(EFFECTIVE) if slot not in self.LATER_CYCLES]
        )

    def test_nextn_draft_keeps_its_full_attention_slot(self):
        config = make_text_config()
        self.assertFalse(
            is_hybrid_swa_model(["GlmLoopForConditionalGenerationNextN"], config)
        )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
