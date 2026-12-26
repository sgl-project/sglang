"""Unit tests for model-runner layer discovery."""

import os
import unittest
from types import SimpleNamespace
from typing import Optional
from unittest.mock import patch

from torch import nn

from sglang.srt.distributed.utils import get_pp_indices
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.model_executor.model_runner_components.layer_setup import (
    check_layer_types_hybrid_swa_split,
    compute_attention_and_moe_layers,
    resolve_layer_indices,
)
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


def _periodic_layer_types(*, num_hidden_layers: int, period: int) -> list[str]:
    """One full-attention layer after every ``period - 1`` sliding layers."""
    return [
        "full_attention" if (layer_id + 1) % period == 0 else "sliding_attention"
        for layer_id in range(num_hidden_layers)
    ]


def _kv_shared_model_config(
    *,
    architecture: str,
    num_hidden_layers: int,
    num_kv_shared_layers: int,
    layer_types: list[str],
    text_model_type: Optional[str] = None,
    is_hybrid_swa: bool = True,
) -> SimpleNamespace:
    """A ModelConfig-shaped double for a model whose last N layers share KV."""
    hf_text_config = SimpleNamespace(
        num_hidden_layers=num_hidden_layers,
        num_kv_shared_layers=num_kv_shared_layers,
        layer_types=layer_types,
        model_type=text_model_type,
    )
    hf_config = SimpleNamespace(
        architectures=[architecture],
        text_config=hf_text_config,
    )
    return SimpleNamespace(
        hf_config=hf_config,
        hf_text_config=hf_text_config,
        num_hidden_layers=num_hidden_layers,
        num_attention_layers=num_hidden_layers,
        num_nextn_predict_layers=None,
        is_hybrid_swa=is_hybrid_swa,
        swa_attention_layer_ids=(
            [
                layer_id
                for layer_id, layer_type in enumerate(layer_types)
                if layer_type == "sliding_attention"
            ]
            if is_hybrid_swa
            else None
        ),
        full_attention_layer_ids=(
            [
                layer_id
                for layer_id, layer_type in enumerate(layer_types)
                if layer_type == "full_attention"
            ]
            if is_hybrid_swa
            else None
        ),
    )


def _gemma4_model_config(
    *, num_hidden_layers: int, num_kv_shared_layers: int, period: int
) -> SimpleNamespace:
    return _kv_shared_model_config(
        architecture="Gemma4ForConditionalGeneration",
        num_hidden_layers=num_hidden_layers,
        num_kv_shared_layers=num_kv_shared_layers,
        layer_types=_periodic_layer_types(
            num_hidden_layers=num_hidden_layers, period=period
        ),
        text_model_type="gemma4_text",
    )


def _gemma3n_model_config(
    *, num_hidden_layers: int, num_kv_shared_layers: int
) -> SimpleNamespace:
    return _kv_shared_model_config(
        architecture="Gemma3nForConditionalGeneration",
        num_hidden_layers=num_hidden_layers,
        num_kv_shared_layers=num_kv_shared_layers,
        layer_types=_periodic_layer_types(
            num_hidden_layers=num_hidden_layers, period=6
        ),
        text_model_type="gemma3n_text",
        is_hybrid_swa=False,
    )


class TestKVSharedTailPoolDedup(CustomTestCase):
    """Trimming the KV pool of a shared tail that no layer allocates."""

    def test_single_stage_trimming_across_architectures(self):
        cases = [
            (
                "gemma4_e4b",
                _gemma4_model_config(
                    num_hidden_layers=42, num_kv_shared_layers=18, period=6
                ),
                42,
                24,
                [5, 11, 17, 23],
                20,
            ),
            (
                "gemma4_e2b",
                _gemma4_model_config(
                    num_hidden_layers=35, num_kv_shared_layers=20, period=5
                ),
                35,
                15,
                [4, 9, 14],
                12,
            ),
            (
                "gemma3n_non_hybrid",
                _gemma3n_model_config(num_hidden_layers=35, num_kv_shared_layers=15),
                35,
                20,
                None,
                None,
            ),
            (
                "gemma4_no_shared",
                _gemma4_model_config(
                    num_hidden_layers=30, num_kv_shared_layers=0, period=6
                ),
                30,
                30,
                [5, 11, 17, 23, 29],
                25,
            ),
        ]
        for name, cfg, end_layer, kv_end, expected_full, expected_swa_len in cases:
            with self.subTest(case=name):
                full_snap = (
                    list(cfg.full_attention_layer_ids)
                    if cfg.full_attention_layer_ids is not None
                    else None
                )
                info = resolve_layer_indices(
                    model=SimpleNamespace(), model_config=cfg, is_draft_worker=False
                )
                self.assertEqual(info.end_layer, end_layer)
                self.assertEqual(info.kv_end_layer, kv_end)
                self.assertEqual(info.effective_kv_end_layer, kv_end)
                self.assertEqual(info.num_effective_layers, kv_end)
                self.assertEqual(info.full_attention_layer_ids, expected_full)
                if expected_swa_len is None:
                    self.assertIsNone(info.swa_attention_layer_ids)
                else:
                    self.assertEqual(
                        len(info.swa_attention_layer_ids), expected_swa_len
                    )
                # Shared ModelConfig lists must never be mutated in place.
                self.assertEqual(cfg.full_attention_layer_ids, full_snap)

        # Plain hf_config without a wrapped hf_text_config attribute.
        hf_cfg = SimpleNamespace(
            architectures=["Gemma4ForCausalLM"],
            num_hidden_layers=12,
            num_kv_shared_layers=4,
            layer_types=_periodic_layer_types(num_hidden_layers=12, period=4),
        )
        plain_cfg = SimpleNamespace(
            hf_config=hf_cfg,
            num_hidden_layers=12,
            num_attention_layers=12,
            num_nextn_predict_layers=None,
            is_hybrid_swa=True,
            swa_attention_layer_ids=None,
            full_attention_layer_ids=None,
        )
        info = resolve_layer_indices(
            model=SimpleNamespace(), model_config=plain_cfg, is_draft_worker=False
        )
        self.assertEqual(
            (info.end_layer, info.kv_end_layer, info.num_effective_layers), (12, 8, 8)
        )

    def test_pipeline_stage_trimming_and_cross_stage_guards(self):
        e4b = _gemma4_model_config(
            num_hidden_layers=42, num_kv_shared_layers=18, period=6
        )
        e2b = _gemma4_model_config(
            num_hidden_layers=35, num_kv_shared_layers=20, period=5
        )
        # (name, cfg, start, end, expected_kv_end, expected_effective)
        cases = [
            ("before_shared_tail", e4b, 0, 21, 21, 21),
            ("owns_every_owner", e4b, 21, 42, 24, 3),
            ("all_shared_stage", e2b, 17, 35, 35, 18),
            ("owner_on_prev_stage", e4b, 23, 42, 42, 19),
        ]
        for name, cfg, start, end, kv_end, eff in cases:
            with self.subTest(case=name):
                info = resolve_layer_indices(
                    model=SimpleNamespace(start_layer=start, end_layer=end),
                    model_config=cfg,
                    is_draft_worker=False,
                )
                self.assertEqual(
                    (
                        info.end_layer,
                        info.kv_end_layer,
                        info.effective_kv_end_layer,
                        info.num_effective_layers,
                    ),
                    (end, kv_end, kv_end, eff),
                )
                if name == "owns_every_owner":
                    self.assertEqual(info.swa_attention_layer_ids, [21, 22])
                    self.assertEqual(info.full_attention_layer_ids, [23])

    def test_draft_worker_and_looped_model_keep_full_range(self):
        cfg = _gemma4_model_config(
            num_hidden_layers=42, num_kv_shared_layers=18, period=6
        )
        draft_info = resolve_layer_indices(
            model=SimpleNamespace(), model_config=cfg, is_draft_worker=True
        )
        self.assertEqual(
            (draft_info.kv_end_layer, draft_info.num_effective_layers), (42, 42)
        )

        cfg.hf_config.loop_num = 2
        loop_info = resolve_layer_indices(
            model=SimpleNamespace(), model_config=cfg, is_draft_worker=False
        )
        self.assertEqual(
            (loop_info.kv_end_layer, loop_info.num_effective_layers), (42, 84)
        )

    def test_kv_end_layer_helper_handles_model_layer_info_and_stubs(self):
        from sglang.srt.mem_cache.kv_cache_configurator import _kv_end_layer
        from sglang.srt.model_executor.model_runner_components.layer_setup import (
            ModelLayerInfo,
        )

        trimmed = ModelLayerInfo(
            start_layer=0, end_layer=42, num_effective_layers=24, kv_end_layer=24
        )
        untrimmed = ModelLayerInfo(start_layer=0, end_layer=42, num_effective_layers=42)
        bare_stub = SimpleNamespace(start_layer=0, end_layer=2, num_effective_layers=2)
        self.assertEqual(_kv_end_layer(trimmed), 24)
        self.assertEqual(_kv_end_layer(untrimmed), 42)
        self.assertEqual(_kv_end_layer(bare_stub), 2)


if __name__ == "__main__":
    unittest.main()
