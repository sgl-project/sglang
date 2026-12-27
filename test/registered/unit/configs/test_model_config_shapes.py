import unittest
from types import SimpleNamespace

from sglang.srt.configs.mamba_utils import Mamba2StateShape
from sglang.srt.configs.model_config import (
    AttentionArch,
    ModelConfig,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _make_text_config(**overrides):
    defaults = dict(
        architectures=["MixtralForCausalLM"],
        model_type="mixtral",
        hidden_size=4096,
        num_attention_heads=32,
        num_hidden_layers=2,
        vocab_size=32000,
        num_key_value_heads=8,
    )
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


def _make_external_mla_config(**overrides):
    defaults = dict(
        architectures=["ExternalMLAForCausalLM"],
        model_type="external_mla",
        use_mla=True,
        kv_lora_rank=512,
        qk_nope_head_dim=128,
        qk_rope_head_dim=64,
        v_head_dim=96,
    )
    defaults.update(overrides)
    return _make_text_config(**defaults)


class TestModelConfigShapes(CustomTestCase):
    def _derive_shapes(self, text_config):
        model_config = ModelConfig.__new__(ModelConfig)
        model_config.hf_config = text_config
        model_config.hf_text_config = text_config
        model_config._derive_model_shapes()
        return model_config

    def test_expanded_attention_depth_is_counted_once(self):
        """A full-stack target needs one KV slot per step with either wrapper range."""
        from sglang.srt.model_executor.model_runner_components.layer_setup import (
            resolve_layer_indices,
        )

        for arch, counts, wrapper in (
            ("IQuestLoopCoderForCausalLM", {}, SimpleNamespace()),
            ("IQuestLoopCoderForCausalLM", {"loop_num": 2}, SimpleNamespace()),
            (
                "NanbeigeForCausalLM",
                {"num_loops": 2},
                SimpleNamespace(start_layer=0, end_layer=3),
            ),
            ("NanbeigeForSequenceClassification", {"num_loops": 2}, SimpleNamespace()),
        ):
            with self.subTest(arch=arch, counts=counts):
                config = self._derive_shapes(
                    _make_text_config(
                        architectures=[arch], num_hidden_layers=3, **counts
                    )
                )
                self.assertEqual(config.num_attention_layers, 6)
                config.swa_attention_layer_ids = None
                info = resolve_layer_indices(
                    model=wrapper, model_config=config, is_draft_worker=False
                )
                self.assertEqual(info.num_effective_layers, 6)

    def test_external_model_requires_explicit_mla_opt_in(self):
        for use_mla in (False, None):
            with self.subTest(use_mla=use_mla):
                config = _make_external_mla_config(use_mla=use_mla)
                self.assertEqual(
                    self._derive_shapes(config).attention_arch, AttentionArch.MHA
                )
        config = _make_external_mla_config()
        del config.use_mla
        self.assertEqual(self._derive_shapes(config).attention_arch, AttentionArch.MHA)

    def test_external_model_allocates_compressed_mla_cache(self):
        import torch

        from sglang.test.test_utils import maybe_stub_sgl_kernel

        maybe_stub_sgl_kernel()

        from sglang.srt.mem_cache.kv_cache_configurator import KVCacheConfigurator
        from sglang.srt.mem_cache.memory_pool import MLATokenToKVPool
        from sglang.srt.runtime_context import get_context

        model_config = self._derive_shapes(_make_external_mla_config())
        configurator = KVCacheConfigurator.__new__(KVCacheConfigurator)
        configurator.model_config = model_config
        configurator.use_mla_backend = model_config.attention_arch == AttentionArch.MLA
        configurator.is_draft_worker = False
        configurator.post_capture_kv_active = False
        configurator.is_hybrid_swa = False
        configurator.mambaish_config = None
        configurator.kv_cache_dtype = torch.float32
        configurator.kv_cache_dtype_str = "auto"
        configurator.kv_shard_rank = None
        configurator.device = "cpu"
        configurator.layer_info = SimpleNamespace(
            num_effective_layers=2, start_layer=0, end_layer=2
        )

        with get_context().override_server_args(page_size=1, enable_memory_saver=False):
            pool = configurator._build_token_to_kv_pool(
                sizes=SimpleNamespace(max_total_num_tokens=8),
                is_dsa_model=False,
                is_compressed_kv_model=False,
                req_to_token_pool=None,
            )

        self.assertIsInstance(pool, MLATokenToKVPool)
        self.assertEqual(len(pool.kv_buffer), 2)
        for buffer in pool.kv_buffer:
            # One shared latent + RoPE row per token, including a padding slot.
            self.assertEqual(tuple(buffer.shape), (9, 1, 576))

    def test_external_mla_rejects_missing_or_invalid_dimensions(self):
        for name in (
            "kv_lora_rank",
            "qk_nope_head_dim",
            "qk_rope_head_dim",
            "v_head_dim",
        ):
            config = _make_external_mla_config()
            delattr(config, name)
            with self.subTest(name=name, missing=True):
                with self.assertRaisesRegex(ValueError, name):
                    self._derive_shapes(config)
            for value in (None, -1, True, 1.5, "64"):
                with self.subTest(name=name, value=value):
                    with self.assertRaisesRegex(ValueError, name):
                        self._derive_shapes(_make_external_mla_config(**{name: value}))
        for name in ("kv_lora_rank", "v_head_dim"):
            with self.subTest(name=name, value=0):
                with self.assertRaisesRegex(ValueError, name):
                    self._derive_shapes(_make_external_mla_config(**{name: 0}))
        with self.assertRaisesRegex(ValueError, "qk_nope_head_dim.*qk_rope_head_dim"):
            self._derive_shapes(
                _make_external_mla_config(qk_nope_head_dim=0, qk_rope_head_dim=0)
            )

    def test_bailing_nextn_draft_keeps_the_target_attention(self):
        """A Bailing draft is renamed BailingMoeForCausalLMNextN: the V2.5 one is
        MLA, the V2 one keeps the GQA shapes of its target."""
        gqa = _make_text_config(
            architectures=["BailingMoeForCausalLMNextN"], head_dim=128
        )
        self.assertEqual(self._derive_shapes(gqa).attention_arch, AttentionArch.MHA)
        mla = _make_text_config(
            architectures=["BailingMoeForCausalLMNextN"],
            head_dim=192,
            kv_lora_rank=512,
            qk_nope_head_dim=128,
            qk_rope_head_dim=64,
            v_head_dim=128,
            rope_scaling=None,
        )
        self.assertEqual(self._derive_shapes(mla).attention_arch, AttentionArch.MLA)

    def test_bailing_hybrid_draft_config_describes_one_full_attention_layer(self):
        """The draft's config, not its model constructor, narrows a hybrid
        Bailing NextN draft to its single full-attention layer."""
        from sglang.srt.configs.bailing_hybrid import BailingHybridConfig

        for arch in ("BailingMoeV3ForCausalLM", "BailingMoeForCausalLMNextN"):
            with self.subTest(arch=arch):
                hf_config = BailingHybridConfig(
                    num_hidden_layers=8, layer_group_size=4, architectures=[arch]
                )
                self.assertIn("linear_attention", hf_config.layers_block_type)
                model_config = ModelConfig.__new__(ModelConfig)
                model_config.is_draft_model = True
                model_config.speculative_algorithm = "EAGLE"
                model_config.hf_config = hf_config
                model_config.hf_text_config = hf_config
                model_config._config_draft_model()
                self.assertEqual(
                    hf_config.architectures[0], "BailingMoeForCausalLMNextN"
                )
                self.assertEqual(hf_config.layers_block_type, ["attention"])
                self.assertEqual(hf_config.full_attention_layer_ids, [0])
                self.assertEqual(hf_config.linear_layer_ids, [])

        # A KDA (Ling-V3) draft: its linear-state cache describes no layers.
        from sglang.srt.runtime_context import get_context

        kda = BailingHybridConfig(
            num_hidden_layers=8,
            layer_group_size=4,
            short_conv_kernel_size=4,
            architectures=["BailingMoeV3ForCausalLM"],
        )
        self.assertTrue(kda.use_kda)
        model_config = ModelConfig.__new__(ModelConfig)
        model_config.is_draft_model = True
        model_config.speculative_algorithm = "EAGLE"
        model_config.hf_config = kda
        model_config.hf_text_config = kda
        model_config._config_draft_model()
        self.assertEqual(kda.linear_layer_ids, [])
        with get_context().override_server_args():
            self.assertEqual(kda.mamba2_cache_params.layers, [])

        target = BailingHybridConfig(
            num_hidden_layers=8,
            layer_group_size=4,
            architectures=["BailingMoeV3ForCausalLM"],
        )
        model_config = ModelConfig.__new__(ModelConfig)
        model_config.is_draft_model = False
        model_config.speculative_algorithm = "EAGLE"
        model_config.hf_config = target
        model_config.hf_text_config = target
        model_config._config_draft_model()
        self.assertIn("linear_attention", target.layers_block_type)


class TestMambaStateShapeAlignment(CustomTestCase):
    def test_group_padding_rounds_up_when_groups_exceed_tp_size(self):
        """Rounding Mamba groups to whole TP shards must keep every group:
        eight groups on TP3 pad to nine and on TP6 to twelve, never fewer."""
        base = dict(
            intermediate_size=96,
            num_heads=24,
            head_dim=4,
            state_size=4,
            conv_kernel=4,
        )
        for tp_size, padded_groups in ((3, 9), (6, 12)):
            with self.subTest(tp_size=tp_size):
                shape = Mamba2StateShape.create(
                    tp_world_size=tp_size, n_groups=8, **base
                )
                expected_conv_dim = 96 + 2 * padded_groups * 4
                self.assertEqual(shape.conv_dim, expected_conv_dim)
                self.assertEqual(shape.conv[0], (expected_conv_dim // tp_size, 3))


if __name__ == "__main__":
    unittest.main()
