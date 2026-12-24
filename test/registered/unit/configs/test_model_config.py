"""Unit tests for model configuration."""

import json
import os
import unittest
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import mock

import torch
from safetensors.torch import save_file
from transformers import (
    Cohere2Config,
    Gemma2Config,
    Gemma3TextConfig,
    LlamaConfig,
    Qwen3_5Config,
)

from sglang.srt.arg_groups.serving_hook import handle_missing_default_values
from sglang.srt.configs.bailing_hybrid import BailingHybridConfig
from sglang.srt.configs.model_config import (
    ModelConfig,
    get_hybrid_layer_ids,
    is_embedding_gemma,
    is_hybrid_swa_model,
    is_layer_types_hybrid_swa_model,
    load_decision_config,
    register_model_config_factory,
    resolve_spec_hidden_size,
)
from sglang.srt.configs.nemotron_labs_diffusion import NemotronLabsDiffusionConfig
from sglang.srt.configs.olmo3 import Olmo3Config
from sglang.srt.configs.qwen4_exp import Qwen4ExpTextConfig
from sglang.srt.configs.unlimited_ocr_v2 import (
    MAX_PAGE_PROMPT_TOKENS,
    UocrDocumentConfig,
)
from sglang.srt.hf_transformers import get_config
from sglang.srt.models.unlimited_ocr_v2_support import document_split as doc_split
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestHybridLayerIds(CustomTestCase):
    def test_layer_type_architectures(self):
        config = SimpleNamespace(
            num_hidden_layers=4,
            layer_types=[
                "sliding_attention",
                "full_attention",
                "sliding_attention",
                "full_attention",
            ],
        )

        for architecture in (
            "Gemma4ForCausalLM",
            "Gemma4ForConditionalGeneration",
            "LagunaForCausalLM",
            "MellumForCausalLM",
        ):
            with self.subTest(architecture=architecture):
                self.assertEqual(
                    get_hybrid_layer_ids([architecture], config),
                    ([0, 2], [1, 3]),
                )

    def test_layer_types_mix_makes_a_model_hybrid_swa(self):
        exaone4_32b = SimpleNamespace(
            num_hidden_layers=8,
            sliding_window=4096,
            sliding_window_pattern="LLLG",
            layer_types=(["sliding_attention"] * 3 + ["full_attention"]) * 2,
        )
        olmo3 = Olmo3Config(num_hidden_layers=8, sliding_window=4096)
        # The full-attention layers each model's own code builds.
        cases = {
            "Gemma2ForCausalLM": (Gemma2Config(num_hidden_layers=6), [1, 3, 5]),
            "Gemma3ForCausalLM": (Gemma3TextConfig(num_hidden_layers=12), [5, 11]),
            "Cohere2ForCausalLM": (Cohere2Config(num_hidden_layers=8), [3, 7]),
            "Exaone4ForCausalLM": (exaone4_32b, [3, 7]),
            olmo3.architectures[0]: (olmo3, [3, 7]),
        }
        for architecture, (config, full) in cases.items():
            with self.subTest(architecture=architecture):
                self.assertTrue(is_hybrid_swa_model([architecture], config))
                self.assertTrue(is_layer_types_hybrid_swa_model([architecture], config))
                swa = [i for i in range(config.num_hidden_layers) if i not in full]
                self.assertEqual(
                    get_hybrid_layer_ids([architecture], config), (swa, full)
                )

    def test_layer_types_without_a_sliding_full_mix_are_not_hybrid_swa(self):
        cases = {
            "no window": (None, ["sliding_attention", "full_attention"]),
            "all full": (4096, ["full_attention"] * 2),
            "all sliding": (4096, ["sliding_attention"] * 2),
            "other kinds": (4096, ["sliding_attention", "linear_attention"]),
            "fewer than the layers": (4096, ["sliding_attention"]),
        }
        for name, (sliding_window, layer_types) in cases.items():
            with self.subTest(name):
                config = SimpleNamespace(
                    num_hidden_layers=2,
                    sliding_window=sliding_window,
                    layer_types=layer_types,
                )
                self.assertFalse(is_hybrid_swa_model(["LlamaForCausalLM"], config))
                self.assertEqual(
                    get_hybrid_layer_ids(["LlamaForCausalLM"], config), (None, None)
                )

    def test_listed_architectures_keep_their_own_rule(self):
        config = SimpleNamespace(
            num_hidden_layers=2,
            sliding_window=4096,
            layer_types=["sliding_attention", "full_attention"],
        )
        self.assertTrue(is_hybrid_swa_model(["Gemma4ForCausalLM"], config))
        self.assertFalse(is_layer_types_hybrid_swa_model(["Gemma4ForCausalLM"], config))
        self.assertTrue(is_layer_types_hybrid_swa_model(["Gemma3ForCausalLM"], config))


class TestEmbeddingGemmaConfig(CustomTestCase):
    def test_does_not_misclassify_causal_gemma3(self):
        config = SimpleNamespace(
            model_type="gemma3_text", use_bidirectional_attention=False
        )
        self.assertFalse(is_embedding_gemma(config))


class TestDraftModelConfig(CustomTestCase):
    def _mlu_draft_config(self, requested_method, *, fp8_checkpoint=False):
        with TemporaryDirectory() as checkpoint:
            config = LlamaConfig(
                architectures=["LlamaForCausalLMEagle3"], dtype="bfloat16"
            )
            if fp8_checkpoint:
                config.quantization_config = {
                    "quant_method": "fp8",
                    "activation_scheme": "dynamic",
                }
            config.save_pretrained(checkpoint)
            args = ServerArgs(
                model_path=checkpoint,
                device="mlu",
                speculative_algorithm="EAGLE3",
                speculative_draft_model_quantization=requested_method,
            )
            handle_missing_default_values(args)
            return ModelConfig.from_server_args(args, is_draft_model=True)

    def test_mlu_rejects_quantized_draft(self):
        for method, fp8_checkpoint in (("fp8", False), (None, True)):
            with self.subTest(method=method, fp8_checkpoint=fp8_checkpoint):
                with self.assertRaisesRegex(NotImplementedError, "draft.*fp8"):
                    self._mlu_draft_config(method, fp8_checkpoint=fp8_checkpoint)

    def test_mlu_accepts_explicitly_unquantized_draft(self):
        self.assertIsNone(self._mlu_draft_config("unquant").quantization)

    def test_draft_is_hybrid_swa_only_by_the_listed_rules(self):
        """FROZEN_KV_MTP gives its draft a single-pool dummy config, so a draft
        whose layer_types mix sliding and full layers keeps one KV pool."""
        text_config = SimpleNamespace(
            num_hidden_layers=4,
            sliding_window=512,
            layer_types=["sliding_attention"] * 3 + ["full_attention"],
        )
        cases = [
            # (architecture, is_draft_model, is_hybrid_swa, is_layer_types_hybrid_swa)
            ("Gemma4AssistantForCausalLM", False, True, True),
            ("Gemma4AssistantForCausalLM", True, False, False),
            ("Gemma4ForCausalLM", True, True, False),
        ]
        for architecture, is_draft_model, hybrid, layer_types_hybrid in cases:
            with self.subTest(architecture=architecture, is_draft_model=is_draft_model):
                config = object.__new__(ModelConfig)
                config.is_draft_model = is_draft_model
                config.disable_hybrid_swa_memory = False
                config.hf_config = SimpleNamespace(architectures=[architecture])
                config.hf_text_config = text_config
                with mock.patch.object(
                    ModelConfig, "_detect_attention_sinks", return_value=False
                ):
                    config._derive_hybrid_model()
                self.assertEqual(config.is_hybrid_swa, hybrid)
                self.assertEqual(config.is_layer_types_hybrid_swa, layer_types_hybrid)

    def test_qwen4_exp_spec_hidden_size_keeps_hc_width(self):
        """Qwen4-Exp's MTP draft consumes the hc-flattened target stream,
        so spec_hidden_size must stay hidden_size * hc_mult; hy_v4 collapses
        first for its draft but hands pipeline stages the flattened streams."""
        hidden_size, hc_mult = 2560, 4
        self.assertEqual(Qwen4ExpTextConfig(hc_count=hc_mult).hc_mult, hc_mult)
        for arch in ("Qwen4ExpForConditionalGeneration", "Qwen4ExpForCausalLMMTP"):
            hf_config = SimpleNamespace(architectures=[arch])
            self.assertEqual(
                resolve_spec_hidden_size(
                    hf_config=hf_config, hidden_size=hidden_size, hc_mult=hc_mult
                ),
                (hidden_size * hc_mult, hidden_size * hc_mult),
            )
        for arch in ("HYV4ForCausalLM", "HYV4VLForConditionalGeneration"):
            hy_v4 = SimpleNamespace(architectures=[arch])
            self.assertEqual(
                resolve_spec_hidden_size(
                    hf_config=hy_v4, hidden_size=hidden_size, hc_mult=hc_mult
                ),
                (hidden_size, hidden_size * hc_mult),
            )

    def test_native_ling_dspark_draft_drops_inherited_quantization(self):
        for arch in ("LingV3ForCausalLMDSparkMLA", "DSparkDraftModel"):
            with self.subTest(arch=arch):
                config = object.__new__(ModelConfig)
                config.is_draft_model = True
                config.speculative_algorithm = "DSPARK"
                config.is_draft_quantization_explicit = False
                config.quantization = "fp8"
                text = BailingHybridConfig(num_hidden_layers=42, layer_group_size=6)
                original = text.to_dict()
                config.hf_text_config = text
                config.hf_config = SimpleNamespace(
                    architectures=["BailingMoeV3VLForConditionalGeneration"],
                    text_config=text,
                    quantization_config={"quant_method": "fp8"},
                    dspark_bundle_format="namespaced_safetensors",
                    dspark_bundle_version=1,
                    dspark_config={
                        "architectures": [arch],
                        "attention_type": "mla",
                        "num_hidden_layers": 2,
                    },
                )
                config._config_draft_model()
                self.assertEqual(text.to_dict(), original)
                self.assertEqual(config.hf_config.architectures, [arch])
                native = arch == "LingV3ForCausalLMDSparkMLA"
                self.assertEqual(config.quantization, None if native else "fp8")
                self.assertEqual(
                    config.hf_config.quantization_config,
                    None if native else {"quant_method": "fp8"},
                )


class TestExternalModelConfig(CustomTestCase):
    def setUp(self):
        registry = mock.patch.dict(
            "sglang.srt.configs.model_config._MODEL_CONFIG_FACTORIES", clear=True
        )
        registry.start()
        self.addCleanup(registry.stop)

    def test_capabilities_are_available_during_construction(self):
        class ExternalArgs(ServerArgs):
            pass

        class ExternalConfig(ModelConfig):
            def _derive_multimodal_cuda_graph_support(self, enable_multimodal):
                super()._derive_multimodal_cuda_graph_support(enable_multimodal)
                self.is_multimodal_breakable_cuda_graph_supported = True

            def _derive_model_shapes(self):
                assert self.is_multimodal_breakable_cuda_graph_supported
                super()._derive_model_shapes()

        register_model_config_factory(
            ExternalArgs,
            lambda args, **kwargs: ExternalConfig(model_path=args.model_path),
        )
        with TemporaryDirectory() as checkpoint:
            LlamaConfig(
                architectures=["LlamaForCausalLM"],
                hidden_size=16,
                intermediate_size=32,
                num_attention_heads=2,
                num_hidden_layers=2,
                vocab_size=128,
            ).save_pretrained(checkpoint)
            ordinary = ModelConfig.from_server_args(ServerArgs(model_path=checkpoint))
            external = ModelConfig.from_server_args(ExternalArgs(model_path=checkpoint))
        self.assertIs(type(ordinary), ModelConfig)
        self.assertFalse(ordinary.is_multimodal_breakable_cuda_graph_supported)
        self.assertIs(type(external), ExternalConfig)
        self.assertTrue(external.is_multimodal_breakable_cuda_graph_supported)


class TestDecisionCheckpointConfig(CustomTestCase):
    _JOINT_V3 = {
        "version": 3,
        "template": "joint-question-inline-readout-v1",
        "marker": "<|fim_suffix|>",
        "readout_offset": 0,
        "max_questions": None,
        "max_length": None,
        "usage": "nonpadding_joint_sequence_including_template_and_image_positions",
    }
    _JOINT_V4 = {
        "version": 4,
        "template": "joint-chunked-readout-v1",
        "marker": "<|fim_suffix|>",
        "separator": "<|fim_middle|>",
        "readout_offset": 0,
        "max_questions": None,
        "max_length": None,
        "usage": "nonpadding_joint_sequence_including_template_and_image_positions",
    }

    def _checkpoint(
        self,
        directory,
        *,
        tie_word_embeddings=False,
        joint=None,
        **decision,
    ):
        Qwen3_5Config(
            architectures=["Qwen3_5Model"],
            tie_word_embeddings=tie_word_embeddings,
            text_config={"tie_word_embeddings": tie_word_embeddings},
        ).save_pretrained(directory)
        decision = {
            "format_version": 1,
            "codes": ["A"],
            "token_ids": [32],
            "temperature": 1.0,
            **decision,
        }
        with open(os.path.join(directory, "decision_config.json"), "w") as f:
            json.dump(decision, f)
        if joint is not None:
            with open(os.path.join(directory, "joint_config.json"), "w") as f:
                json.dump(joint, f)

    def test_attention_mode_reaches_the_text_config(self):
        """A noncausal decision checkpoint must not be served with causal full attention."""
        for decision, causal in (
            ({}, True),
            ({"attention_mode": "noncausal_full_attention"}, False),
        ):
            with self.subTest(decision=decision), TemporaryDirectory() as checkpoint:
                self._checkpoint(checkpoint, **decision)
                config = ModelConfig(model_path=checkpoint)
                self.assertEqual(
                    config.hf_config.architectures, ["Qwen3_5ForConditionalGeneration"]
                )
                if causal:
                    self.assertFalse(hasattr(config.hf_text_config, "is_causal"))
                else:
                    self.assertIs(config.hf_text_config.is_causal, False)

    def test_format_version_2_loads_protocol_v3_and_v4_and_unties_lm_head(self):
        """Protocol v3 and v4 checkpoints load joint_config and untie tied backbones."""
        for name, joint in (("v3", self._JOINT_V3), ("v4", self._JOINT_V4)):
            with self.subTest(protocol=name), TemporaryDirectory() as checkpoint:
                self._checkpoint(
                    checkpoint,
                    tie_word_embeddings=True,
                    joint=joint,
                    format_version=2,
                    attention_mode="noncausal_full_attention",
                    temperature=1.35,
                )
                config = ModelConfig(model_path=checkpoint)
                self.assertEqual(config.decision_config["joint_config"], joint)
                self.assertIs(config.hf_text_config.is_causal, False)
                self.assertIs(config.hf_config.tie_word_embeddings, False)
                self.assertIs(config.hf_text_config.tie_word_embeddings, False)

    def test_unsupported_decision_fields_are_refused(self):
        """Unsupported format versions, fields, protocols, or bounds must fail closed."""
        cases = (
            ("bad_attention", {"attention_mode": "bidirectional"}, None),
            ("bad_pooling", {"pooling": "mean"}, None),
            ("bad_version", {"format_version": 3}, None),
            ("bool_version", {"format_version": True}, None),
            (
                "v2_causal",
                {"format_version": 2, "attention_mode": "causal"},
                self._JOINT_V3,
            ),
            (
                "v2_missing_joint",
                {"format_version": 2, "attention_mode": "noncausal_full_attention"},
                None,
            ),
            (
                "v2_unknown_protocol",
                {"format_version": 2, "attention_mode": "noncausal_full_attention"},
                {**self._JOINT_V4, "version": 5},
            ),
            (
                "v2_extra_joint_key",
                {"format_version": 2, "attention_mode": "noncausal_full_attention"},
                {**self._JOINT_V4, "unexpected": 1},
            ),
            (
                "v2_missing_separator",
                {"format_version": 2, "attention_mode": "noncausal_full_attention"},
                {k: v for k, v in self._JOINT_V4.items() if k != "separator"},
            ),
            ("zero_temp", {"temperature": 0}, None),
            ("bool_temp", {"temperature": True}, None),
            ("nan_temp", {"temperature": float("nan")}, None),
            ("dup_codes", {"codes": ["A", "A"], "token_ids": [32, 33]}, None),
            ("dup_ids", {"codes": ["A", "B"], "token_ids": [32, 32]}, None),
            ("bool_id", {"codes": ["A"], "token_ids": [True]}, None),
            ("len_mismatch", {"codes": ["A", "B"], "token_ids": [32]}, None),
        )
        for name, decision, joint in cases:
            with self.subTest(case=name), TemporaryDirectory() as checkpoint:
                self._checkpoint(checkpoint, joint=joint, **decision)
                with self.assertRaisesRegex(ValueError, "is not supported"):
                    load_decision_config(checkpoint, None)

        with TemporaryDirectory() as checkpoint:
            self._checkpoint(checkpoint, token_ids=[9999999])
            with self.assertRaisesRegex(ValueError, "token_ids"):
                ModelConfig(model_path=checkpoint)

    def test_decision_readout_validates_shape_and_skips_missing_lm_head(self):
        from sglang.srt.models.qwen3_5 import Qwen3_5ForConditionalGeneration

        with TemporaryDirectory() as checkpoint:
            self._checkpoint(checkpoint, codes=["A", "B"], token_ids=[1, 3])
            save_file(
                {"weight": torch.zeros((1, 4), dtype=torch.bfloat16)},
                os.path.join(checkpoint, "readout.safetensors"),
            )
            fake_lm_head = SimpleNamespace(
                org_vocab_size=8,
                embedding_dim=4,
                weight=torch.zeros((8, 4), dtype=torch.bfloat16),
                weight_loader=mock.Mock(),
            )
            model = SimpleNamespace(lm_head=fake_lm_head)
            with (
                mock.patch(
                    "sglang.srt.models.qwen3_5.get_model",
                    return_value=SimpleNamespace(model_path=checkpoint, revision=None),
                ),
                self.assertRaisesRegex(ValueError, "readout.safetensors weight shape"),
            ):
                Qwen3_5ForConditionalGeneration._load_decision_readout(model)

            save_file(
                {"weight": torch.ones((2, 4), dtype=torch.bfloat16)},
                os.path.join(checkpoint, "readout.safetensors"),
            )
            with mock.patch(
                "sglang.srt.models.qwen3_5.get_model",
                return_value=SimpleNamespace(model_path=checkpoint, revision=None),
            ):
                Qwen3_5ForConditionalGeneration._load_decision_readout(model)
            fake_lm_head.weight_loader.assert_called_once()
            loaded_head = fake_lm_head.weight_loader.call_args.args[1]
            self.assertEqual(tuple(loaded_head.shape), (8, 4))
            self.assertEqual(loaded_head[1].sum().item(), 4.0)
            self.assertEqual(loaded_head[3].sum().item(), 4.0)
            self.assertEqual(loaded_head[0].sum().item(), 0.0)

        embed_param = torch.nn.Parameter(torch.zeros((8, 4), dtype=torch.bfloat16))
        encoder_only_model = SimpleNamespace(
            named_parameters=lambda remove_duplicate=False: [
                ("model.embed_tokens.weight", embed_param)
            ],
            is_unused_checkpoint_weight=Qwen3_5ForConditionalGeneration.is_unused_checkpoint_weight,
            visual=None,
            config=SimpleNamespace(tie_word_embeddings=False),
            pp_group=SimpleNamespace(is_last_rank=True),
            lm_head=None,
            pooler=None,
            _load_decision_readout=mock.Mock(
                side_effect=AssertionError("must skip readout when lm_head is None")
            ),
        )
        loaded = Qwen3_5ForConditionalGeneration.load_weights(
            encoder_only_model,
            [
                (
                    "language_model.embed_tokens.weight",
                    torch.ones((8, 4), dtype=torch.bfloat16),
                )
            ],
        )
        encoder_only_model._load_decision_readout.assert_not_called()
        self.assertNotIn("lm_head.weight", loaded)

    def test_noncausal_decision_checkpoint_rejects_aiter_and_allows_triton(self):
        from sglang.srt.arg_groups.attention_hook import (
            handle_attention_backend_compatibility,
        )
        from sglang.srt.runtime_context import override_platform
        from sglang.srt.server_args import ServerArgs

        with TemporaryDirectory() as checkpoint:
            self._checkpoint(
                checkpoint,
                format_version=2,
                attention_mode="noncausal_full_attention",
                joint=self._JOINT_V3,
            )
            model_config = ModelConfig(model_path=checkpoint)

        rocm_platform = dict(
            is_hip=True,
            is_cuda=False,
            is_mlu=False,
            is_sail=False,
            is_hopper_with_cuda_12_3=False,
            is_sm100=False,
        )
        for backend in (None, "aiter"):
            with (
                self.subTest(backend=backend),
                override_platform(**rocm_platform),
            ):
                args = ServerArgs(model_path=checkpoint, attention_backend=backend)
                args._model_config = model_config
                with self.assertRaisesRegex(ValueError, "aiter.*triton"):
                    handle_attention_backend_compatibility(args)

        with override_platform(**rocm_platform):
            args = ServerArgs(model_path=checkpoint, attention_backend="triton")
            args._model_config = model_config
            handle_attention_backend_compatibility(args)


class TestDefaultContextLength(CustomTestCase):
    """The default context sizes one window, never the document."""

    @staticmethod
    def _context(window, page_tokens=8000):
        return UocrDocumentConfig(
            uocr_doc_split=True,
            uocr_doc_page_window=window,
            uocr_max_page_tokens=page_tokens,
        ).default_context_length()

    def test_longest_window_keeps_its_full_output_budget(self):
        """A window whose pages all write MAX_PAGE_TOKENS must not be cut short
        by the derived context (doc_split caps its completion by the context)."""
        for window in (1, 2, 6, 10):
            context = self._context(window)
            capacity = doc_split.completion_capacity(
                context_length=context, image_mode="gundam", input_pages=window + 1
            )
            self.assertGreaterEqual(capacity, window * 8000, window)
            self.assertLess(context, 131072, window)

    def test_window_ask_fits_the_context_with_its_costliest_pages(self):
        """Input at the per-page worst case plus the asked max_new_tokens must
        fit the derived context, or the tokenizer truncates the window."""
        for window in (1, 2, 6, 10):
            context = self._context(window)
            capacity = doc_split.completion_capacity(
                context_length=context, image_mode="gundam", input_pages=window + 1
            )
            ask = min(
                capacity,
                doc_split.window_output_cap(own_pages=window, max_page_tokens=8000),
            )
            worst_input = (window + 1) * MAX_PAGE_PROMPT_TOKENS + 64
            self.assertLessEqual(ask + worst_input, context, window)
            self.assertGreaterEqual(ask, window * 8000, window)


class TestNemotronLabsDiffusionConfig(CustomTestCase):
    def test_native_config_does_not_execute_checkpoint_code(self):
        with TemporaryDirectory() as directory:
            payload = {
                "model_type": "nemotron_labs_diffusion",
                "architectures": ["NemotronLabsDiffusionModel"],
                "auto_map": {"AutoConfig": "not_installed.Config"},
                "rope_scaling": {
                    "type": "yarn",
                    "factor": 16,
                    "original_max_position_embeddings": 16384,
                },
            }
            with open(os.path.join(directory, "config.json"), "w") as f:
                json.dump(payload, f)
            config = get_config(directory, trust_remote_code=False)
            self.assertIsInstance(config, NemotronLabsDiffusionConfig)
            self.assertEqual(config.rope_parameters["rope_type"], "yarn")
            self.assertNotIn("type", config.rope_parameters)


if __name__ == "__main__":
    unittest.main()
