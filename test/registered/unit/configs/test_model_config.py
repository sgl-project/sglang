"""Unit tests for model configuration."""

import json
import os
import string
import unittest
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import mock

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
    @staticmethod
    def _answer_codes(count: int = 255):
        return (
            list(string.ascii_uppercase)
            + [a + b for a in string.ascii_uppercase for b in string.ascii_uppercase]
        )[:count]

    def _checkpoint(self, directory, **decision):
        Qwen3_5Config(architectures=["Qwen3_5Model"]).save_pretrained(directory)
        decision = dict(decision)
        format_version = decision.setdefault("format_version", 1)
        if format_version == 2:
            decision.setdefault("codes", self._answer_codes())
            decision.setdefault("token_ids", list(range(32, 32 + 255)))
        else:
            decision.setdefault("codes", ["A"])
            decision.setdefault("token_ids", [32])
        decision.setdefault("temperature", 1.0)
        with open(os.path.join(directory, "decision_config.json"), "w") as f:
            json.dump(decision, f)

    def _joint_config(self, directory, **updates):
        protocol = {
            "version": 4,
            "template": "joint-chunked-readout-v1",
            "marker": "<|fim_suffix|>",
            "separator": "<|fim_middle|>",
            "readout_offset": 0,
            "max_questions": None,
            "max_length": None,
            "usage": "nonpadding_joint_sequence_including_template_and_image_positions",
            **updates,
        }
        with open(os.path.join(directory, "joint_config.json"), "w") as f:
            json.dump(protocol, f)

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

    def test_unsupported_decision_fields_are_refused(self):
        """An attention mode or pooling the server does not honor must not be served."""
        for decision in ({"attention_mode": "bidirectional"}, {"pooling": "mean"}):
            with self.subTest(decision=decision), TemporaryDirectory() as checkpoint:
                self._checkpoint(checkpoint, **decision)
                with self.assertRaisesRegex(ValueError, "is not supported"):
                    load_decision_config(checkpoint, None)

    def test_joint_protocol_makes_a_v2_checkpoint_non_causal(self):
        """The marker-readout format is served only with its declared protocol."""
        with TemporaryDirectory() as checkpoint:
            self._checkpoint(
                checkpoint,
                format_version=2,
                attention_mode="noncausal_full_attention",
            )
            self._joint_config(checkpoint)
            config = ModelConfig(model_path=checkpoint)
        self.assertIs(config.hf_text_config.is_causal, False)

    def test_v2_checkpoint_requires_a_supported_joint_protocol(self):
        with TemporaryDirectory() as checkpoint:
            self._checkpoint(
                checkpoint,
                format_version=2,
                attention_mode="noncausal_full_attention",
            )
            with self.assertRaisesRegex(ValueError, "requires joint_config.json"):
                load_decision_config(checkpoint, None)
        with TemporaryDirectory() as checkpoint:
            self._checkpoint(
                checkpoint,
                format_version=2,
                attention_mode="noncausal_full_attention",
            )
            self._joint_config(checkpoint, marker="<|wrong|>")
            with self.assertRaisesRegex(ValueError, "protocol-v4 declaration"):
                load_decision_config(checkpoint, None)

    def test_v2_checkpoint_rejects_empty_code_and_boolean_temperature(self):
        """Reject an unusable answer label or a JSON boolean acting as a number."""
        for override, message in (
            ({"codes": [""] + self._answer_codes()[1:]}, "uppercase answer codes"),
            ({"temperature": True}, "temperature must be positive"),
        ):
            with self.subTest(field=next(iter(override))), TemporaryDirectory() as path:
                self._checkpoint(
                    path,
                    format_version=2,
                    attention_mode="noncausal_full_attention",
                    **override,
                )
                self._joint_config(path)
                with self.assertRaisesRegex(ValueError, message):
                    load_decision_config(path, None)

    def test_v2_checkpoint_requires_exactly_255_codes(self):
        with TemporaryDirectory() as checkpoint:
            self._checkpoint(
                checkpoint,
                format_version=2,
                attention_mode="noncausal_full_attention",
                codes=self._answer_codes(254),
                token_ids=list(range(32, 32 + 254)),
            )
            self._joint_config(checkpoint)
            with self.assertRaisesRegex(ValueError, "requires 255 unique"):
                load_decision_config(checkpoint, None)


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
