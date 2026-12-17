"""Unit tests for model configuration."""

import json
import os
import string
import unittest
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import mock

from tokenizers import Tokenizer
from tokenizers.models import WordLevel
from transformers import (
    Cohere2Config,
    Gemma2Config,
    Gemma3TextConfig,
    LlamaConfig,
    Qwen3_5Config,
)

from sglang.srt.arg_groups.overrides import resolution_result
from sglang.srt.configs.bailing_hybrid import BailingHybridConfig
from sglang.srt.configs.model_config import (
    ModelConfig,
    get_hybrid_layer_ids,
    is_embedding_gemma,
    is_hybrid_swa_model,
    is_layer_types_hybrid_swa_model,
    load_decision_config,
    register_model_config_factory,
)
from sglang.srt.configs.multi_vector_encoder import (
    load_multi_vector_encoder,
    prepare_multi_vector_prompt,
)
from sglang.srt.configs.nemotron_labs_diffusion import NemotronLabsDiffusionConfig
from sglang.srt.configs.olmo3 import Olmo3Config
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
    def _checkpoint(self, directory, **decision):
        Qwen3_5Config(architectures=["Qwen3_5Model"]).save_pretrained(directory)
        decision = {"format_version": 1, "codes": ["A"], "token_ids": [32], **decision}
        with open(os.path.join(directory, "decision_config.json"), "w") as f:
            json.dump(decision, f)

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


class TestMultiVectorEncoderConfig(CustomTestCase):
    """A bare Qwen3_5Model exported as a Sentence Transformers MultiVectorEncoder,
    shaped like perplexity-ai/pplx-embed-v2-late-0.6b."""

    # Full attention every second layer, though the checkpoint declares an interval of 4.
    LAYER_TYPES = ["linear_attention", "full_attention"] * 2
    DECISION = {"format_version": 1, "codes": ["A"], "token_ids": [32]}

    def _checkpoint(
        self,
        directory,
        *,
        model_type="MultiVectorEncoder",
        layer_types=LAYER_TYPES,
        dense_bias=False,
        skiplist_tasks=("document",),
        max_seq_length=None,
        edit=None,
    ):
        Qwen3_5Config(
            architectures=["Qwen3_5Model"],
            text_config={
                "hidden_size": 64,
                "num_hidden_layers": len(layer_types),
                "layer_types": layer_types,
                "full_attention_interval": 4,
                "is_causal": False,
            },
        ).save_pretrained(directory)
        files = {
            "config_sentence_transformers.json": {
                "model_type": model_type,
                "prompts": {"query": "[Q] ", "document": "[D] "},
                "default_prompt_name": None,
            },
            "modules.json": [
                {
                    "path": "",
                    "type": "sentence_transformers.base.modules.transformer.Transformer",
                },
                {
                    "path": "1_Dense",
                    "type": "sentence_transformers.base.modules.dense.Dense",
                },
                {
                    "path": "2_MultiVectorMask",
                    "type": "sentence_transformers.multi_vector_encoder.modules.MultiVectorMask",
                },
                {
                    "path": "3_Normalize",
                    "type": "sentence_transformers.base.modules.Normalize",
                },
            ],
            "sentence_bert_config.json": {
                "query_length": 1024,
                "document_length": 4096,
                "query_expansion": None,
                **(
                    {} if max_seq_length is None else {"max_seq_length": max_seq_length}
                ),
            },
            "tokenizer_config.json": {"model_max_length": 262144},
            "1_Dense/config.json": {
                "in_features": 64,
                "out_features": 128,
                "bias": dense_bias,
                "activation_function": "torch.nn.modules.linear.Identity",
                "use_residual": False,
            },
            "2_MultiVectorMask/config.json": {
                "skiplist_words": list(string.punctuation),
                "skiplist_tasks": list(skiplist_tasks),
                "keep_only_token_ids": None,
            },
        }
        if edit is not None:
            filename, key, value = edit
            files[filename][key] = value
        for name, content in files.items():
            os.makedirs(os.path.dirname(os.path.join(directory, name)), exist_ok=True)
            with open(os.path.join(directory, name), "w") as f:
                json.dump(content, f)
        vocab = {word: i for i, word in enumerate([*string.punctuation, "[UNK]", "a"])}
        tokenizer = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
        tokenizer.add_special_tokens(["[Q] ", "[D] "])
        tokenizer.save(os.path.join(directory, "tokenizer.json"))

    def test_export_is_served_as_a_text_only_token_embedder(self):
        """It must load as its own embedding model, text only, with full attention
        on the layers its layer_types name rather than every fourth layer."""
        with TemporaryDirectory() as checkpoint:
            self._checkpoint(checkpoint)
            config = ModelConfig(model_path=checkpoint)
        self.assertEqual(config.hf_config.architectures, ["PplxEmbedV2LateModel"])
        self.assertFalse(config.is_generation)
        self.assertTrue(config.embedding_model_spec.auto_enable_embedding)
        self.assertTrue(config.embedding_model_spec.supports_token_embeddings)
        self.assertFalse(config.is_multimodal)
        self.assertFalse(config.model_is_mrope)
        self.assertEqual(config.hf_text_config.full_attention_layer_ids, [1, 3])

    def test_served_in_bfloat16_as_one_uncached_prefill_per_prompt(self):
        """dtype auto must not serve the FP32 checkpoint in float16, where pplx-embed-v1
        returns NaN; a cached prefix or a prefill chunk would see part of the prompt."""
        # Resolution writes environment defaults that later tests must not see.
        with TemporaryDirectory() as checkpoint, mock.patch.dict(os.environ):
            self._checkpoint(checkpoint)
            # Host-independent resolution: CPU runners have no accelerator to detect.
            server_args = ServerArgs(model_path=checkpoint, device="cuda")
            server_args.resolve_once()
        for field, value in (
            ("dtype", "bfloat16"),
            ("is_embedding", True),
            ("disable_radix_cache", True),
            ("chunked_prefill_size", -1),
        ):
            self.assertEqual(resolution_result(server_args, field), value, field)

    def test_rocm_prefills_with_a_bidirectional_backend(self):
        """ROCm's default aiter backend, like wave, prefills causally whatever the layer
        asks, which would silently make the full attention causal."""
        for attention_backend in (None, "aiter", "wave"):
            with (
                self.subTest(attention_backend=attention_backend),
                TemporaryDirectory() as checkpoint,
                mock.patch.dict(os.environ),
                mock.patch(
                    "sglang.srt.arg_groups.model_overrides.pplx_embed_v2_late.get_platform",
                    return_value=SimpleNamespace(is_hip=True),
                ),
            ):
                self._checkpoint(checkpoint)
                server_args = ServerArgs(
                    model_path=checkpoint,
                    device="cuda",
                    attention_backend=attention_backend,
                )
                if attention_backend is not None:
                    with self.assertRaisesRegex(ValueError, "bidirectional"):
                        server_args.resolve_once()
                    continue
                server_args.resolve_once()
                self.assertEqual(
                    resolution_result(server_args, "attention_backend"), "triton"
                )

    def test_prompt_is_cut_where_the_reference_cuts_it(self):
        """A query, a document and an unmarked prompt are each cut to the reference's
        length for their task, marker included; an image request is refused."""
        word = 33  # Any id but a marker's.
        for max_seq_length, untasked_length in ((None, 262144), (2000, 2000)):
            with TemporaryDirectory() as checkpoint:
                self._checkpoint(checkpoint, max_seq_length=max_seq_length)
                spec = load_multi_vector_encoder(checkpoint, None)
            for prompt, kept in (
                ([spec.query_token_id] + [word] * 1100, 1024),
                ([spec.document_token_id] + [word] * 4100, 4096),
                ([word] * (untasked_length + 10), untasked_length),
            ):
                with self.subTest(max_seq_length=max_seq_length, first=prompt[0]):
                    cut = prepare_multi_vector_prompt(
                        spec, input_ids=prompt, has_non_text_input=False
                    )
                    self.assertEqual(cut, prompt[:kept])
        with self.assertRaisesRegex(ValueError, "text only"):
            prepare_multi_vector_prompt(
                spec, input_ids=[spec.document_token_id, word], has_non_text_input=True
            )

    def test_other_bare_qwen3_5_checkpoints_keep_their_architecture(self):
        """A decision readout or another Sentence Transformers export is not this model."""
        for model_type, decision, architecture in (
            ("SentenceTransformer", False, "Qwen3_5Model"),
            ("MultiVectorEncoder", True, "Qwen3_5ForConditionalGeneration"),
        ):
            with self.subTest(model_type=model_type, decision=decision):
                with TemporaryDirectory() as checkpoint:
                    self._checkpoint(checkpoint, model_type=model_type)
                    if decision:
                        path = os.path.join(checkpoint, "decision_config.json")
                        with open(path, "w") as f:
                            json.dump(self.DECISION, f)
                    config = ModelConfig(model_path=checkpoint)
                self.assertEqual(config.hf_config.architectures, [architecture])
                self.assertIsNone(config.multi_vector_encoder)

    def test_unsupported_exports_are_refused(self):
        """An export whose head or layer layout the server does not reproduce must not be served."""
        for variant in (
            {"dense_bias": True},
            {"skiplist_tasks": ("query", "document")},
            {"layer_types": ["linear_attention", "full_attention", "full_attention"]},
        ):
            with self.subTest(variant=variant), TemporaryDirectory() as checkpoint:
                self._checkpoint(checkpoint, **variant)
                with self.assertRaises(ValueError):
                    load_multi_vector_encoder(checkpoint, None)

    def test_incomplete_exports_are_refused_by_name(self):
        """An export missing its prompts or its text config is refused with an error
        that names the entry, not a KeyError."""
        for filename, key in (
            ("config_sentence_transformers.json", "prompts"),
            ("config.json", "text_config"),
        ):
            with self.subTest(key=key), TemporaryDirectory() as checkpoint:
                self._checkpoint(checkpoint)
                path = os.path.join(checkpoint, filename)
                with open(path) as f:
                    content = json.load(f)
                del content[key]
                with open(path, "w") as f:
                    json.dump(content, f)
                with self.assertRaisesRegex(ValueError, key):
                    load_multi_vector_encoder(checkpoint, None)

    def test_settings_the_server_does_not_reproduce_stop_startup(self):
        """Pipeline parallelism and each export setting the served head would silently
        ignore must stop startup, each with its own error."""
        token_pooling = {
            "path": "3_HierarchicalTokenPooling",
            "type": "sentence_transformers.multi_vector_encoder.modules.HierarchicalTokenPooling",
        }
        for edit, pp_size, error in (
            (None, 2, "--pp-size 1"),
            (
                ("config_sentence_transformers.json", "default_prompt_name", "query"),
                1,
                "default_prompt_name",
            ),
            (
                (
                    "sentence_bert_config.json",
                    "query_expansion",
                    {"strategy": "fixed", "attend": False, "length": 32},
                ),
                1,
                "query expansion",
            ),
            (("modules.json", 3, token_pooling), 1, "MultiVectorMask and Normalize"),
            (
                ("2_MultiVectorMask/config.json", "keep_only_token_ids", [0]),
                1,
                "documents alone",
            ),
            (
                (
                    "1_Dense/config.json",
                    "activation_function",
                    "torch.nn.modules.activation.Tanh",
                ),
                1,
                "activation or residual",
            ),
        ):
            with (
                self.subTest(error=error),
                TemporaryDirectory() as checkpoint,
                mock.patch.dict(os.environ),
            ):
                self._checkpoint(checkpoint, edit=edit)
                with self.assertRaisesRegex(ValueError, error):
                    ServerArgs(
                        model_path=checkpoint, device="cuda", pp_size=pp_size
                    ).resolve_once()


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
