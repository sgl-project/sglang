import os
import tempfile
import unittest
from contextlib import ExitStack
from itertools import product
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.arg_groups.model_override_base import resolving_view
from sglang.srt.arg_groups.overrides import declare_resolution, resolution_result
from sglang.srt.arg_groups.platform_hook import (
    handle_mlu_backends,
    handle_mlu_graph_backend_compatibility,
)
from sglang.srt.arg_groups.speculative_hook import handle_speculative_decoding
from sglang.srt.environ import envs
from sglang.srt.model_executor.cuda_graph_config import Backend, CudaGraphConfig
from sglang.srt.platforms.mlu import MluSRTPlatform
from sglang.srt.runtime_context import override_platform
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_mlu_ci
from sglang.test.test_utils import CustomTestCase

register_mlu_ci(est_time=12, suite="extra-test-1-mlu")


def _apply_model_defaults(args, **defaults):
    handle_mlu_backends(args)
    declare_resolution(args, "test_model_defaults", **defaults)


def _graph_config(decode="full"):
    return CudaGraphConfig.from_dict(
        {"decode": {"backend": decode}, "prefill": {"backend": "breakable"}}
    )


def _dense_draft():
    draft = SimpleNamespace(architectures=["LlamaForCausalLM"])
    return patch("sglang.srt.hf_transformers.get_config", return_value=draft)


class TestMLUSpeculativeArgs(CustomTestCase):
    """Native speculative graphs and eager fallbacks on MLU."""

    def setUp(self):
        super().setUp()
        self.enterContext(
            patch(
                "sglang.srt.arg_groups.speculative_hook.current_platform",
                MluSRTPlatform(),
            )
        )
        # CPU CI sets SGLANG_ENABLE_ASYNC_ASSERT=true, which disables MLU graphs.
        self.enterContext(envs.SGLANG_ENABLE_ASYNC_ASSERT.override(False))

    @staticmethod
    def _make_args(model_arch="Qwen2ForCausalLM", **fields):
        fields.setdefault("cuda_graph_config", CudaGraphConfig())
        args = ServerArgs(model_path="unused", device="mlu", **fields)
        args._model_config = SimpleNamespace(
            hf_config=SimpleNamespace(architectures=[model_arch])
        )
        return args

    def test_speculative_defaults(self):
        for model_arch, algorithm, steps in (
            ("Qwen2ForCausalLM", "EAGLE", 3),
            ("LlamaForCausalLM", "EaGlE3", 5),
            ("LlamaForCausalLM", "standalone", 3),
        ):
            with self.subTest(model_arch=model_arch, algorithm=algorithm):
                args = self._make_args(
                    model_arch=model_arch, speculative_algorithm=algorithm
                )
                handle_mlu_backends(args)
                for field, expected in (
                    ("speculative_algorithm", algorithm.upper()),
                    ("speculative_eagle_topk", 1),
                    ("speculative_num_steps", steps),
                    ("speculative_num_draft_tokens", steps + 1),
                    ("disable_cuda_graph", False),
                    ("disable_overlap_schedule", False),
                ):
                    self.assertEqual(resolution_result(args, field), expected)
                graph = resolution_result(args, "cuda_graph_config")
                self.assertEqual(graph.decode.backend, Backend.FULL)
                self.assertEqual(graph.prefill.backend, Backend.DISABLED)
                self.assertEqual(args.cuda_graph_config.decode.backend, Backend.FULL)
                self.assertEqual(args.speculative_algorithm, algorithm)

    def test_triton_speculation_stays_eager(self):
        from sglang.srt.arg_groups.model_overrides.olmo2 import _olmo2_overrides

        # Both an explicit backend and a later model override must disable graphs
        # without changing the requested tree width or overlap scheduling.
        for model_default in (False, True):
            with self.subTest(model_default=model_default):
                args = self._make_args(
                    model_arch="Olmo2ForCausalLM",
                    attention_backend=None if model_default else "triton",
                    speculative_algorithm="EAGLE3",
                    speculative_eagle_topk=2,
                    speculative_num_steps=3,
                    speculative_num_draft_tokens=7,
                    speculative_draft_attention_backend="triton",
                )
                handle_mlu_backends(args)
                if model_default:
                    with override_platform(is_cuda=False):
                        defaults = _olmo2_overrides(args, None)
                    self.assertEqual(defaults["attention_backend"], "triton")
                    declare_resolution(args, "test_model_defaults", **defaults)
                handle_mlu_graph_backend_compatibility(args)
                for field, expected in (
                    ("speculative_num_steps", 3),
                    ("speculative_num_draft_tokens", 7),
                    ("speculative_eagle_topk", 2),
                    ("disable_overlap_schedule", False),
                    ("disable_cuda_graph", True),
                ):
                    self.assertEqual(
                        resolution_result(args, field), expected, msg=field
                    )
                graph = resolution_result(args, "cuda_graph_config")
                self.assertEqual(graph.decode.backend, Backend.DISABLED)
                self.assertEqual(graph.prefill.backend, Backend.DISABLED)

    def test_speculative_graph_options_follow_model_backend_defaults(self):
        # The same graph-only settings are irrelevant to eager Triton speculation
        # but must still be rejected when the resolved native backend uses graphs.
        glue = envs.SGLANG_ENABLE_METADATA_GLUE_GRAPH
        dedup = envs.SGLANG_ENABLE_CUDA_GRAPH_DEDUP
        precarve = envs.SGLANG_ENABLE_GRAPH_POOL_PRECARVE
        for backend, flags, decode, error in (
            ("mlu", (glue,), "full", "METADATA_GLUE_GRAPH"),
            ("mlu", (dedup,), "full", "deduplication"),
            ("mlu", (), "breakable", "MLU decode graph.*full.*disabled"),
            ("triton", (glue, dedup, precarve), "breakable", None),
            ("mlu", (precarve,), "disabled", "pre-carve"),
            ("mlu", (dedup,), "disabled", "deduplication"),
        ):
            with (
                self.subTest(backend=backend, decode=decode, error=error),
                ExitStack() as stack,
            ):
                for flag in flags:
                    stack.enter_context(flag.override(True))
                args = self._make_args(
                    speculative_algorithm="STANDALONE",
                    cuda_graph_config=_graph_config(decode),
                )
                _apply_model_defaults(args, attention_backend=backend)
                if error is not None:
                    with self.assertRaisesRegex(ValueError, error):
                        handle_mlu_graph_backend_compatibility(args)
                else:
                    handle_mlu_graph_backend_compatibility(args)
                    graph = resolution_result(args, "cuda_graph_config")
                    self.assertEqual(graph.decode.backend, Backend.DISABLED)
                    self.assertEqual(graph.prefill.backend, Backend.DISABLED)

    def test_native_prefill_graph_is_independent_of_decode(self):
        for algorithm, decode, async_assert in (
            (None, "full", False),
            ("EAGLE3", "full", False),
            ("EAGLE3", "disabled", False),
            ("EAGLE3", "full", True),
        ):
            with (
                self.subTest(
                    algorithm=algorithm, decode=decode, async_assert=async_assert
                ),
                envs.SGLANG_ENABLE_ASYNC_ASSERT.override(async_assert),
            ):
                args = self._make_args(
                    attention_backend="mlu",
                    speculative_algorithm=algorithm,
                    cuda_graph_config=_graph_config(decode),
                )
                handle_mlu_backends(args)
                handle_mlu_graph_backend_compatibility(args)
                graph = resolving_view(args).cuda_graph_config
                if async_assert:
                    self.assertEqual(graph.decode.backend, Backend.DISABLED)
                    self.assertEqual(graph.prefill.backend, Backend.DISABLED)
                else:
                    self.assertEqual(graph, _graph_config(decode))

    def test_speculative_validation_uses_resolved_settings(self):
        for backend, defaults, error, message in (
            ("mlu", {"speculative_eagle_topk": 2}, ValueError, "topk=1"),
            (
                "mlu",
                {"speculative_draft_attention_backend": "triton"},
                ValueError,
                "same attention backend",
            ),
            ("triton", {"speculative_num_steps": 0}, ValueError, "positive num_steps"),
            (
                "triton",
                {
                    "prefill_attention_backend": "triton",
                    "decode_attention_backend": "mlu",
                    "speculative_eagle_topk": 2,
                },
                ValueError,
                "topk=1",
            ),
            (
                "triton",
                {"speculative_adaptive": True},
                NotImplementedError,
                "adaptive drafting",
            ),
            (
                "triton",
                {"speculative_draft_attention_backend": "mlu"},
                ValueError,
                "same attention backend",
            ),
            (
                "triton",
                {"enable_multi_layer_eagle": True},
                NotImplementedError,
                "multi-layer EAGLE",
            ),
        ):
            with self.subTest(backend=backend, defaults=defaults):
                args = self._make_args(speculative_algorithm="EAGLE")
                _apply_model_defaults(args, attention_backend=backend, **defaults)
                with self.assertRaisesRegex(error, message):
                    handle_speculative_decoding(args)

        # Also exercise an explicit argument without a model override.
        args = self._make_args(speculative_algorithm="EAGLE", speculative_num_steps=0)
        handle_mlu_backends(args)
        with self.assertRaisesRegex(ValueError, "positive num_steps"):
            handle_speculative_decoding(args)

    def _dsa_args(self, *, layers=1, **opts):
        opts.setdefault("model_arch", "GlmMoeDsaForCausalLM")
        opts.setdefault("speculative_algorithm", "NEXTN")
        args = self._make_args(**opts)
        args._model_config.dtype = torch.bfloat16
        hf = args._model_config.hf_config
        if layers is not None:
            hf.num_nextn_predict_layers = layers
        hf.index_topk = 2048
        handle_mlu_backends(args)
        return args

    def test_native_dsa_mtp(self):
        for model_arch, algorithm in (
            ("GlmMoeDsaForCausalLM", "NEXTN"),
            ("DeepseekV32ForCausalLM", "EAGLE"),
            ("DeepseekV3ForCausalLM", "EAGLE"),
        ):
            with self.subTest(model_arch=model_arch, algorithm=algorithm):
                args = self._dsa_args(
                    model_arch=model_arch,
                    speculative_algorithm=algorithm,
                    cuda_graph_config=_graph_config(),
                )
                handle_speculative_decoding(args)
                handle_mlu_graph_backend_compatibility(args)
                cfg = resolving_view(args)
                self.assertEqual(cfg.speculative_algorithm, "EAGLE")
                self.assertEqual(cfg.speculative_eagle_topk, 1)
                self.assertEqual(cfg.speculative_num_draft_tokens, 4)
                self.assertEqual(cfg.cuda_graph_config, _graph_config())

    def test_dsa_external_draft_backend(self):
        self.enterContext(_dense_draft())
        for algorithm, backend in product(
            ("EAGLE", "EAGLE3", "STANDALONE"), (None, "triton")
        ):
            with self.subTest(algorithm=algorithm, backend=backend):
                args = self._dsa_args(
                    layers=0,
                    speculative_algorithm=algorithm,
                    speculative_draft_model_path="external",
                    speculative_draft_attention_backend=backend,
                    cuda_graph_config=_graph_config(),
                )
                handle_speculative_decoding(args)
                handle_mlu_graph_backend_compatibility(args)
                cfg = resolving_view(args)
                self.assertEqual(cfg.attention_backend, "mlu")
                self.assertEqual(cfg.speculative_draft_attention_backend, backend)
                self.assertEqual(cfg.speculative_draft_model_revision, "main")
                graph = cfg.cuda_graph_config
                expected = (
                    (Backend.DISABLED, Backend.DISABLED)
                    if backend == "triton"
                    else (Backend.FULL, Backend.BREAKABLE)
                )
                self.assertEqual(
                    (graph.decode.backend, graph.prefill.backend), expected
                )

    def test_dsa_draft_rejections(self):
        self.enterContext(_dense_draft())
        # page_size=1 bypasses the common check for paged tree drafting.
        tree = dict(page_size=1, speculative_eagle_topk=2)
        sharded_map = dict(tp_size=2, speculative_token_map="map.pt")
        attn_dp = dict(tp_size=2, attn_dp_size=2)
        for algorithm, path, backend, options, error in (
            ("STANDALONE", None, None, {}, "external"),
            ("EAGLE3", "unused", None, {}, "external"),
            ("EAGLE3", "external", "fa3", {}, "same attention backend"),
            ("NEXTN", None, "triton", {}, "same attention backend"),
            ("EAGLE3", "external", "triton", tree, "topk=1"),
            ("NEXTN", None, None, sharded_map, "unsharded LM head"),
            ("EAGLE", "external", None, sharded_map, "unsharded LM head"),
            ("EAGLE", "external", None, attn_dp, "attention DP"),
        ):
            with self.subTest(algorithm=algorithm, path=path, backend=backend):
                args = self._dsa_args(
                    speculative_algorithm=algorithm,
                    speculative_draft_model_path=path,
                    speculative_draft_attention_backend=backend,
                    **options,
                )
                with self.assertRaisesRegex(ValueError, error):
                    handle_speculative_decoding(args)

    def test_dsa_triton_draft_rejects_hnd_cache(self):
        with envs.SGLANG_USE_HND_KVCACHE.override(True), _dense_draft():
            args = self._dsa_args(
                speculative_draft_model_path="external",
                speculative_draft_attention_backend="triton",
            )
            with self.assertRaisesRegex(ValueError, "SGLANG_USE_HND_KVCACHE=0"):
                handle_speculative_decoding(args)

    def test_dsa_mtp_requires_one_bundled_layer(self):
        """Reject incompatible checkpoints before starting the draft worker."""
        for layers in (None, 0, 2):
            with (
                self.subTest(layers=layers),
                self.assertRaisesRegex(ValueError, "num_nextn_predict_layers"),
            ):
                handle_speculative_decoding(self._dsa_args(layers=layers))

    def test_dsa_mtp_uses_target_revision(self):
        """An explicit target path must not switch a pinned NextN head to main."""
        for path, draft_revision in (
            (None, None),
            ("unused", None),
            ("unused", "pinned"),
        ):
            with self.subTest(path=path, draft_revision=draft_revision):
                args = self._dsa_args(
                    revision="pinned",
                    speculative_draft_model_path=path,
                    speculative_draft_model_revision=draft_revision,
                )
                with patch("sglang.srt.hf_transformers.get_config") as get_config:
                    handle_speculative_decoding(args)
                get_config.assert_not_called()
                cfg = resolving_view(args)
                self.assertEqual(cfg.speculative_draft_model_path, cfg.model_path)
                self.assertEqual(cfg.speculative_draft_model_revision, "pinned")
                self.assertIsNone(cfg.speculative_draft_attention_backend)
        with self.assertRaisesRegex(ValueError, "draft-model-revision"):
            self._dsa_args(revision="pinned", speculative_draft_model_revision="other")

    def test_dsa_rejects_external_sparse_draft(self):
        from transformers import DeepseekV3Config

        for override in (False, True):
            with (
                self.subTest(override=override),
                tempfile.TemporaryDirectory() as draft,
            ):
                config = DeepseekV3Config(architectures=["DeepseekV3ForCausalLM"])
                if not override:
                    config.index_topk = 2048
                config.save_pretrained(draft)
                args = self._dsa_args(
                    speculative_draft_model_path=draft,
                    json_model_override_args='{"index_topk": 2048}'
                    if override
                    else "{}",
                )
                with self.assertRaisesRegex(NotImplementedError, "NextN"):
                    handle_speculative_decoding(args)

    def test_triton_draft_token_bounds(self):
        for steps, draft_tokens, valid in (
            (3, 3, False),
            (3, 4, True),
            (2, 7, True),
            (2, 8, False),
            (1, 3, True),
            (1, 4, False),
        ):
            with self.subTest(steps=steps, draft_tokens=draft_tokens):
                args = self._make_args(
                    attention_backend="triton",
                    speculative_algorithm="EAGLE",
                    speculative_eagle_topk=2,
                    speculative_num_steps=steps,
                    speculative_num_draft_tokens=draft_tokens,
                )
                handle_mlu_backends(args)
                if valid:
                    handle_speculative_decoding(args)
                    self.assertEqual(
                        resolution_result(args, "speculative_num_draft_tokens"),
                        draft_tokens,
                    )
                else:
                    with self.assertRaisesRegex(
                        ValueError, "speculative_num_draft_tokens"
                    ):
                        handle_speculative_decoding(args)

    def test_draft_window_size_warns_only_for_native_mlu_backend(self):
        logger_name = "sglang.srt.hardware_backend.mlu.speculative.config"
        args_mlu = self._make_args(
            attention_backend="mlu",
            speculative_algorithm="EAGLE",
            speculative_draft_window_size=128,
        )
        handle_mlu_backends(args_mlu)
        with self.assertLogs(logger_name, level="WARNING") as cm:
            handle_speculative_decoding(args_mlu)
        self.assertTrue(
            any("speculative-draft-window-size=128" in msg for msg in cm.output)
        )

        args_triton = self._make_args(
            attention_backend="triton",
            speculative_algorithm="EAGLE",
            speculative_draft_window_size=128,
        )
        handle_mlu_backends(args_triton)
        with self.assertNoLogs(logger_name, level="WARNING"):
            handle_speculative_decoding(args_triton)

    def test_dp_attention_follows_common_algorithm_constraints(self):
        from transformers import LlamaConfig

        with (
            tempfile.TemporaryDirectory() as model,
            patch(
                "sglang.srt.arg_groups.memory_hook.get_device_memory_capacity",
                return_value=None,
            ),
        ):
            LlamaConfig(architectures=["LlamaForCausalLM"]).save_pretrained(model)
            for algorithm in ("EAGLE3", "STANDALONE"):
                with self.subTest(algorithm=algorithm):
                    args = ServerArgs(
                        model_path=model,
                        device="mlu",
                        attention_backend="mlu",
                        speculative_algorithm=algorithm,
                        speculative_draft_model_path=model,
                        speculative_num_steps=3,
                        speculative_num_draft_tokens=4,
                        tp_size=2,
                        attn_dp_size=2,
                    )
                    if algorithm == "STANDALONE":
                        with self.assertRaisesRegex(
                            ValueError, "standalone.*does not support dp attention"
                        ):
                            args.resolve_once()
                    else:
                        args.resolve_once()
                        self.assertEqual(resolving_view(args).attn_dp_size, 2)

    def test_graph_defaults_are_scoped_to_speculation(self):
        graph_config = _graph_config()
        for backend, algorithm in product((None, "triton"), (None, "EAGLE3")):
            with self.subTest(backend=backend, algorithm=algorithm):
                args = self._make_args(
                    attention_backend=backend,
                    speculative_algorithm=algorithm,
                    cuda_graph_config=graph_config,
                )
                handle_mlu_backends(args)
                resolved = resolution_result(args, "cuda_graph_config")
                if backend == "triton" and algorithm is not None:
                    self.assertEqual(resolved.decode.backend, Backend.DISABLED)
                    self.assertEqual(resolved.prefill.backend, Backend.DISABLED)
                else:
                    self.assertEqual(resolved, graph_config)
                self.assertEqual(args.cuda_graph_config.decode.backend, Backend.FULL)
                self.assertEqual(
                    args.cuda_graph_config.prefill.backend, Backend.BREAKABLE
                )

    def test_speculative_algorithm_and_draft_width_resolution(self):
        from transformers import Gemma4AssistantConfig, LlamaConfig

        with (
            tempfile.TemporaryDirectory() as model,
            tempfile.TemporaryDirectory() as assistant,
            patch.dict(os.environ),
            patch(
                "sglang.srt.arg_groups.memory_hook.get_device_memory_capacity",
                return_value=None,
            ),
        ):
            LlamaConfig(architectures=["LlamaForCausalLM"]).save_pretrained(model)
            Gemma4AssistantConfig(
                architectures=["Gemma4AssistantForCausalLM"],
                text_config={
                    "hidden_size_per_layer_input": 0,
                    "vocab_size_per_layer_input": 0,
                    "enable_moe_block": False,
                    "use_double_wide_mlp": False,
                },
            ).save_pretrained(assistant)
            fields = dict(
                model_path=model,
                device="mlu",
                attention_backend="triton",
                speculative_eagle_topk=1,
                speculative_num_steps=2,
                speculative_num_draft_tokens=4,
            )
            args = ServerArgs(
                **fields,
                speculative_algorithm="nextn",
                speculative_draft_model_path=model,
            )
            args.resolve_once()
            self.assertEqual(resolution_result(args, "speculative_algorithm"), "EAGLE")
            self.assertEqual(resolution_result(args, "speculative_num_draft_tokens"), 3)

            for algorithm, expected in (
                ("NGRAM", "NGRAM"),
                ("NEXTN", "FROZEN_KV_MTP"),
            ):
                with self.subTest(algorithm=algorithm):
                    args = ServerArgs(
                        **fields,
                        speculative_algorithm=algorithm,
                        speculative_draft_model_path=assistant,
                    )
                    with self.assertRaisesRegex(
                        ValueError, f"{expected} speculative decoding is not supported"
                    ):
                        args.resolve_once()


if __name__ == "__main__":
    unittest.main()
