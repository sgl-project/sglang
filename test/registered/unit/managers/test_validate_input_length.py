"""Unit tests for the prompt-length check (validate_input_length).

Turns red if the rejection loses OpenAI's context-length sentence, which
OpenAI-compatible clients use to tell a context overflow from other 400s, if
the auto-truncate and in-range paths change, if a multimodal prompt gets
truncated, or if the tokenizer-side check breaks on an embedding request.
"""

import unittest
from array import array
from types import SimpleNamespace

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.managers.utils import validate_input_length  # noqa: E402

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _req(num_tokens):
    return SimpleNamespace(
        origin_input_ids=array("q", range(num_tokens)), bidir_prefix_len=-1
    )


def _make_tokenizer_manager(**attrs):
    from sglang.srt.managers.tokenizer_manager import TokenizerManager

    tm = TokenizerManager.__new__(TokenizerManager)
    for k, v in attrs.items():
        setattr(tm, k, v)
    return tm


class TestValidateInputLength(CustomTestCase):
    def test_rejection_uses_openai_context_length_wording(self):
        req = _req(1500)
        msg = validate_input_length(
            req, max_req_input_len=1018, allow_auto_truncate=False, is_multimodal=False
        )
        self.assertIn(
            "Input length (1500 tokens) exceeds the maximum allowed length (1018 tokens).",
            msg,
        )
        self.assertIn("This model's maximum context length is 1018 tokens", msg)
        self.assertIn("--allow-auto-truncate", msg)
        self.assertEqual(len(req.origin_input_ids), 1500)

    def test_auto_truncate_unchanged(self):
        req = _req(1500)
        self.assertIsNone(
            validate_input_length(
                req,
                max_req_input_len=1018,
                allow_auto_truncate=True,
                is_multimodal=False,
            )
        )
        self.assertEqual(list(req.origin_input_ids), list(range(1018)))

    def test_multimodal_prompt_is_rejected_never_truncated(self):
        for allow_auto_truncate in (False, True):
            req = _req(1019)
            msg = validate_input_length(
                req,
                max_req_input_len=1018,
                allow_auto_truncate=allow_auto_truncate,
                is_multimodal=True,
            )
            self.assertIn(
                "Multimodal prompt is too long after expanding multimodal tokens.", msg
            )
            self.assertIn("This model's maximum context length is 1018 tokens", msg)
            self.assertNotIn("--allow-auto-truncate", msg)
            self.assertEqual(len(req.origin_input_ids), 1019)
            self.assertIsNone(
                validate_input_length(
                    _req(1018),
                    max_req_input_len=1018,
                    allow_auto_truncate=allow_auto_truncate,
                    is_multimodal=True,
                )
            )

    def test_bidir_validation_rejects_unsupported_configs_and_input_embeds(self):
        from sglang.srt.configs.model_config import _has_noncausal_attention_fields
        from sglang.srt.managers.io_struct import GenerateReqInput
        from sglang.srt.managers.scheduler import Scheduler
        from sglang.srt.runtime_context import get_context

        # Validate error wording has no semicolons on bidir length overflow.
        req_over = _req(1019)
        req_over.bidir_prefix_len = 4
        msg = validate_input_length(
            req=req_over,
            max_req_input_len=1018,
            allow_auto_truncate=True,
            is_multimodal=False,
        )
        self.assertIsNotNone(msg)
        self.assertNotIn(chr(59), msg)

        def _base_cfg(**overrides):
            cfg = SimpleNamespace(
                is_hybrid_swa=False,
                sliding_window_size=None,
                has_inactive_beam_window=False,
                has_custom_sliding_window=False,
                attention_chunk_size=None,
                has_noncausal_attention=False,
                is_encoder_decoder=False,
                is_generation=True,
                hf_config=SimpleNamespace(architectures=["Qwen2ForCausalLM"]),
            )
            for k, v in overrides.items():
                setattr(cfg, k, v)
            return cfg

        tm = _make_tokenizer_manager()
        override = get_context().override_server_args(
            attention_backend="triton",
            page_size=1,
            chunked_prefill_size=16,
            enable_deterministic_inference=False,
            enable_two_batch_overlap=False,
        )
        override.install()
        self.addCleanup(override.restore)

        # Rejects input_embeds with bidir_prefix_len.
        tm.model_config = _base_cfg()
        for emb_obj, ids in (
            (GenerateReqInput(input_embeds=[[0.1, 0.2]] * 6, bidir_prefix_len=4), None),
            (
                GenerateReqInput(
                    input_ids=[1, 2], input_embeds=[[0.1, 0.2]] * 6, bidir_prefix_len=5
                ),
                [1, 2],
            ),
            (
                GenerateReqInput(input_embeds=[[0.1, 0.2]] * 4, bidir_prefix_len=5),
                [1] * 8,
            ),
        ):
            with self.assertRaises(ValueError) as ctx:
                tm._validate_bidir_prefix_len(obj=emb_obj, input_ids=ids)
            self.assertIn("input_embeds", str(ctx.exception))
            self.assertNotIn(chr(59), str(ctx.exception))

        # Rejects unsupported model and cache configurations.
        bad_configs = [
            _base_cfg(sliding_window_size=128),
            _base_cfg(attention_chunk_size=64),
            _base_cfg(is_encoder_decoder=True),
            _base_cfg(is_generation=False),
            *(
                _base_cfg(
                    has_noncausal_attention=_has_noncausal_attention_fields(
                        config_fields=raw_cfg,
                        text_fields=raw_text,
                    )
                )
                for raw_cfg, raw_text in (
                    ({"architectures": ["Qwen2ForCausalLM"]}, {"is_causal": False}),
                    (
                        {"architectures": ["Qwen2ForCausalLM"]},
                        {"use_bidirectional_attention": True},
                    ),
                    ({"architectures": ["HrmTextForCausalLM"]}, {}),
                )
            ),
        ]
        probe = GenerateReqInput(input_ids=[1, 2, 3, 4], bidir_prefix_len=2)
        for bad in bad_configs:
            tm.model_config = bad
            with self.assertRaises(ValueError):
                tm._validate_bidir_prefix_len(obj=probe, input_ids=[1, 2, 3, 4])

        tm.model_config = _base_cfg()
        for server_kwargs in (
            dict(dllm_algorithm="LowConfidence"),
            dict(enable_flexkv=True),
            dict(radix_cache_backend="flexkv"),
        ):
            ov2 = get_context().override_server_args(
                attention_backend="triton", page_size=1, **server_kwargs
            )
            ov2.install()
            try:
                with self.assertRaises(ValueError):
                    tm._validate_bidir_prefix_len(obj=probe, input_ids=[1, 2, 3, 4])
            finally:
                ov2.restore()

        # Scheduler also rejects a resolved positive window.
        sched = Scheduler.__new__(Scheduler)
        sched.token_to_kv_pool_allocator = SimpleNamespace(window_pool_names=lambda: ())
        sched.sliding_window_size = 128
        sched.truncation_align_size = None
        sched.chunked_prefill_size = 16
        err = sched._validate_bidir_prompt_cut(
            SimpleNamespace(bidir_prefix_len=2, origin_input_ids=[1, 2, 3, 4])
        )
        self.assertIsNotNone(err)
        self.assertNotIn(chr(59), err)


class TestModelRequestType(CustomTestCase):
    """Ensure pooling models reject generation requests before dispatch."""

    def setUp(self):
        from sglang.srt.runtime_context import get_context

        override = get_context().override_server_args()
        override.install()
        self.addCleanup(override.restore)
        self.manager = _make_tokenizer_manager(
            is_generation=False,
            is_single_token_read=False,
            max_req_len=128,
            max_req_input_len=122,
            num_reserved_tokens=0,
            allow_auto_truncate=False,
            validate_total_tokens=False,
            _embedding_preserve_last_token_id=None,
            model_config=SimpleNamespace(
                joint_head_config=None,
                pointer_head=None,
                is_matryoshka=False,
                matryoshka_dimensions=None,
                model_path="google/embeddinggemma-2",
            ),
        )

    def validate(self, request):
        self.manager._validate_one_request(request, request.input_ids)

    def test_pooling_model_rejects_generation_before_dispatch(self):
        from sglang.srt.managers.io_struct import GenerateReqInput

        for stream in (False, True):
            for max_new_tokens in (0, 1, 16):
                with self.subTest(stream=stream, max_new_tokens=max_new_tokens):
                    request = GenerateReqInput(
                        input_ids=[2] + [1000] * 18,
                        stream=stream,
                        sampling_params={"max_new_tokens": max_new_tokens},
                    )
                    with self.assertRaisesRegex(
                        ValueError, "does not support text generation.* /encode"
                    ):
                        self.validate(request)

    def test_pooling_model_rejects_batched_generation(self):
        from sglang.srt.managers.io_struct import GenerateReqInput

        request = GenerateReqInput(
            input_ids=[[2, 1000], [2, 1001, 1002]],
            sampling_params={"max_new_tokens": 16, "n": 2},
        )
        request.normalize_batch_and_arguments()
        for index in range(request.batch_size):
            with self.subTest(index=index):
                with self.assertRaisesRegex(ValueError, "/v1/embeddings"):
                    self.validate(request[index])

    def test_pooling_model_rejects_generation_with_input_embeds(self):
        from sglang.srt.managers.io_struct import GenerateReqInput

        request = GenerateReqInput(
            input_embeds=[[0.0, 1.0]] * 19,
            sampling_params={"max_new_tokens": 1},
        )
        with self.assertRaisesRegex(ValueError, "does not support text generation"):
            self.validate(request)

    def test_invalid_generation_is_rejected_before_truncation(self):
        from sglang.srt.managers.io_struct import GenerateReqInput

        self.manager.allow_auto_truncate = True
        request = GenerateReqInput(
            input_ids=[1000] * 200, sampling_params={"max_new_tokens": 16}
        )
        with self.assertRaisesRegex(ValueError, "does not support text generation"):
            self.validate(request)
        self.assertEqual(len(request.input_ids), 200)

    def test_pooling_model_accepts_embedding(self):
        from sglang.srt.managers.io_struct import EmbeddingReqInput

        request = EmbeddingReqInput(input_ids=[2] + [1000] * 18, sampling_params={})
        self.validate(request)
        self.assertEqual(len(request.input_ids), 19)

    def test_generation_model_accepts_generation(self):
        from sglang.srt.managers.io_struct import GenerateReqInput

        self.manager.is_generation = True
        request = GenerateReqInput(
            input_ids=[2] + [1000] * 18,
            sampling_params={"max_new_tokens": 16},
        )
        self.validate(request)
        self.assertEqual(len(request.input_ids), 19)

    def test_generation_model_still_rejects_embedding(self):
        from sglang.srt.managers.io_struct import EmbeddingReqInput

        self.manager.is_generation = True
        with self.assertRaisesRegex(ValueError, "does not appear to be an embedding"):
            self.validate(EmbeddingReqInput(input_ids=[2, 1000], sampling_params={}))


if __name__ == "__main__":
    unittest.main()
