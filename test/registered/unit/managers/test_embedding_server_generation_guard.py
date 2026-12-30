"""Unit tests for rejecting generation requests on embedding/reward servers.

Turns red if ``_validate_one_request`` stops rejecting a ``GenerateReqInput``
when ``is_generation`` is False. Without that rejection a generation request
(``/generate``, ``/v1/completions``, ``/v1/chat/completions``) reaches an
``--is-embedding`` server with ``max_new_tokens > 0``; the embedding branch of
``Scheduler.run_batch`` never clears ``batch.input_ids`` after prefill, so the
ensuing decode reuses the prompt-length ``input_ids`` and the hybrid GDN fused
decode path crashes on ``assert conv_state_indices.shape == (batch,)``
(sgl-project/sglang#61178). Also guards the symmetric, pre-existing rejection of
``EmbeddingReqInput`` on generation servers and the two accept paths.
"""

import unittest
from types import MethodType, SimpleNamespace

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.managers.io_struct import (  # noqa: E402
    EmbeddingReqInput,
    GenerateReqInput,
)
from sglang.srt.managers.tokenizer_manager import TokenizerManager  # noqa: E402
from sglang.srt.runtime_context import get_context  # noqa: E402

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestEmbeddingServerGenerationGuard(CustomTestCase):
    def setUp(self):
        override = get_context().override_server_args(
            attention_backend="triton",
            page_size=1,
            chunked_prefill_size=16,
            enable_deterministic_inference=False,
            enable_two_batch_overlap=False,
        )
        override.install()
        self.addCleanup(override.restore)

        # Minimal attribute set for _validate_one_request to reach the
        # request-type guards: a plain (non-joint-head) model config and
        # permissive length limits so earlier checks pass. The real validator
        # methods run unbound against this stub self.
        self.tm = SimpleNamespace(
            model_config=SimpleNamespace(joint_head_config=None, pointer_head=None),
            is_single_token_read=False,
            max_req_input_len=4096,
            max_req_len=8192,
            allow_auto_truncate=False,
            num_reserved_tokens=0,
            validate_total_tokens=False,
            _embedding_preserve_last_token_id=None,
        )
        for name in (
            "_validate_joint_schema_request",
            "_validate_for_matryoshka_dim",
            "_validate_token_indices_to_pool",
            "_validate_token_ids_logprob",
            "_validate_top_logprobs_num",
            "_validate_logprob_start_len",
            "_validate_token_ids_logprob_rows",
            "_validate_bidir_prefix_len",
        ):
            setattr(
                self.tm, name, MethodType(getattr(TokenizerManager, name), self.tm)
            )

    def _generate_req(self):
        # max_new_tokens > 0 is what makes the request decode (is_prefill_only
        # False) and trigger the crash once it reaches an embedding server.
        return GenerateReqInput(text="hello", sampling_params={"max_new_tokens": 8})

    def _embedding_req(self):
        req = EmbeddingReqInput(text="hello")
        req.normalize_batch_and_arguments()
        return req

    def _validate(self, obj, is_generation):
        self.tm.is_generation = is_generation
        TokenizerManager._validate_one_request(self.tm, obj, [1, 2, 3])

    def test_generate_rejected_on_embedding_server(self):
        with self.assertRaises(ValueError) as ctx:
            self._validate(self._generate_req(), is_generation=False)
        self.assertIn("does not support generation", str(ctx.exception))

    def test_generate_allowed_on_generation_server(self):
        # No false positive: a generation request on a generation server passes.
        self._validate(self._generate_req(), is_generation=True)

    def test_embedding_rejected_on_generation_server(self):
        # Symmetric, pre-existing guard must keep working.
        with self.assertRaises(ValueError) as ctx:
            self._validate(self._embedding_req(), is_generation=True)
        self.assertIn("embedding model", str(ctx.exception))

    def test_embedding_allowed_on_embedding_server(self):
        self._validate(self._embedding_req(), is_generation=False)


if __name__ == "__main__":
    unittest.main()