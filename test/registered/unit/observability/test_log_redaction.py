"""Error and watchdog logs print sizes, not request content, unless the server
runs with --log-request-content-on-error. Pure CPU."""

import asyncio
import logging
import unittest
from array import array
from concurrent.futures import Future
from types import SimpleNamespace
from unittest import mock

import requests

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import (
    CustomTestCase,
    enter_override,
    maybe_stub_sgl_kernel,
)

maybe_stub_sgl_kernel()

from xgrammar import TokenizerInfo

from sglang.srt.constrained.base_grammar_backend import InvalidGrammarObject
from sglang.srt.constrained.grammar_manager import GrammarManager
from sglang.srt.constrained.xgrammar_backend import (
    XGrammarGrammar,
    XGrammarGrammarBackend,
)
from sglang.srt.managers.req import Req
from sglang.srt.mem_cache.base_prefix_cache import MatchPrefixParams
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.multimodal.cache.identity import snapshot_media
from sglang.srt.multimodal.processors.llava import LlavaImageProcessor
from sglang.srt.observability.log_redaction import redact_content, redact_exception
from sglang.srt.runtime_context import get_context, reset_context
from sglang.srt.sampling.sampling_params import SamplingParams

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

CANARY = "canary7f3a9c"
# `uniqueItems` is a keyword the xgrammar backend refuses.
BAD_SCHEMA = '{"properties": {"%s": {"type": "array", "uniqueItems": true}}}' % CANARY


def _watchdog_dump() -> str:
    req = Req(
        rid="rid-abc",
        origin_input_text="",
        origin_input_ids=array("q", [90001, 90002, 90003]),
        sampling_params=SamplingParams(max_new_tokens=8),
        vocab_size=100_000,
    )
    return f"{[req]=}"


def _compile_error_log(test: CustomTestCase) -> str:
    vocab = [chr(i) for i in range(128)]
    info = TokenizerInfo(vocab, stop_token_ids=[0])
    backend = XGrammarGrammarBackend(
        SimpleNamespace(init_xgrammar=lambda: (info, None)), len(vocab)
    )
    with test.assertLogs(
        "sglang.srt.constrained.xgrammar_backend", logging.ERROR
    ) as logs:
        grammar = backend.dispatch_json(BAD_SCHEMA)
    test.assertIn(CANARY, grammar.error_message)
    return "\n".join(logs.output)


class TestLogRedaction(CustomTestCase):
    def _publish(self, **fields):
        enter_override(self, get_context().override_server_args(**fields))

    def test_content_is_redacted_by_default(self):
        self._publish()
        self.assertEqual(
            _watchdog_dump(),
            "[req]=[Req(rid=rid-abc, input_len=3, output_len=0, grammar=None)]",
        )
        self.assertNotIn(CANARY, repr(InvalidGrammarObject(CANARY)))
        self.assertNotIn(CANARY, _compile_error_log(self))

    def test_flag_restores_content(self):
        self._publish(log_request_content_on_error=True)
        self.assertIn("90001", _watchdog_dump())
        self.assertIn(CANARY, repr(InvalidGrammarObject(CANARY)))
        self.assertIn(CANARY, _compile_error_log(self))

    def test_process_without_published_config_redacts(self):
        reset_context()
        self.addCleanup(reset_context)
        self.assertNotIn("90001", _watchdog_dump())

    def test_grammar_abort_keeps_client_message_and_redacts_log(self):
        for flag in (False, True):
            self._publish(log_request_content_on_error=flag)
            mgr = object.__new__(GrammarManager)
            mgr.grammar_backend = mock.MagicMock()
            mgr.grammar_backend.get_request_grammar_key.side_effect = (
                lambda key, **_kw: key
            )
            mgr.grammar_backend.get_cached_or_future_value.return_value = (
                InvalidGrammarObject(f"bad schema: {CANARY}"),
                True,
            )
            mgr._enable_strict_thinking = False
            mgr._get_request_thinking_budget = lambda _req: None
            req = Req(
                rid="rid-grammar",
                origin_input_text="",
                origin_input_ids=array("q", [1, 2, 3]),
                sampling_params=SamplingParams(
                    max_new_tokens=8, json_schema=BAD_SCHEMA
                ),
                vocab_size=100_000,
            )
            with (
                mock.patch(
                    "sglang.srt.managers.req.get_parallel",
                    return_value=SimpleNamespace(tp_rank=0),
                ),
                self.assertLogs("sglang.srt.managers.req", logging.ERROR) as logs,
            ):
                mgr.process_req_with_grammar(req)
            self.assertIn(CANARY, req.to_finish.message)
            self.assertEqual(CANARY in "\n".join(logs.output), flag)

    def test_snapshot_media_404_keeps_http_status_and_redacts_signed_url(self):
        self._publish()
        signed_url = f"https://bucket.invalid/img.png?sig={CANARY}"
        response = SimpleNamespace(status_code=404)
        http_err = requests.HTTPError(
            f"404 Client Error: Not Found for url: {signed_url}", response=response
        )
        with mock.patch(
            "sglang.srt.multimodal.cache.identity._read_media_bytes",
            side_effect=http_err,
        ):
            with self.assertRaises(ValueError) as ctx:
                snapshot_media(signed_url)
        err = ctx.exception
        self.assertNotIn(CANARY, str(err))
        self.assertIn("HTTP 404", str(err))
        self.assertIn("<url scheme=https>", str(err))
        # Sanitized media errors preserve HTTP status when logged via redact_exception.
        logged = redact_exception(err)
        self.assertNotIn(CANARY, logged)
        self.assertIn("HTTP 404", logged)
        # Re-wrapping through _load_media_lists preserves sanitization for callers
        # such as the Anthropic stream handler.
        processor = object.__new__(LlavaImageProcessor)
        processor.io_executor = mock.MagicMock()
        failed = Future()
        failed.set_exception(err)
        processor.io_executor.submit.return_value = failed
        with self.assertLogs(level=logging.INFO) as logs:
            with self.assertRaises(ValueError) as wrapped_ctx:
                asyncio.run(
                    processor._load_media_lists(
                        [signed_url],
                        None,
                        None,
                        audio_sample_rate=None,
                        discard_alpha_channel=True,
                    )
                )
        self.assertNotIn(CANARY, "\n".join(logs.output))
        self.assertIn("HTTP 404", "\n".join(logs.output))
        anthropic_logged = redact_exception(wrapped_ctx.exception)
        self.assertNotIn(CANARY, anthropic_logged)
        self.assertIn("HTTP 404", anthropic_logged)

        # Remote byte-limit errors keep the byte limit in the response and log
        # while redacting the signed URL.
        limit_err = ValueError("Remote media exceeds the 1048576 byte download limit")
        with mock.patch(
            "sglang.srt.multimodal.cache.identity._read_media_bytes",
            side_effect=limit_err,
        ):
            with self.assertRaises(ValueError) as limit_ctx:
                snapshot_media(signed_url)
        self.assertNotIn(CANARY, str(limit_ctx.exception))
        self.assertIn(
            "Remote media exceeds the 1048576 byte download limit",
            str(limit_ctx.exception),
        )
        self.assertIn("<url scheme=https>", str(limit_ctx.exception))
        self.assertIn(
            "Remote media exceeds the 1048576 byte download limit",
            redact_exception(limit_ctx.exception),
        )

    def test_match_prefix_consensus_summary_digests_request_and_grammar_state(self):
        self._publish()

        def _make_params(
            *,
            tail_token: int = 90020,
            output_ids: list[int] | None = None,
            max_new_tokens: int = 8,
            accepted_tokens: list[int] | None = None,
            current_token: int | None = 42,
        ) -> MatchPrefixParams:
            tokens = array("q", [90001 + i for i in range(15)] + [tail_token])
            req = Req(
                rid="rid-consensus",
                origin_input_text="",
                origin_input_ids=tokens,
                sampling_params=SamplingParams(max_new_tokens=max_new_tokens),
                vocab_size=100_000,
            )
            if output_ids:
                req.output_ids.extend(output_ids)
            grammar = XGrammarGrammar(
                matcher=None,
                vocab_size=100_000,
                ctx=None,
                override_stop_tokens=None,
                key_string=BAD_SCHEMA,
            )
            grammar.accepted_tokens = list(accepted_tokens or [10, 20])
            grammar.current_token = current_token
            req.grammar = grammar
            return MatchPrefixParams(key=RadixKey(tokens), req=req)

        base = _make_params().consensus_summary()
        self.assertIn("rid=rid-consensus", base)
        self.assertIn("digest=", base)
        self.assertNotIn(CANARY, base)
        self.assertNotIn("90001", base)
        self.assertNotIn("max_new_tokens", base)
        self.assertEqual(base, _make_params().consensus_summary())

        # Any divergence in prompt tail, output ids, sampling params, or
        # XGrammar matcher position produces a different digest.
        self.assertNotEqual(base, _make_params(tail_token=99999).consensus_summary())
        self.assertNotEqual(base, _make_params(output_ids=[7]).consensus_summary())
        self.assertNotEqual(base, _make_params(max_new_tokens=16).consensus_summary())
        self.assertNotEqual(
            base, _make_params(accepted_tokens=[10, 21]).consensus_summary()
        )
        self.assertNotEqual(base, _make_params(current_token=43).consensus_summary())

        self._publish(log_request_content_on_error=True)
        self.assertIn("90001", _make_params().consensus_summary())

    @mock.patch.dict("os.environ", {"SGLANG_CPU_WORKERS": "1"})
    def test_spawned_pool_worker_follows_the_server_flag(self):
        processor = object.__new__(LlavaImageProcessor)
        processor._feature_transport = SimpleNamespace(mm_feature_transport="cuda_vmm")
        for flag in (True, False):
            self._publish(log_request_content_on_error=flag)
            pool = processor._create_cpu_executor()
            try:
                logged = pool.submit(redact_content, CANARY).result(timeout=120)
            finally:
                pool.shutdown()
            self.assertEqual(CANARY in logged, flag)


if __name__ == "__main__":
    unittest.main()
