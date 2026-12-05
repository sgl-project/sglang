"""Error and watchdog logs print sizes, not request content, unless the server
runs with --log-request-content-on-error. Pure CPU."""

import logging
import unittest
from array import array
from types import SimpleNamespace
from unittest import mock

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
from sglang.srt.constrained.xgrammar_backend import XGrammarGrammarBackend
from sglang.srt.managers.req import Req
from sglang.srt.multimodal.processors.llava import LlavaImageProcessor
from sglang.srt.observability.log_redaction import redact_content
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
