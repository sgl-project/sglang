"""Unit tests for pre-stream HTTP 503, exact owned-RID aborts, and SSE stream cleanup."""

from __future__ import annotations

from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

import asyncio
import json
import unittest
from http import HTTPStatus
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from fastapi import HTTPException

from sglang.srt.entrypoints import http_server
from sglang.srt.entrypoints.openai.protocol import (
    ChatCompletionRequest,
    CompletionRequest,
)
from sglang.srt.entrypoints.openai.serving_chat import OpenAIServingChat
from sglang.srt.entrypoints.openai.serving_completions import OpenAIServingCompletion
from sglang.srt.entrypoints.openai.sse_utils import prepull_sse_stream
from sglang.srt.managers.io_struct import AbortReq, GenerateReqInput
from sglang.srt.managers.tokenizer_manager import ReqState, TokenizerManager
from sglang.srt.observability.req_time_stats import APIServerReqTimeStats
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _FakeRequest:
    def __init__(self, *, disconnected: bool = False):
        self.headers: dict[str, str] = {}
        self.disconnected = disconnected

    async def is_disconnected(self) -> bool:
        return self.disconnected


class _FakeTemplateManager:
    def __init__(self):
        self.chat_template_name = None
        self.jinja_template_content_format = None
        self.completion_template_name = None
        self.reasoning_config = None
        self.force_reasoning = False
        self.jinja_template_may_reorder_tool_results = False
        self.python_chat_template = None


class _RecordingTokenizerManager:
    """Fake TokenizerManager tracking active RIDs, generator closure, and AbortReq matching."""

    def __init__(
        self,
        *,
        events: list | None = None,
        live_rids: tuple[str, ...] = (),
        normalize: bool = True,
        block_before_first: bool = False,
        block_after_first: bool = False,
    ):
        self.events = list(events or [])
        self.live_rids = set(live_rids)
        self.aborted_calls: list[tuple[str, bool]] = []
        self.aborted_live_rids: set[str] = set()
        self.gen_started = asyncio.Event()
        self.gen_closed = False
        self.normalize = normalize
        self.block_before_first = block_before_first
        self.block_after_first = block_after_first

        self.mm_processor = None
        self.lora_registry = None
        self.served_model_name = "test-model"
        self.model_path = "test-model"
        self.num_reserved_tokens = 0
        self.max_req_len = 4096
        self.max_req_input_len = 4090
        self.model_config = SimpleNamespace(
            is_multimodal=False,
            context_len=4096,
            vocab_size=32000,
            get_default_sampling_params=lambda: {},
            hf_config=SimpleNamespace(
                model_type="llama",
                architectures=["LlamaForCausalLM"],
            ),
        )
        self.server_args = SimpleNamespace(
            enable_cache_report=False,
            reasoning_parser=None,
            stream_response_default_include_usage=True,
            tokenizer_metrics_allowed_custom_labels=None,
            tool_call_parser=None,
            incremental_streaming_output=False,
            grammar_backend="xgrammar",
        )
        self.tokenizer = SimpleNamespace(
            encode=lambda _text, **kw: [1, 2, 3],
            decode=lambda _ids, **kw: "decoded",
            apply_chat_template=lambda _msgs, **kw: (
                [1, 2, 3] if kw.get("tokenize") else "rendered"
            ),
            chat_template=None,
            bos_token_id=1,
        )
        self.request_logger = SimpleNamespace(log_requests=False, log_requests_level=0)

    def config_value(self, name: str):
        return vars(self.server_args)[name]

    def create_abort_task(self, _obj):
        return None

    def abort_request(
        self, rid: str = "", abort_all: bool = False, *, exact_match: bool = False
    ) -> None:
        self.aborted_calls.append((rid, exact_match))
        abort_req = AbortReq(rid=rid, abort_all=abort_all, exact_match=exact_match)
        for live_rid in list(self.live_rids):
            if abort_req.matches(live_rid):
                self.live_rids.discard(live_rid)
                self.aborted_live_rids.add(live_rid)

    async def generate_request(self, obj: GenerateReqInput, _request=None):
        if self.normalize:
            obj.normalize_batch_and_arguments()
        rids = [obj.rid] if vars(obj).get("is_single", True) else list(obj.rid)
        for rid in rids:
            if isinstance(rid, str) and rid:
                self.live_rids.add(rid)
        self.gen_started.set()
        try:
            if self.block_before_first:
                await asyncio.Future()
            for idx, item in enumerate(self.events):
                if isinstance(item, BaseException):
                    raise item
                yield item
                if idx == 0 and self.block_after_first:
                    await asyncio.Future()
        finally:
            self.gen_closed = True


def _chunk(
    *,
    rid: str = "req-1",
    index: int = 0,
    text: str = "",
    completion_tokens: int = 0,
    finish_reason: dict | None = None,
) -> dict:
    return {
        "index": index,
        "text": text,
        "output_ids": [10] * completion_tokens,
        "meta_info": {
            "id": rid,
            "prompt_tokens": 4,
            "completion_tokens": completion_tokens,
            "reasoning_tokens": 0,
            "cached_tokens": 0,
            "finish_reason": finish_reason,
        },
    }


def _abort_503_chunk(*, rid: str = "req-1", index: int = 0, msg: str = "L2 cache miss"):
    return _chunk(
        rid=rid,
        index=index,
        text="",
        completion_tokens=0,
        finish_reason={
            "type": "abort",
            "status_code": HTTPStatus.SERVICE_UNAVAILABLE,
            "message": msg,
        },
    )


async def _collect_streaming_response(response) -> tuple[int, list[bytes]]:
    status_holder = [response.status_code]
    chunks: list[bytes] = []

    async def send(message):
        if message["type"] == "http.response.start":
            status_holder[0] = message["status"]
        elif message["type"] == "http.response.body" and message.get("body"):
            chunks.append(message["body"])

    await response.stream_response(send)
    return status_holder[0], chunks


class TestSSEPrepull503AndCleanup(CustomTestCase):
    def setUp(self):
        super().setUp()
        reset_context()
        self.addCleanup(reset_context)
        publish(
            ServerArgs(
                model_path="dummy",
                stream_response_default_include_usage=True,
            ),
            role="tokenizer",
        )
        self.template_manager = _FakeTemplateManager()

    def _make_endpoints(self, tm: _RecordingTokenizerManager):
        chat = OpenAIServingChat(tm, self.template_manager)
        comp = OpenAIServingCompletion(tm, self.template_manager)
        return chat, comp

    def test_prestream_503_returns_http_503_closes_generator_and_preserves_prefix_siblings(
        self,
    ):
        for endpoint in ("chat", "completions", "generate"):
            with self.subTest(endpoint=endpoint):
                tm = _RecordingTokenizerManager(
                    events=[_abort_503_chunk(rid="abc", msg="Decode L2 miss")],
                    live_rids=("abc_other", "abc-10"),
                )
                chat, comp = self._make_endpoints(tm)
                raw_req = _FakeRequest()

                if endpoint == "chat":
                    resp = asyncio.run(
                        chat.handle_request(
                            ChatCompletionRequest(
                                model="test-model",
                                messages=[{"role": "user", "content": "hi"}],
                                stream=True,
                                rid="abc",
                            ),
                            raw_req,
                        )
                    )
                    self.assertEqual(resp.status_code, 503)
                    body = json.loads(bytes(resp.body))
                    self.assertIn("Decode L2 miss", body["message"])
                elif endpoint == "completions":
                    resp = asyncio.run(
                        comp.handle_request(
                            CompletionRequest(
                                model="test-model",
                                prompt="hi",
                                stream=True,
                                rid="abc",
                            ),
                            raw_req,
                        )
                    )
                    self.assertEqual(resp.status_code, 503)
                    body = json.loads(bytes(resp.body))
                    self.assertIn("Decode L2 miss", body["message"])
                else:
                    prior = http_server._global_state
                    http_server.set_global_state(SimpleNamespace(tokenizer_manager=tm))
                    try:
                        with self.assertRaises(HTTPException) as ctx:
                            asyncio.run(
                                http_server.serve_generate_request(
                                    GenerateReqInput(text="hi", stream=True, rid="abc"),
                                    raw_req,
                                )
                            )
                        self.assertEqual(ctx.exception.status_code, 503)
                        self.assertEqual(ctx.exception.detail, "Decode L2 miss")
                    finally:
                        http_server._global_state = prior

                self.assertTrue(tm.gen_closed)
                self.assertEqual(tm.aborted_calls, [("abc", True)])
                self.assertEqual(tm.aborted_live_rids, {"abc"})
                self.assertEqual(tm.live_rids, {"abc_other", "abc-10"})

    def test_empty_generation_zero_chunks_completes_with_http_200_and_no_abort(self):
        # 1) Direct prepull_sse_stream on a 0-item generator closes cleanly without abort.
        direct_closed = False
        direct_aborted = False

        async def _empty_gen():
            nonlocal direct_closed
            try:
                if False:
                    yield "never"
            finally:
                direct_closed = True

        def _on_abort():
            nonlocal direct_aborted
            direct_aborted = True

        async def _run_direct():
            stream = await prepull_sse_stream(_empty_gen(), on_abort=_on_abort)
            return [c async for c in stream]

        self.assertEqual(asyncio.run(_run_direct()), [])
        self.assertTrue(direct_closed)
        self.assertFalse(direct_aborted)

        # 2) All 3 serving endpoints handle 0-chunk engine streams cleanly (including include_usage=True).
        for endpoint in ("chat", "completions", "generate"):
            with self.subTest(endpoint=endpoint):
                tm = _RecordingTokenizerManager(events=[], live_rids=("abc_other",))
                chat, comp = self._make_endpoints(tm)
                raw_req = _FakeRequest()

                async def _run_empty():
                    if endpoint == "chat":
                        resp = await chat.handle_request(
                            ChatCompletionRequest(
                                model="test-model",
                                messages=[{"role": "user", "content": "hi"}],
                                stream=True,
                                stream_options={"include_usage": True},
                                rid="abc",
                            ),
                            raw_req,
                        )
                        return await _collect_streaming_response(resp)
                    if endpoint == "completions":
                        resp = await comp.handle_request(
                            CompletionRequest(
                                model="test-model",
                                prompt="hi",
                                stream=True,
                                stream_options={"include_usage": True},
                                rid="abc",
                            ),
                            raw_req,
                        )
                        return await _collect_streaming_response(resp)
                    resp = await http_server.serve_generate_request(
                        GenerateReqInput(text="hi", stream=True, rid="abc"),
                        raw_req,
                    )
                    return await _collect_streaming_response(resp)

                prior = http_server._global_state
                http_server.set_global_state(SimpleNamespace(tokenizer_manager=tm))
                try:
                    status, chunks = asyncio.run(_run_empty())
                finally:
                    http_server._global_state = prior

                self.assertEqual(status, 200)
                self.assertEqual(b"".join(chunks), b"data: [DONE]\n\n")
                self.assertTrue(tm.gen_closed)
                self.assertEqual(tm.aborted_calls, [])
                self.assertEqual(tm.live_rids, {"abc", "abc_other"})

    def test_parallel_sampling_n_gt_1_aborts_all_owned_child_rids_without_prefix_collateral(
        self,
    ):
        for endpoint in ("chat", "completions", "generate"):
            with self.subTest(endpoint=endpoint):
                tm = _RecordingTokenizerManager(
                    events=[_abort_503_chunk(rid="abc_0", index=0, msg="Child 0 503")],
                    live_rids=("abc", "abc_other", "abc_3", "req-10"),
                )
                chat, comp = self._make_endpoints(tm)
                raw_req = _FakeRequest()

                if endpoint == "chat":
                    resp = asyncio.run(
                        chat.handle_request(
                            ChatCompletionRequest(
                                model="test-model",
                                messages=[{"role": "user", "content": "hi"}],
                                stream=True,
                                n=3,
                                rid="abc",
                            ),
                            raw_req,
                        )
                    )
                    self.assertEqual(resp.status_code, 503)
                elif endpoint == "completions":
                    resp = asyncio.run(
                        comp.handle_request(
                            CompletionRequest(
                                model="test-model",
                                prompt="hi",
                                stream=True,
                                n=3,
                                rid="abc",
                            ),
                            raw_req,
                        )
                    )
                    self.assertEqual(resp.status_code, 503)
                else:
                    prior = http_server._global_state
                    http_server.set_global_state(SimpleNamespace(tokenizer_manager=tm))
                    try:
                        with self.assertRaises(HTTPException) as ctx:
                            asyncio.run(
                                http_server.serve_generate_request(
                                    GenerateReqInput(
                                        text="hi",
                                        stream=True,
                                        rid="abc",
                                        sampling_params={"n": 3},
                                    ),
                                    raw_req,
                                )
                            )
                        self.assertEqual(ctx.exception.status_code, 503)
                    finally:
                        http_server._global_state = prior

                self.assertTrue(tm.gen_closed)
                self.assertEqual(
                    tm.aborted_calls,
                    [("abc_0", True), ("abc_1", True), ("abc_2", True)],
                )
                self.assertEqual(tm.aborted_live_rids, {"abc_0", "abc_1", "abc_2"})
                self.assertEqual(tm.live_rids, {"abc", "abc_other", "abc_3", "req-10"})

    def test_real_tokenizer_manager_parallel_sampling_updates_owned_child_rids_for_exact_abort(
        self,
    ):
        """Real TokenizerManager._handle_batch_request mints UUIDs for n > 1 samples;
        obj.rid and create_abort_task must target those exact child RIDs, not deleted initial RIDs."""

        class _HarnessTokenizerManager(TokenizerManager):
            def __init__(self):
                self.rid_to_state = {}
                self.disaggregation_mode = None
                self.enable_trace = False
                self.mm_processor = None
                self.shm_feature_writer = None
                self.unsent_to_ranks = None
                self.tokenizer_ipc_name = None
                self.enable_metrics = False
                self.dispatched_reqs = []

            def _dispatch_to_scheduler(self, req):
                self.dispatched_reqs.append(req)

            async def _tokenize_batch_requests_concurrent(self, objs):
                return [
                    SimpleNamespace(
                        rid=sub.rid,
                        input_ids=[1, 2, 3],
                        mm_inputs=None,
                        sampling_params=SamplingParams(max_new_tokens=4, n=2),
                        time_stats=None,
                    )
                    for sub in objs
                ]

            async def _send_with_disconnect_monitor(self, coro, _obj, _request):
                return await coro

            async def _send_one_request(self, tokenized_obj):
                state = self.rid_to_state[tokenized_obj.rid]
                state.dispatched = True
                if tokenized_obj.sampling_params.max_new_tokens == 0:
                    state.out_list.append(
                        _chunk(
                            rid=tokenized_obj.rid,
                            finish_reason={"type": "length"},
                        )
                    )
                    state.finished = True
                    state.event.set()
                    del self.rid_to_state[tokenized_obj.rid]

            def _wait_one_response(self, tmp_obj, _request, *, state):
                async def _waiter():
                    await state.event.wait()
                    for item in state.out_list:
                        yield item

                return _waiter()

        async def _drive():
            tm = _HarnessTokenizerManager()
            sibling = ReqState(
                [],
                False,
                asyncio.Event(),
                GenerateReqInput(text="other", rid="abc_other"),
                APIServerReqTimeStats(),
            )
            sibling.dispatched = True
            tm.rid_to_state["abc_other"] = sibling

            obj = GenerateReqInput(
                text="hello",
                rid="abc",
                stream=True,
                sampling_params={"n": 2, "max_new_tokens": 4},
            )
            obj.normalize_batch_and_arguments()
            tm._init_req_state(obj)
            request_states = {r: tm.rid_to_state[r] for r in obj.rid}

            batch_gen = tm._handle_batch_request(obj, None, request_states)
            pull_task = asyncio.create_task(batch_gen.__anext__())
            await asyncio.sleep(0.02)

            self.assertEqual(len(obj.rid), 2)
            child_rids = list(obj.rid)
            self.assertNotEqual(child_rids, ["abc_0", "abc_1"])
            for child_rid in child_rids:
                self.assertIn(child_rid, tm.rid_to_state)

            with patch("asyncio.sleep", new_callable=AsyncMock):
                await tm.create_abort_task(obj)()

            aborts = [r for r in tm.dispatched_reqs if isinstance(r, AbortReq)]
            self.assertEqual([a.rid for a in aborts], child_rids)
            self.assertTrue(all(a.exact_match for a in aborts))
            self.assertFalse(sibling.abort_sent)

            pull_task.cancel()
            await asyncio.gather(pull_task, return_exceptions=True)
            await batch_gen.aclose()

        asyncio.run(_drive())

    def test_disconnect_before_first_chunk_and_after_prepull_before_body_iteration(
        self,
    ):
        # (a) Cancellation / disconnect BEFORE first chunk during prepull_sse_stream
        for endpoint in ("chat", "completions", "generate"):
            with self.subTest(phase="before_first_chunk", endpoint=endpoint):
                tm = _RecordingTokenizerManager(
                    block_before_first=True,
                    live_rids=("req-10",),
                )
                chat, comp = self._make_endpoints(tm)
                raw_req = _FakeRequest(disconnected=True)

                async def _cancel_during_prepull():
                    if endpoint == "chat":
                        adapted, proc = chat._convert_to_internal_request(
                            ChatCompletionRequest(
                                model="test-model",
                                messages=[{"role": "user", "content": "hi"}],
                                stream=True,
                                rid="req-1",
                            ),
                            raw_req,
                        )
                        coro = chat._handle_streaming_request(adapted, proc, raw_req)
                    elif endpoint == "completions":
                        adapted, proc = comp._convert_to_internal_request(
                            CompletionRequest(
                                model="test-model",
                                prompt="hi",
                                stream=True,
                                rid="req-1",
                            ),
                            raw_req,
                        )
                        coro = comp._handle_streaming_request(adapted, proc, raw_req)
                    else:
                        coro = http_server.serve_generate_request(
                            GenerateReqInput(text="hi", stream=True, rid="req-1"),
                            raw_req,
                        )
                    task = asyncio.create_task(coro)
                    await tm.gen_started.wait()
                    await asyncio.sleep(0)
                    task.cancel()
                    with self.assertRaises(asyncio.CancelledError):
                        await task

                prior = http_server._global_state
                http_server.set_global_state(SimpleNamespace(tokenizer_manager=tm))
                try:
                    asyncio.run(_cancel_during_prepull())
                finally:
                    http_server._global_state = prior

                self.assertTrue(tm.gen_closed)
                self.assertEqual(tm.aborted_calls, [("req-1", True)])
                self.assertEqual(tm.live_rids, {"req-10"})

        # (b) Disconnect AFTER prepull_sse_stream succeeds, BEFORE body iteration begins
        for endpoint in ("chat", "completions", "generate"):
            with self.subTest(phase="after_prepull_before_body", endpoint=endpoint):
                tm = _RecordingTokenizerManager(
                    events=[_chunk(rid="req-1", text="hello", completion_tokens=1)],
                    block_after_first=True,
                    live_rids=("req-10",),
                )
                chat, comp = self._make_endpoints(tm)
                raw_req = _FakeRequest()

                async def _disconnect_before_body_iteration():
                    if endpoint == "chat":
                        resp = await chat.handle_request(
                            ChatCompletionRequest(
                                model="test-model",
                                messages=[{"role": "user", "content": "hi"}],
                                stream=True,
                                rid="req-1",
                            ),
                            raw_req,
                        )
                    elif endpoint == "completions":
                        resp = await comp.handle_request(
                            CompletionRequest(
                                model="test-model",
                                prompt="hi",
                                stream=True,
                                rid="req-1",
                            ),
                            raw_req,
                        )
                    else:
                        resp = await http_server.serve_generate_request(
                            GenerateReqInput(text="hi", stream=True, rid="req-1"),
                            raw_req,
                        )

                    # Prepull succeeded so generate_request yielded chunk 1 and is still open.
                    self.assertFalse(tm.gen_closed)

                    # Simulate ASGI disconnect arriving immediately before body iteration starts.
                    scope = {
                        "type": "http",
                        "asgi": {"spec_version": "2.3"},
                    }

                    async def immediate_disconnect_receive():
                        return {"type": "http.disconnect"}

                    async def fail_on_start_send(message):
                        if message["type"] == "http.response.start":
                            await asyncio.sleep(0.05)

                    await resp(scope, immediate_disconnect_receive, fail_on_start_send)

                prior = http_server._global_state
                http_server.set_global_state(SimpleNamespace(tokenizer_manager=tm))
                try:
                    asyncio.run(_disconnect_before_body_iteration())
                finally:
                    http_server._global_state = prior

                self.assertTrue(tm.gen_closed)
                self.assertEqual(tm.aborted_calls, [("req-1", True)])
                self.assertEqual(tm.live_rids, {"req-10"})

    def test_midstream_503_after_first_chunk_emits_sse_error_not_http_exception(self):
        midstream_events = [
            _chunk(rid="req-1", text="Hello", completion_tokens=1),
            _chunk(
                rid="req-1",
                text="Hello",
                completion_tokens=1,
                finish_reason={
                    "type": "abort",
                    "status_code": HTTPStatus.SERVICE_UNAVAILABLE,
                    "message": "midstream capacity exhausted",
                },
            ),
        ]

        for endpoint in ("chat", "completions", "generate"):
            with self.subTest(endpoint=endpoint):
                tm = _RecordingTokenizerManager(events=midstream_events)
                chat, comp = self._make_endpoints(tm)
                raw_req = _FakeRequest()

                async def _run_midstream():
                    if endpoint == "chat":
                        resp = await chat.handle_request(
                            ChatCompletionRequest(
                                model="test-model",
                                messages=[{"role": "user", "content": "hi"}],
                                stream=True,
                                rid="req-1",
                            ),
                            raw_req,
                        )
                        return await _collect_streaming_response(resp)
                    if endpoint == "completions":
                        resp = await comp.handle_request(
                            CompletionRequest(
                                model="test-model",
                                prompt="hi",
                                stream=True,
                                rid="req-1",
                            ),
                            raw_req,
                        )
                        return await _collect_streaming_response(resp)
                    resp = await http_server.serve_generate_request(
                        GenerateReqInput(text="hi", stream=True, rid="req-1"),
                        raw_req,
                    )
                    return await _collect_streaming_response(resp)

                prior = http_server._global_state
                http_server.set_global_state(SimpleNamespace(tokenizer_manager=tm))
                try:
                    status, chunks = asyncio.run(_run_midstream())
                finally:
                    http_server._global_state = prior

                payload = b"".join(chunks).decode("utf-8")
                self.assertEqual(status, 200)
                self.assertIn("Hello", payload)
                self.assertIn("midstream capacity exhausted", payload)
                self.assertIn("data: [DONE]", payload)
                self.assertTrue(tm.gen_closed)


if __name__ == "__main__":
    unittest.main()
