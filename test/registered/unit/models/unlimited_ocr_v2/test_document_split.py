"""Regression tests for server-side Unlimited-OCR document splitting."""

import asyncio
import itertools
import json
import unittest
from types import SimpleNamespace

from sglang.srt.utils.json_response import ORJSONResponse

from sglang.srt.configs.unlimited_ocr_v2 import UocrDocumentConfig
from sglang.srt.entrypoints.openai.protocol import (
    ChatCompletionRequest,
    ChatCompletionResponse,
    ChatCompletionResponseChoice,
    ChatMessage,
    UsageInfo,
)
from sglang.srt.models.unlimited_ocr_v2_support import chat as serving_chat_doc_split
from sglang.srt.models.unlimited_ocr_v2_support import document_split as doc_split
from sglang.srt.models.unlimited_ocr_v2_support.retained_window import (
    RetainedWindow,
)
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _plan_batches(
    *,
    n_pages,
    image_mode,
    context_length=10**6,
    max_completion_tokens=1,
    max_batch_pages=None,
    overlap_pages=1,
):
    return doc_split.plan_batches(
        n_pages=n_pages,
        image_mode=image_mode,
        context_length=context_length,
        max_completion_tokens=max_completion_tokens,
        max_batch_pages=max_batch_pages,
        overlap_pages=overlap_pages,
    )


class TestDocSplit(CustomTestCase):
    def test_batches_overlap_by_one_page(self):
        # 964 - reserve 64 - one completion token fits three 274-token pages.
        batches = _plan_batches(n_pages=5, image_mode="base", context_length=964)
        self.assertEqual(batches, [(0, 3, 0), (2, 5, 3)])

    def test_blank_first_overlap_page_keeps_owned_pages_aligned(self):
        """A blank first overlap page must not shift ownership and drop an owned page."""
        owned, observed, expected = doc_split.select_batch_output(
            text="<PAGE><PAGE>owned1<PAGE>owned2", input_pages=3, context_pages=1
        )
        self.assertEqual(owned, "<PAGE>owned1<PAGE>owned2")
        self.assertEqual((observed, expected), (3, 3))

    def test_a_reused_window_keeps_a_blank_first_page(self):
        """A reused window's first marker is spliced in and hidden, so its answer
        opens with a body; dropping an empty one would shift every page up."""
        owned, observed, expected = doc_split.select_batch_output(
            text="<PAGE>owned2<PAGE>owned3",
            input_pages=3,
            context_pages=0,
            leads_with_body=True,
        )
        self.assertEqual(owned, "<PAGE><PAGE>owned2<PAGE>owned3")
        self.assertEqual((observed, expected), (3, 3))
        # A non-blank first page is unaffected.
        owned, observed, expected = doc_split.select_batch_output(
            text="owned1<PAGE>owned2",
            input_pages=2,
            context_pages=0,
            leads_with_body=True,
        )
        self.assertEqual(owned, "<PAGE>owned1<PAGE>owned2")
        self.assertEqual((observed, expected), (2, 2))

    def test_ten_pages_survive_three_batches_exactly_once(self):
        pages = [f"page-{i}-body" for i in range(10)]
        plan = _plan_batches(
            n_pages=10, image_mode="base", context_length=20000, max_batch_pages=4
        )
        self.assertEqual(plan, [(0, 4, 0), (3, 7, 4), (6, 10, 7)])
        chunks = []
        for lo, hi, emit_from in plan:
            text = "<PAGE>" + "<PAGE>".join(pages[lo:hi])
            owned, _, _ = doc_split.select_batch_output(
                text=text, input_pages=hi - lo, context_pages=emit_from - lo
            )
            chunks.append(owned)
        self.assertEqual("".join(chunks).split("<PAGE>")[1:], pages)


class TestStreamOwnedText(CustomTestCase):
    """Streamed text cannot be taken back, so every prefix of a window's output
    must own a prefix of what the finished window owns."""

    CASES = (
        # (output, input_pages, context_pages, leads_with_body)
        ("<PAGE>ctx<PAGE>a1<PAGE>b2<PAGE>extra", 3, 1, False),
        ("body1<PAGE>body2<PAGE>surplus", 2, 0, True),
        ("<PAGE>a<PAGE><PAGE>c", 3, 0, False),
    )

    def test_every_prefix_streams_a_prefix_of_the_final_answer(self):
        for text, pages, ctx, leads in self.CASES:
            with self.subTest(text=text):
                final, _, _ = doc_split.select_batch_output(
                    text=text,
                    input_pages=pages,
                    context_pages=ctx,
                    leads_with_body=leads,
                )
                sent = ""
                for n in range(len(text) + 1):
                    owned = doc_split.stream_owned_text(
                        text=text[:n],
                        input_pages=pages,
                        context_pages=ctx,
                        leads_with_body=leads,
                    )
                    self.assertTrue(owned.startswith(sent), (n, owned, sent))
                    self.assertTrue(final.startswith(owned), (n, owned, final))
                    sent = owned
                self.assertEqual(sent, final)

    def test_a_half_written_marker_is_held_back(self):
        """A partial <PAGE> streamed as body text would duplicate the marker."""
        owned = doc_split.stream_owned_text(
            text="<PAGE>a<PA", input_pages=2, context_pages=0, leads_with_body=False
        )
        self.assertEqual(owned, "<PAGE>a")


class TestPageCapParams(CustomTestCase):
    """The per-page cap is a server setting but rides in the request's
    custom_params, so these merge rules decide whether it applies at all."""

    ARGS = {
        "max_page_tokens": 8000,
        "page_token_id": 128827,
        "eos_token_id": 1,
        "custom_params": None,
    }

    def test_a_request_cannot_raise_the_server_threshold(self):
        """A client cap above the server's would let a window outgrow the
        context sized from the server's cap and write past its req_to_token row."""
        args = {**self.ARGS, "custom_params": {"max_page_tokens": 20000}}
        params = doc_split.page_guard_params(**args)
        self.assertEqual(params["max_page_tokens"], 8000)
        self.assertEqual(
            doc_split.effective_max_page_tokens(
                server_max_page_tokens=8000, custom_params={"max_page_tokens": 20000}
            ),
            8000,
        )


class TestRetainedWindow(CustomTestCase):
    def test_retained_window_release_is_idempotent(self):
        slot = RetainedWindow()
        self.assertTrue(slot.mark_released())
        self.assertFalse(slot.mark_released())


_HF_CONFIG = SimpleNamespace(
    architectures=["UnlimitedOCRV2ForCausalLM"],
    sparse_attention_config={"page_token_id": 128827},
    eos_token_id=1,
)


class _ScriptedWindows:
    """Answers each window of a split document with the next scripted text,
    as the unary chat handler and the tokenizer manager's stream would."""

    def __init__(self, answers):
        self._answers = list(answers)
        self._served = 0

    def _next_answer(self) -> str:
        answer = self._answers[self._served]
        self._served += 1
        return answer

    async def handle_window(self, sub, raw_request):
        answer = self._next_answer()
        return ChatCompletionResponse(
            id=sub.rid,
            model="m",
            choices=[
                ChatCompletionResponseChoice(
                    index=0,
                    message=ChatMessage(role="assistant", content=answer),
                    finish_reason="stop",
                    meta_info={},
                )
            ],
            usage=UsageInfo(prompt_tokens=10, completion_tokens=3, total_tokens=13),
        )

    async def generate_request(self, adapted, raw_request):
        answer = self._next_answer()
        # Cumulative text, as the stream reports it without incremental output.
        cuts = sorted({len(answer) // 3, 2 * len(answer) // 3, len(answer)})
        for cut in cuts:
            done = cut == len(answer)
            yield {
                "text": answer[:cut],
                "meta_info": {
                    "prompt_tokens": 10,
                    "completion_tokens": 3,
                    "finish_reason": {"type": "stop", "matched": 1} if done else None,
                },
            }


def _splitter(windows: _ScriptedWindows, *, config=None):
    tokenizer_manager = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=_HF_CONFIG),
        max_req_input_len=10**6,
        rid_to_state={},
        generate_request=windows.generate_request,
        release_uocr_doc=lambda doc_id: None,
    )
    serving = SimpleNamespace(
        tokenizer_manager=tokenizer_manager,
        template_manager=SimpleNamespace(chat_template_name="unlimited-ocr"),
        _effective_tools=lambda request: None,
        _should_return_input_ids=lambda request: False,
        _should_return_output_ids=lambda request: False,
        reasoning_parser=None,
        _validate_request=lambda request, **kwargs: None,
        create_error_response=lambda message: message,
        create_streaming_error_response=lambda message: message,
        _request_id_prefix=lambda: "chatcmpl-",
        _reported_prompt_tokens=lambda meta: meta["prompt_tokens"],
        _convert_to_internal_request=lambda sub, raw: (
            SimpleNamespace(rid=sub.rid),
            None,
        ),
    )
    return serving_chat_doc_split.ChatDocSplitter(
        serving,
        handle_window=windows.handle_window,
        config=UocrDocumentConfig() if config is None else config,
    )


def _document_request(n_pages: int, *, stream: bool) -> ChatCompletionRequest:
    content = [
        {"type": "image_url", "image_url": {"url": f"img{i}"}} for i in range(n_pages)
    ]
    content.append(
        {"type": "text", "text": "<PAGE><image>" * n_pages + "Multi page parsing."}
    )
    return ChatCompletionRequest(
        model="m",
        messages=[{"role": "user", "content": content}],
        max_tokens=10**5,
        stream=stream,
    )


async def _serve_unary(plan, answers, n_pages):
    response = await _splitter(_ScriptedWindows(answers))._handle_split_document(
        _document_request(n_pages, stream=False), None, plan, doc_reuse_id=None
    )
    return (
        response.choices[0].message.content,
        response.choices[0].finish_reason,
        response.metadata,
    )


async def _serve_stream(plan, answers, n_pages):
    text, finish = "", None
    async for chunk in _splitter(_ScriptedWindows(answers))._split_document_stream(
        _document_request(n_pages, stream=True), None, plan, doc_reuse_id=None
    ):
        payload = chunk[len("data: ") :].strip()
        if payload == "[DONE]":
            break
        choice = json.loads(payload)["choices"][0]
        text += choice["delta"].get("content") or ""
        finish = choice.get("finish_reason") or finish
    return text, finish


def _answers(lo, hi, *, malformed):
    marker = doc_split.PAGE_MARKER
    clean = [f"p{i}" for i in range(lo, hi)]
    cases = [marker.join(clean)]
    if malformed:
        cases += [
            marker.join([clean[0] + "dup", *clean]),  # repeated first page
            marker.join([*clean, "extra"]),  # over-generation
            "stray" + marker + marker.join(clean),  # text before the first marker
            marker + marker.join(clean),  # one marker too many
            marker.join([clean[0], "", *clean[1:]]),  # a page with no body
        ]
    return cases


def _plans():
    for n_pages, cap in ((3, 2), (4, 2), (5, 3), (10, 4)):
        plan = _plan_batches(
            n_pages=n_pages,
            image_mode="base",
            context_length=10**6,
            max_batch_pages=cap,
        )
        yield n_pages, plan


class TestSplitDocumentAssembly(CustomTestCase):
    """Runs the server's window loop over scripted window answers."""

    MARKER = doc_split.PAGE_MARKER

    def setUp(self):
        override = get_context().override_server_args()
        override.install()
        self.addCleanup(override.restore)

    def test_no_combination_returns_a_wrong_document_silently(self):
        """A wrong assembly must say so: not complete, or extra or empty pages."""

        async def silent_wrong_documents():
            silent = []
            for n_pages, plan in _plans():
                truth = [f"p{i}" for i in range(n_pages)]
                for answers in itertools.product(
                    *[_answers(lo, hi, malformed=True) for lo, hi, _ in plan]
                ):
                    text, _, meta = await _serve_unary(plan, answers, n_pages)
                    flagged = (
                        not meta["doc_split_complete"]
                        or any(meta["doc_split_batch_extra_pages"])
                        or meta["doc_split_empty_pages"]
                    )
                    if text.split(self.MARKER)[1:] != truth and not flagged:
                        silent.append((n_pages, answers))
            return silent

        self.assertEqual(asyncio.run(silent_wrong_documents()), [])

    def test_clean_answers_assemble_exactly(self):
        async def assembled():
            for n_pages, plan in _plans():
                answers = [_answers(lo, hi, malformed=False)[0] for lo, hi, _ in plan]
                yield n_pages, await _serve_unary(plan, answers, n_pages)

        async def check():
            async for n_pages, (text, finish, meta) in assembled():
                with self.subTest(n_pages=n_pages):
                    self.assertEqual(
                        text.split(self.MARKER)[1:], [f"p{i}" for i in range(n_pages)]
                    )
                    self.assertEqual(finish, "stop")
                    self.assertTrue(meta["doc_split_complete"])

        asyncio.run(check())

    def test_a_stream_carries_the_unary_answer(self):
        """Streamed text cannot be taken back, so each window's deltas must add
        up to exactly what the unary path assembles for the same answers."""

        async def mismatches():
            found = []
            for n_pages, plan in _plans():
                for answers in itertools.islice(
                    itertools.product(
                        *[_answers(lo, hi, malformed=True) for lo, hi, _ in plan]
                    ),
                    0,
                    None,
                    7,
                ):
                    unary_text, unary_finish, _ = await _serve_unary(
                        plan, answers, n_pages
                    )
                    stream = await _serve_stream(plan, answers, n_pages)
                    if stream != (unary_text, unary_finish or "stop"):
                        found.append((n_pages, answers, stream, unary_text))
            return found

        self.assertEqual(asyncio.run(mismatches()), [])

    def test_context_rejection_returns_partial_text_and_usage(self):
        """A rejected window must not break accounting for windows that succeeded"""

        async def check(rejected):
            windows = _ScriptedWindows(["p0", "p1", "p2"])
            splitter = _splitter(windows)

            async def handle_window(sub, raw_request):
                response = await windows.handle_window(sub, raw_request)
                if response.choices[0].message.content == f"p{rejected}":
                    return ORJSONResponse(
                        {"message": "exceeds the maximum allowed length"},
                        status_code=400,
                    )
                return response

            splitter._handle_window = handle_window
            request = _document_request(3, stream=False)
            request.max_tokens = 9
            response = await splitter._handle_split_document(
                request, None, [(0, 1, 0), (1, 2, 1), (2, 3, 2)], doc_reuse_id=None
            )
            self.assertEqual(
                response.choices[0].message.content,
                "".join(f"<PAGE>p{i}" for i in range(3) if i != rejected),
            )
            self.assertEqual(response.choices[0].finish_reason, "length")
            self.assertEqual(response.usage.prompt_tokens, 20)
            self.assertEqual(response.usage.completion_tokens, 6)
            self.assertEqual(response.usage.total_tokens, 26)
            meta = response.metadata
            self.assertFalse(meta["doc_split_complete"])
            self.assertEqual(meta["doc_split_incomplete_batches"], [rejected])
            self.assertEqual(meta["doc_split_remaining_completion_tokens"], 3)
            self.assertEqual(meta["doc_split_batch_page_counts"][rejected], 0)
            for key in ("marker_counts", "retractions", "extra_pages"):
                self.assertEqual(meta[f"doc_split_batch_{key}"][rejected], 0)
            self.assertEqual(meta["doc_split_batch_heads"][rejected], "")
            self.assertEqual(meta["doc_split_batch_tails"][rejected], "")

        for rejected in range(3):
            with self.subTest(rejected=rejected):
                asyncio.run(check(rejected))

    def test_disconnect_cancels_a_successor_still_tokenizing(self):
        async def check():
            started = asyncio.Event()
            tasks, released = [], []
            splitter = _splitter(_ScriptedWindows([]))
            manager = splitter._tokenizer_manager
            manager.abort_request = lambda rid: None
            manager.release_uocr_doc = released.append

            async def generate_request(adapted, raw_request):
                if "-w1-" in adapted.rid:
                    tasks.append(asyncio.current_task())
                    started.set()
                    await asyncio.Event().wait()
                yield {
                    "text": "p0",
                    "meta_info": {"prompt_tokens": 10, "completion_tokens": 1},
                }

            manager.generate_request = generate_request
            with serving_chat_doc_split.envs.SGLANG_ENABLE_UOCR_DOC_PREFETCH.override(
                True
            ):
                stream = splitter._split_document_stream(
                    _document_request(2, stream=True),
                    None,
                    [(0, 1, 0), (1, 2, 1)],
                    doc_reuse_id="doc",
                )
                try:
                    await anext(stream)
                    await asyncio.wait_for(started.wait(), timeout=5)
                    await stream.aclose()
                    self.assertEqual(released, ["doc"])
                    self.assertTrue(tasks[0].cancelled())
                finally:
                    await stream.aclose()
                    for task in tasks:
                        task.cancel()
                    await asyncio.gather(*tasks, return_exceptions=True)

        asyncio.run(check())

    def test_early_exit_aborts_the_parked_successor(self):
        """Every early exit must release a successor sent before the current reply"""

        async def check(mode):
            started, release = asyncio.Event(), asyncio.Event()
            successor_tasks, aborted = [], []
            windows = _ScriptedWindows(["p0"])
            splitter = _splitter(windows)
            manager = splitter._tokenizer_manager
            manager.abort_request = aborted.append

            async def handle_window(sub, raw_request):
                if "uocr_doc_after" in sub.custom_params:
                    manager.rid_to_state[sub.rid] = object()
                    successor_tasks.append((sub.rid, asyncio.current_task()))
                    started.set()
                    await asyncio.Event().wait()
                await release.wait()
                if mode == "exception":
                    raise RuntimeError("window failed")
                if mode == "rejected":
                    return ORJSONResponse({"message": "rejected"}, status_code=400)
                response = await windows.handle_window(sub, raw_request)
                if mode in ("abort", "content_filter"):
                    response.choices[0].finish_reason = mode
                if mode == "invalid_usage":
                    response.usage.completion_tokens = sub.max_tokens + 1
                return response

            splitter._handle_window = handle_window
            request = _document_request(2, stream=False)
            request.max_tokens = 3 if mode == "budget" else 6
            with serving_chat_doc_split.envs.SGLANG_ENABLE_UOCR_DOC_PREFETCH.override(
                True
            ):
                task = asyncio.create_task(
                    splitter._handle_split_document(
                        request, None, [(0, 1, 0), (1, 2, 1)], doc_reuse_id="doc"
                    )
                )
                try:
                    await asyncio.wait_for(started.wait(), timeout=5)
                    if mode == "cancel":
                        task.cancel()
                    else:
                        release.set()
                    result = (await asyncio.gather(task, return_exceptions=True))[0]
                finally:
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)
            self.assertEqual(len(successor_tasks), 1)
            rid, successor = successor_tasks[0]
            await asyncio.wait_for(
                asyncio.gather(successor, return_exceptions=True), timeout=5
            )
            self.assertTrue(successor.cancelled())
            self.assertEqual(aborted, [rid])
            if mode == "cancel":
                self.assertIsInstance(result, asyncio.CancelledError)
            elif mode == "exception":
                self.assertIsInstance(result, RuntimeError)
            elif mode == "rejected":
                self.assertEqual(result.status_code, 400)
            elif mode == "invalid_usage":
                self.assertIn("invalid usage accounting", result)
            else:
                self.assertEqual(result.usage.completion_tokens, 3)
                self.assertEqual(result.choices[0].message.content, "<PAGE>p0")
                self.assertEqual(
                    result.choices[0].finish_reason,
                    "length" if mode == "budget" else mode,
                )
                self.assertEqual(
                    result.metadata["doc_split_budget_exhausted"], mode == "budget"
                )

        for mode in (
            "budget",
            "abort",
            "content_filter",
            "invalid_usage",
            "rejected",
            "exception",
            "cancel",
        ):
            with self.subTest(mode=mode):
                asyncio.run(check(mode))


if __name__ == "__main__":
    unittest.main()
