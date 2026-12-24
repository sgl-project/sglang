"""Unit tests for cumulative streaming output_ids consistency in TokenizerManager.

Covers:
  - Client disconnect polling interleaving producer appends on cumulative streams
  - Multi-lane _stream_batch_responses preserving per-chunk output_ids snapshots
  - Preserving zero-copy producer accumulation and single-stream backlog path
  - Preserving incremental coalescing, non-streaming, and finished chunk behavior
  - Bounding cumulative output_ids slices in StreamingHarmonyContext by completion_tokens
"""

import asyncio
import unittest
from array import array
from unittest.mock import MagicMock, Mock, patch

import msgspec

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.entrypoints.context import StreamingHarmonyContext  # noqa: E402
from sglang.srt.managers.io_struct import (  # noqa: E402
    BatchStrOutput,
    BatchTokenIDOutput,
    GenerateReqInput,
    RequestOutputStats,
)
from sglang.srt.managers.tokenizer_manager import (  # noqa: E402
    ReqState,
    TokenizerManager,
)
from sglang.srt.observability.req_time_stats import APIServerReqTimeStats  # noqa: E402
from sglang.srt.runtime_context import get_context  # noqa: E402

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_PER_REQUEST_INT_FIELDS = frozenset(
    {
        "completion_tokens",
        "reasoning_tokens",
        "spec_verify_ct",
        "spec_accepted_drafts",
        "spec_num_correct_drafts",
        "spec_num_block_accept_tokens",
        "spec_num_cap_tokens",
    }
)
_PER_REQUEST_FLOAT_FIELDS = frozenset({"output_token_entropy_val"})
_PER_REQUEST_NESTED_LIST_FIELDS = frozenset(
    {
        "input_token_logprobs_val",
        "input_token_logprobs_idx",
        "output_token_logprobs_val",
        "output_token_logprobs_idx",
        "input_top_logprobs_val",
        "input_top_logprobs_idx",
        "output_top_logprobs_val",
        "output_top_logprobs_idx",
        "input_token_ids_logprobs_val",
        "input_token_ids_logprobs_idx",
        "output_token_ids_logprobs_val",
        "output_token_ids_logprobs_idx",
        "spec_correct_drafts_histogram",
        "spec_cap_lens_histogram",
    }
)
_PER_REQUEST_OPTIONAL_FIELDS = frozenset(
    {
        "output_hidden_states",
        "routed_experts",
        "indexer_topk",
        "placeholder_tokens_idx",
        "placeholder_tokens_val",
    }
)


class _CountedList(list):
    """List subclass that counts how many elements were copied via .copy()."""

    copied = 0

    def copy(self):
        self.copied += len(self)
        return super().copy()


def _make_tokenizer_manager(case, *, incremental: bool = False) -> TokenizerManager:
    override = get_context().override_server_args(speculative_algorithm=None)
    override.install()
    case.addCleanup(override.restore)

    tm = TokenizerManager.__new__(TokenizerManager)
    tm.server_args = MagicMock()
    tm.server_args.tokenizer_worker_num = 1
    tm.rid_to_state = {}
    tm.enable_metrics = False
    tm.enable_lora = False
    tm.incremental_streaming_output = incremental
    tm.skip_tokenizer_init = False
    tm.dump_requests_folder = ""
    tm.crash_dump_folder = ""
    tm.canary_info_hook = None
    tm.request_logger = Mock()
    tm.request_metrics_exporter_manager = Mock()
    tm.request_metrics_exporter_manager.exporter_enabled.return_value = False
    tm._dispatch_to_scheduler = Mock()
    return tm


def _make_req_state(rid: str = "test_rid", *, stream: bool = True) -> ReqState:
    obj = Mock(spec=GenerateReqInput)
    obj.rid = rid
    obj.stream = stream
    obj.background = False
    obj.return_logprob = False
    obj.return_routed_experts = False
    obj.return_sampling_mask = False
    obj.lora_path = None
    obj.log_metrics = False
    return ReqState(
        out_list=[],
        finished=False,
        event=asyncio.Event(),
        obj=obj,
        time_stats=APIServerReqTimeStats(),
        output_ids=_CountedList(),
    )


def _request_stats() -> RequestOutputStats:
    return RequestOutputStats(
        prompt_tokens=8,
        cached_tokens=0,
        cached_tokens_details=None,
        retraction_count=0,
        image_tokens=0,
        audio_tokens=0,
        video_tokens=0,
        time_stats=None,
    )


def _make_batch_output(
    rid: str,
    token_ids: list[int],
    *,
    text: str | None = None,
    completion_tokens: int,
    finished: bool = False,
):
    cls = BatchStrOutput if text is not None else BatchTokenIDOutput
    kwargs = {
        "rids": [rid],
        "finished_reasons": [{"type": "stop"} if finished else None],
        "output_ids_flat": array("q", token_ids),
        "output_ids_offsets": [0, len(token_ids)],
        "request_stats": [_request_stats()],
        "completion_tokens": [completion_tokens],
        "reasoning_tokens": [0],
        "output_token_sampling_mask": None,
    }
    if cls is BatchStrOutput:
        kwargs["output_strs"] = [text]

    for f in msgspec.structs.fields(cls):
        if f.name in kwargs:
            continue
        if f.name in _PER_REQUEST_INT_FIELDS:
            kwargs[f.name] = [0]
        elif f.name in _PER_REQUEST_FLOAT_FIELDS:
            kwargs[f.name] = [0.0]
        elif f.name in _PER_REQUEST_NESTED_LIST_FIELDS:
            kwargs[f.name] = [[]]
        elif f.name in _PER_REQUEST_OPTIONAL_FIELDS:
            kwargs[f.name] = [None]
        elif (
            f.default is not msgspec.NODEFAULT
            or f.default_factory is not msgspec.NODEFAULT
        ):
            continue
        else:
            kwargs[f.name] = [[]]
    return cls(**kwargs)


async def _produce(
    tm: TokenizerManager,
    state: ReqState,
    token_ids: list[int],
    *,
    with_text: bool = False,
    finished: bool = False,
) -> None:
    batch = _make_batch_output(
        state.obj.rid,
        token_ids,
        text="".join(
            chr(ord("a") + (i % 26))
            for i in range(
                len(state.output_ids), len(state.output_ids) + len(token_ids)
            )
        )
        if with_text
        else None,
        completion_tokens=len(state.output_ids) + len(token_ids),
        finished=finished,
    )
    await tm._handle_batch_output(batch)


class TestCumulativeStreamSnapshot(CustomTestCase):
    def test_disconnect_poll_interleaving_keeps_cumulative_frame_consistent(self):
        for with_text in (False, True):
            with self.subTest(with_text=with_text):
                tm = _make_tokenizer_manager(self)
                state = _make_req_state("disconnect_interleave")
                tm.rid_to_state[state.obj.rid] = state

                async def drive():
                    await _produce(tm, state, [101], with_text=with_text)

                    async def is_disconnected():
                        await _produce(tm, state, [102, 103, 104], with_text=with_text)
                        return False

                    request = Mock()
                    request.is_disconnected = is_disconnected
                    stream = tm._stream_one_response(state.obj, state, request)
                    try:
                        packet = await anext(stream)
                    finally:
                        await stream.aclose()
                    return packet

                packet = asyncio.run(drive())
                self.assertEqual(
                    len(packet["output_ids"]),
                    packet["meta_info"]["completion_tokens"],
                )
                self.assertEqual(packet["output_ids"], [101, 102, 103, 104])
                self.assertEqual(packet["meta_info"]["completion_tokens"], 4)
                if with_text:
                    self.assertEqual(packet["text"], "abcd")
                self.assertEqual(state.output_ids.copied, 0)

    def test_disconnect_poll_still_aborts_when_client_disconnected(self):
        tm = _make_tokenizer_manager(self)
        state = _make_req_state("disconnect_abort")
        tm.rid_to_state[state.obj.rid] = state

        async def drive():
            await _produce(tm, state, [101], with_text=True)

            async def is_disconnected():
                return True

            request = Mock()
            request.is_disconnected = is_disconnected
            chunks = []
            stream = tm._stream_one_response(state.obj, state, request)
            try:
                async for chunk in stream:
                    chunks.append(chunk)
            finally:
                await stream.aclose()
            return chunks

        with self.assertRaisesRegex(ValueError, "type 3"):
            asyncio.run(drive())
        self.assertTrue(state.abort_sent)
        tm._dispatch_to_scheduler.assert_called_once()

    def test_disconnect_poll_interleaving_finishing_request_delivers_final_chunk(self):
        tm = _make_tokenizer_manager(self)
        state = _make_req_state("disconnect_finish")
        tm.rid_to_state[state.obj.rid] = state

        async def drive():
            await _produce(tm, state, [101], with_text=True, finished=False)

            async def is_disconnected():
                await _produce(tm, state, [102, 103], with_text=True, finished=True)
                return False

            request = Mock()
            request.is_disconnected = is_disconnected
            stream = tm._stream_one_response(state.obj, state, request)
            packets = [chunk async for chunk in stream]
            return packets

        packets = asyncio.run(drive())
        self.assertEqual(len(packets), 1)
        packet = packets[0]
        self.assertEqual(packet["output_ids"], [101, 102, 103])
        self.assertEqual(packet["text"], "abc")
        self.assertEqual(packet["meta_info"]["completion_tokens"], 3)
        self.assertEqual(packet["meta_info"]["finish_reason"], {"type": "stop"})

    def test_batch_stream_freezes_output_ids_across_lane_interleaving(self):
        for with_text in (False, True):
            with self.subTest(with_text=with_text):
                tm = _make_tokenizer_manager(self)
                states = [
                    _make_req_state("lane-a"),
                    _make_req_state("lane-b"),
                ]
                for state in states:
                    tm.rid_to_state[state.obj.rid] = state

                async def drive():
                    for state in states:
                        await _produce(tm, state, [101], with_text=with_text)
                    generators = [tm._stream_one_response(s.obj, s) for s in states]
                    batch = tm._stream_batch_responses(
                        generators, [s.obj.rid for s in states]
                    )
                    try:
                        first = await anext(batch)
                        for state in states:
                            await _produce(
                                tm, state, [102, 103, 104], with_text=with_text
                            )
                        second = await anext(batch)
                    finally:
                        await batch.aclose()
                    return first, second

                first, second = asyncio.run(drive())
                self.assertEqual({first["index"], second["index"]}, {0, 1})
                self.assertEqual(first["output_ids"], [101])
                self.assertEqual(second["output_ids"], [101])
                self.assertEqual(first["meta_info"]["completion_tokens"], 1)
                self.assertEqual(second["meta_info"]["completion_tokens"], 1)
                if with_text:
                    self.assertEqual(first["text"], "a")
                    self.assertEqual(second["text"], "a")

    def test_backlogged_single_stream_avoids_copying_output_ids(self):
        tm = _make_tokenizer_manager(self)
        state = _make_req_state("backlog_zero_copy")
        tm.rid_to_state[state.obj.rid] = state

        async def drive():
            for token in range(128):
                await _produce(tm, state, [token])
            copied_before_consume = state.output_ids.copied
            stream = tm._stream_one_response(state.obj, state)
            try:
                packet = await anext(stream)
                copied_after_consume = state.output_ids.copied
            finally:
                await stream.aclose()
            return copied_before_consume, copied_after_consume, packet

        copied_before, copied_after, packet = asyncio.run(drive())
        self.assertEqual(copied_before, 0)
        self.assertEqual(copied_after, 0)
        self.assertEqual(packet["output_ids"], list(range(128)))
        self.assertEqual(packet["meta_info"]["completion_tokens"], 128)

    def test_incremental_coalescing_and_non_stream_and_final_chunk_preserved(self):
        for with_text in (False, True):
            with self.subTest(with_text=with_text):
                # Incremental coalescing keeps deltas and does not copy state.output_ids.
                tm = _make_tokenizer_manager(self, incremental=True)
                inc_state = _make_req_state("incremental")
                tm.rid_to_state[inc_state.obj.rid] = inc_state

                async def drive_incremental():
                    await _produce(tm, inc_state, [101], with_text=with_text)
                    await _produce(tm, inc_state, [102, 103], with_text=with_text)
                    stream = tm._stream_one_response(inc_state.obj, inc_state)
                    try:
                        return await anext(stream)
                    finally:
                        await stream.aclose()

                inc_packet = asyncio.run(drive_incremental())
                self.assertEqual(inc_packet["output_ids"], [101, 102, 103])
                self.assertEqual(inc_packet["meta_info"]["completion_tokens"], 3)
                self.assertEqual(inc_state.output_ids.copied, 0)

                # Non-streaming emits only the finished output.
                tm_nonstream = _make_tokenizer_manager(self, incremental=False)
                nonstream_state = _make_req_state("nonstream", stream=False)
                tm_nonstream.rid_to_state[nonstream_state.obj.rid] = nonstream_state

                async def drive_nonstream():
                    await _produce(
                        tm_nonstream, nonstream_state, [101], with_text=with_text
                    )
                    intermediate_len = len(nonstream_state.out_list)
                    await _produce(
                        tm_nonstream,
                        nonstream_state,
                        [102, 103],
                        with_text=with_text,
                        finished=True,
                    )
                    stream = tm_nonstream._stream_one_response(
                        nonstream_state.obj, nonstream_state
                    )
                    try:
                        return intermediate_len, await anext(stream)
                    finally:
                        await stream.aclose()

                intermediate_len, nonstream_packet = asyncio.run(drive_nonstream())
                self.assertEqual(intermediate_len, 0)
                self.assertEqual(nonstream_packet["output_ids"], [101, 102, 103])
                self.assertEqual(nonstream_packet["meta_info"]["completion_tokens"], 3)

                # Cumulative final chunk copies once (in _handle_batch_output).
                tm_final = _make_tokenizer_manager(self, incremental=False)
                final_state = _make_req_state("cumulative_final")
                tm_final.rid_to_state[final_state.obj.rid] = final_state

                async def drive_final():
                    await _produce(tm_final, final_state, [101], with_text=with_text)
                    await _produce(
                        tm_final,
                        final_state,
                        [102, 103],
                        with_text=with_text,
                        finished=True,
                    )
                    stream = tm_final._stream_one_response(final_state.obj, final_state)
                    try:
                        return await anext(stream)
                    finally:
                        await stream.aclose()

                final_packet = asyncio.run(drive_final())
                self.assertEqual(final_packet["output_ids"], [101, 102, 103])
                self.assertEqual(final_packet["meta_info"]["completion_tokens"], 3)
                self.assertEqual(final_state.output_ids.copied, 3)

    def test_harmony_context_bounds_overgrown_cumulative_output_ids_by_completion_tokens(
        self,
    ):
        processed: list[int] = []
        fake_parser = MagicMock()
        fake_parser.messages = []
        fake_parser.process.side_effect = processed.append

        with (
            patch(
                "sglang.srt.entrypoints.context.get_streamable_parser_for_assistant",
                return_value=fake_parser,
            ),
            patch(
                "sglang.srt.entrypoints.context.get_encoding",
                return_value=MagicMock(),
            ),
        ):
            # Cumulative chunk where output_ids aliased a live list that grew past completion_tokens.
            ctx = StreamingHarmonyContext([], {})
            ctx.append_output(
                {
                    "output_ids": [10, 11, 12, 13],
                    "meta_info": {"completion_tokens": 1},
                }
            )
            self.assertEqual(processed, [10])
            ctx.append_output(
                {
                    "output_ids": [10, 11, 12, 13],
                    "meta_info": {"completion_tokens": 4},
                }
            )
            self.assertEqual(processed, [10, 11, 12, 13])

            # Incremental mode continues to consume deltas when len(output_ids) < completion_tokens.
            processed.clear()
            inc_ctx = StreamingHarmonyContext([], {})
            inc_ctx.append_output(
                {
                    "output_ids": [10],
                    "meta_info": {"completion_tokens": 1},
                }
            )
            inc_ctx.append_output(
                {
                    "output_ids": [11, 12],
                    "meta_info": {"completion_tokens": 3},
                }
            )
            self.assertEqual(processed, [10, 11, 12])


if __name__ == "__main__":
    unittest.main(verbosity=2)
