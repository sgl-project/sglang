"""Drive a TokenizerManager stream that ends in an abort, for tests.

The chunks come from the manager's own output path: each delta goes through
`_handle_batch_output`, the abort through `_handle_abort_req`, and the client
reads them through `_wait_one_response`, so queued chunks are coalesced as they
are when the client falls behind.
"""

from __future__ import annotations

import asyncio
from array import array
from typing import Any, Dict, List, Optional, Sequence, Union

import msgspec

from sglang.srt.managers.io_struct import (
    AbortReq,
    BatchStrOutput,
    BatchTokenIDOutput,
    GenerateReqInput,
    RequestOutputStats,
)
from sglang.srt.managers.tokenizer_manager import ReqState, TokenizerManager
from sglang.srt.observability.req_time_stats import APIServerReqTimeStats

# Each output token's logprob, so a test can count what reaches the client.
_LOGPROB_STEP = -0.25


def _request_stats() -> RequestOutputStats:
    return RequestOutputStats(
        prompt_tokens=2,
        cached_tokens=0,
        cached_tokens_details=None,
        retraction_count=0,
        image_tokens=0,
        audio_tokens=0,
        video_tokens=0,
        time_stats=None,
    )


def batch_output(
    rid: str,
    *,
    delta: Optional[str],
    token_id: int,
    completion_tokens: int,
    finished_reason: Optional[Dict[str, Any]] = None,
) -> Union[BatchStrOutput, BatchTokenIDOutput]:
    """One row carrying one token; every other field is empty. With `delta`
    None it is a BatchTokenIDOutput row (ids, no text), as the scheduler sends
    it under --skip-tokenizer-init."""
    cls = BatchTokenIDOutput if delta is None else BatchStrOutput
    values: Dict[str, Any] = {
        "rids": [rid],
        "finished_reasons": [finished_reason],
        "output_ids_flat": array("q", [token_id]),
        "output_ids_offsets": [0, 1],
        "request_stats": [_request_stats()],
        "completion_tokens": [completion_tokens],
        "output_token_logprobs_val": [[_LOGPROB_STEP * token_id]],
        "output_token_logprobs_idx": [[token_id]],
    }
    if delta is not None:
        values["output_strs"] = [delta]
    for field in msgspec.structs.fields(cls):
        if field.name in values:
            continue
        if field.default is msgspec.NODEFAULT and (
            field.default_factory is msgspec.NODEFAULT
        ):
            # Per-request lists: one empty or unset entry for the single row.
            values[field.name] = [None] if "hidden" in field.name else [[]]
    return cls(**values)


def make_stream_manager(
    *, incremental: bool, skip_tokenizer_init: bool = False
) -> TokenizerManager:
    """A TokenizerManager with only the state its output path reads.
    `skip_tokenizer_init` makes it a token-id server (BatchTokenIDOutput)."""
    tm = TokenizerManager.__new__(TokenizerManager)
    tm.incremental_streaming_output = incremental
    tm.rid_to_state = {}
    tm.enable_metrics = False
    tm.enable_lora = False
    tm.skip_tokenizer_init = skip_tokenizer_init
    tm.dump_requests_folder = ""
    tm.crash_dump_folder = ""
    tm.canary_info_hook = None
    tm.request_logger = _NullLogger()
    tm.request_metrics_exporter_manager = _NullExporter()
    return tm


class _NullLogger:
    log_requests = False

    def log_finished_request(self, *args, **kwargs) -> None:
        pass


class _NullExporter:
    def exporter_enabled(self) -> bool:
        return False


def make_stream_state(
    tm: TokenizerManager,
    rid: str,
    *,
    return_logprob: bool = False,
    return_text_in_logprobs: bool = False,
) -> ReqState:
    obj = GenerateReqInput(
        text="Hi",
        stream=True,
        return_logprob=return_logprob,
        return_text_in_logprobs=return_text_in_logprobs,
    )
    obj.rid = rid
    obj.normalize_batch_and_arguments()
    state = ReqState(
        out_list=[],
        finished=False,
        event=asyncio.Event(),
        obj=obj,
        time_stats=APIServerReqTimeStats(),
    )
    tm.rid_to_state[rid] = state
    return state


async def stream_until_abort(
    tm: TokenizerManager,
    state: ReqState,
    deltas: Sequence[str],
    *,
    read_after: Sequence[int] = (),
    abort: Optional[AbortReq] = None,
    finish_reason: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """The chunks a client reads for `deltas`, then an abort.

    The client reads a chunk after each delta whose index is in `read_after`;
    the deltas after the last read are still queued at the abort, and come out
    coalesced with it. Delta i is token 100 + i. On a token-id manager
    (skip_tokenizer_init) the rows carry no text; `deltas` only sets how many.
    With `finish_reason`, the scheduler finishes the request on the last row
    instead (a normal finish, or the abort of a running request) and no
    AbortReq is sent.
    """
    rid = state.obj.rid
    stream = tm._wait_one_response(state.obj)
    chunks = []
    for i, delta in enumerate(deltas):
        await tm._handle_batch_output(
            batch_output(
                rid,
                delta=None if tm.skip_tokenizer_init else delta,
                token_id=100 + i,
                completion_tokens=i + 1,
                finished_reason=finish_reason if i == len(deltas) - 1 else None,
            )
        )
        if i in read_after:
            chunks.append(await anext(stream))
    if finish_reason is None:
        tm._handle_abort_req(abort or AbortReq(rid=rid))
    async for chunk in stream:
        chunks.append(chunk)
    return chunks


def abort_stream_chunks(
    deltas: Sequence[str],
    *,
    incremental: bool,
    rid: str = "abort-stream",
    read_after: Sequence[int] = (),
    return_logprob: bool = False,
    token_id_output: bool = False,
) -> List[Dict[str, Any]]:
    """`stream_until_abort` on a fresh manager, run to completion."""
    tm = make_stream_manager(
        incremental=incremental, skip_tokenizer_init=token_id_output
    )
    state = make_stream_state(tm, rid, return_logprob=return_logprob)
    return asyncio.run(stream_until_abort(tm, state, deltas, read_after=read_after))
