"""Tests for /ws/session binary streaming and StreamingSession governance."""

from __future__ import annotations

import asyncio
import gc
import io
import json
import math
import struct
import time
import weakref
from array import array
from contextlib import contextmanager
from http import HTTPStatus
from types import SimpleNamespace as NS
from typing import Annotated
from unittest.mock import patch

import pytest
from fastapi import Body, FastAPI, HTTPException
from fastapi.testclient import TestClient
from PIL import Image
from starlette.websockets import WebSocketDisconnect

from sglang.srt.arg_groups.serving_hook import handle_streaming_session_validation
from sglang.srt.entrypoints import http_server
from sglang.srt.entrypoints.session_ws import (
    WS_MAX_PENDING_EVENTS,
    SessionFrameTooLargeError,
    SessionProtocolError,
    SessionWebSocketConnection,
    decode_ws_binary_frame,
    encode_ws_binary_frame,
    handle_session_websocket,
)
from sglang.srt.managers.io_struct import (
    CloseSessionReqInput,
    CloseSessionReqOutput,
    GenerateReqInput,
    OpenSessionReqInput,
    SessionParams,
    TokenizedGenerateReqInput,
)
from sglang.srt.managers.req import Req
from sglang.srt.managers.req_types import FINISH_ABORT, FINISH_LENGTH
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.scheduler_components.pool_stats_observer import (
    SchedulerPoolStatsObserver,
)
from sglang.srt.managers.tokenizer_control_mixin import TokenizerControlMixin
from sglang.srt.managers.tokenizer_manager import TokenizerManager
from sglang.srt.multimodal.media_io import load_image
from sglang.srt.observability.metrics_collector import SchedulerMetricsCollector
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.server_args import ServerArgs
from sglang.srt.session.governance import (
    SessionOwnerTable,
    SessionUnauthorizedError,
    extract_explicit_owner_token_from_headers,
    extract_owner_token_from_headers,
    format_session_token,
    hash_owner_token,
    owner_matches,
    resolve_streaming_session_timeout,
    validate_timeout,
)
from sglang.srt.session.session_controller import SessionController
from sglang.srt.utils.auth import add_api_key_middleware
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=8, suite="base-a-test-cpu")


def _jpeg(w: int, h: int, color: tuple[int, int, int]) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (w, h), color=color).save(buf, format="JPEG", quality=85)
    return buf.getvalue()


def _fake_cache() -> NS:
    radix, sess = [], []
    return NS(
        released_radix=radix,
        released_session=sess,
        release_radix_session=radix.append,
        release_session=sess.append,
        streaming_session_reusable_prefix_len=lambda _sid: 0,
    )


def _open_req(sid: str, *, streaming: bool = True, **kw) -> OpenSessionReqInput:
    return OpenSessionReqInput(
        session_id=sid, capacity_of_str_len=128, streaming=streaming, **kw
    )


def _tok_turn(
    rid: str, ids: list[int], sp: SessionParams, *, max_new: int = 4
) -> TokenizedGenerateReqInput:
    return TokenizedGenerateReqInput(
        rid=rid,
        input_text="",
        input_ids=array("q", ids),
        input_embeds=None,
        mm_inputs=None,
        token_type_ids=None,
        sampling_params=SamplingParams(max_new_tokens=max_new),
        return_logprob=False,
        logprob_start_len=-1,
        top_logprobs_num=0,
        token_ids_logprob=None,
        stream=False,
        session_params=sp,
    )


def _status(
    client: TestClient,
    path: str,
    body: dict,
    token: str | None = None,
    headers: dict[str, str] | None = None,
) -> int:
    hdrs = dict(headers or {})
    if token is not None:
        hdrs["X-Session-Token"] = token
    return client.post(path, json=body, headers=hdrs).status_code


def _ws_rpc(ws, msg: dict, frames: list[bytes] | None = None) -> dict:
    if frames is not None:
        ws.send_bytes(encode_ws_binary_frame(msg, frames))
    else:
        ws.send_json(msg)
    return ws.receive_json()


def _ws_open(ws, sid: str | None = None, **extra) -> dict:
    msg = {"type": "open", "capacity_of_str_len": 4096, "streaming": True, **extra}
    if sid is not None:
        msg["session_id"] = sid
    return _ws_rpc(ws, msg)


def _create_req(session, rid: str, ids: list[int], **sp_kw) -> Req:
    tok = _tok_turn(rid, ids, SessionParams(**sp_kw))
    return session.create_req(tok, None, 1000, req_factory=Req)


class _IntegratedSessionBridge(TokenizerControlMixin):
    """Bridges real TokenizerControlMixin + _authorize_session_request to SessionController."""

    _authorize_session_request = TokenizerManager._authorize_session_request
    _use_local_session_owner_cache = TokenizerManager._use_local_session_owner_cache
    _handle_open_session_req_output = TokenizerManager._handle_open_session_req_output
    _handle_close_session_req_output = TokenizerManager._handle_close_session_req_output

    def __init__(
        self,
        controller: SessionController,
        *,
        stream_delay: float = 0.0,
        elastic_worker_count: int = 1,
    ):
        self.controller, self.stream_delay = controller, stream_delay
        self.elastic_worker_count = elastic_worker_count
        self.session_futures: dict[str, asyncio.Future] = {}
        self.close_session_futures: dict[str, tuple] = {}
        self.session_owners = SessionOwnerTable()
        self.rid_to_state: dict[str, NS] = {}
        self.aborted_rids: list[str] = []
        self.decoded_image_sizes: list[list[tuple[int, int]]] = []
        self.recorded_sampling_params: list[SamplingParams] = []
        self.recorded_session_params: list[SessionParams] = []

    def auto_create_handle_loop(self) -> None:
        return None

    def _dispatch_to_scheduler(self, obj) -> None:
        if isinstance(obj, OpenSessionReqInput):
            self._handle_open_session_req_output(self.controller.open(obj))
        elif isinstance(obj, CloseSessionReqInput):
            self._handle_close_session_req_output(self.controller.close(obj))

    def abort_request(
        self, rid: str = "", abort_all: bool = False, *, exact_match: bool = False
    ) -> None:
        if rid:
            self.aborted_rids.append(rid)

    def create_abort_task(self, obj):
        return None

    async def generate_request(self, obj: GenerateReqInput, request=None):
        obj.normalize_batch_and_arguments()
        self._authorize_session_request(obj, request)
        sampling = SamplingParams(**obj.sampling_params)
        self.recorded_sampling_params.append(sampling)
        sp = SessionParams(**obj.session_params) if obj.session_params else None
        if sp is not None:
            self.recorded_session_params.append(sp)

        if obj.image_data is not None:
            imgs = (
                obj.image_data if isinstance(obj.image_data, list) else [obj.image_data]
            )
            self.decoded_image_sizes.append(
                [load_image(x, gpu_image_decode=False)[0].size for x in imgs]
            )

        state = NS(rid=obj.rid, dispatched=True)
        self.rid_to_state[obj.rid] = state
        try:
            ids = obj.input_ids or [1, 2, 3]
            if sp is not None and sp.id is not None:
                session = self.controller.get(sp.id)
                if session is None:
                    raise ValueError(
                        f"Invalid request: session id {sp.id} does not exist"
                    )
                tok_req = _tok_turn(
                    obj.rid, ids, sp, max_new=sampling.max_new_tokens or 2
                )
                req = session.create_req(tok_req, None, 300000, req_factory=Req)
                for reason in (req.finished_reason, req.to_finish):
                    if isinstance(reason, FINISH_ABORT):
                        if self.rid_to_state.get(obj.rid) is state:
                            del self.rid_to_state[obj.rid]
                        if reason.status_code != HTTPStatus.BAD_REQUEST:
                            raise HTTPException(
                                status_code=reason.status_code, detail=reason.message
                            )
                        raise ValueError(reason.message)
                req.output_ids, req.finished_len = array("q", [101, 102]), 2
                req.finished_reason = FINISH_LENGTH(length=2)
                if session.streaming:
                    session.finish_req(req)

            if obj.stream:
                for step, tok in enumerate((101, 102)):
                    if self.stream_delay > 0:
                        await asyncio.sleep(self.stream_delay)
                    if request is not None and await request.is_disconnected():
                        return
                    fin = {"type": "length", "length": 2} if step == 1 else None
                    if step == 1 and self.rid_to_state.get(obj.rid) is state:
                        del self.rid_to_state[obj.rid]
                    yield {
                        "text": f"tok-{step}",
                        "output_ids": [tok],
                        "meta_info": {"id": obj.rid, "finish_reason": fin},
                    }
            else:
                if self.stream_delay > 0:
                    await asyncio.sleep(self.stream_delay)
                if self.rid_to_state.get(obj.rid) is state:
                    del self.rid_to_state[obj.rid]
                yield {
                    "text": "ok",
                    "output_ids": [101, 102],
                    "meta_info": {"id": obj.rid, "finish_reason": {"type": "length"}},
                }
        except BaseException:
            # mirror TokenizerManager._release_req_states_on_failure identity check
            if self.rid_to_state.get(obj.rid) is state:
                del self.rid_to_state[obj.rid]
                self.abort_request(obj.rid, exact_match=True)
            raise


@contextmanager
def _wired_client(
    controller: SessionController,
    *,
    stream_delay: float = 0.0,
    api_key: str | None = None,
    tokenizer_worker_num: int = 1,
    dp_size: int = 1,
    attn_dp_size: int = 1,
    **ws_limits,
):
    num_dp = dp_size * attn_dp_size
    bridge = _IntegratedSessionBridge(
        controller, stream_delay=stream_delay, elastic_worker_count=num_dp
    )
    test_app = FastAPI()

    @test_app.post("/open_session")
    async def _open(
        obj: Annotated[OpenSessionReqInput, Body()], request: http_server.Request
    ):
        return await http_server.open_session(obj, request)

    @test_app.post("/close_session")
    async def _close(
        obj: Annotated[CloseSessionReqInput, Body()], request: http_server.Request
    ):
        return await http_server.close_session(obj, request)

    @test_app.post("/generate")
    async def _gen(obj: GenerateReqInput, request: http_server.Request):
        return await http_server.serve_generate_request(obj, request)

    @test_app.websocket("/ws/session")
    async def _ws(ws: http_server.WebSocket):
        await handle_session_websocket(ws, bridge, **ws_limits)

    if api_key is not None:
        add_api_key_middleware(test_app, get_keys=lambda: (api_key, None))

    ctx = NS(
        enable_streaming_session=True,
        tokenizer_worker_num=tokenizer_worker_num,
        dllm=NS(dllm_algorithm=None),
    )
    par_kw = dict(
        tp_rank=0, dp_size=dp_size, attn_dp_size=attn_dp_size, num_dp_ranks=num_dp
    )
    if attn_dp_size > 1:
        par_kw["tp_size"] = attn_dp_size
    with (
        get_parallel().override(**par_kw),
        patch.object(http_server, "_global_state", NS(tokenizer_manager=bridge)),
        patch(
            "sglang.srt.managers.tokenizer_control_mixin.get_serving", return_value=ctx
        ),
        patch("sglang.srt.managers.tokenizer_manager.get_serving", return_value=ctx),
        patch("sglang.srt.managers.tokenizer_control_mixin.get_exec", return_value=ctx),
    ):
        yield TestClient(test_app), bridge


def test_binary_frame_roundtrip_and_bounds():
    cams = [
        _jpeg(96, 54, (255, 0, 0)),
        _jpeg(64, 36, (0, 255, 0)),
        _jpeg(64, 36, (0, 0, 255)),
    ]
    hdr = {
        "type": "append",
        "request_id": "step-0",
        "input_ids": [151644, 872, 198],
        "session_params": {
            "evict_attention_to": 4,
            "evict_attention_keep_first_token_ids": [248068],
            "mrope_positions": [[4, 5, 6]] * 3,
        },
        "sampling_params": {
            "max_new_tokens": 5,
            "stop_token_ids": [248046],
            "stop_token_ids_only": True,
        },
    }
    dec, media = decode_ws_binary_frame(encode_ws_binary_frame(hdr, cams))
    assert dec["type"] == "append" and dec["request_id"] == "step-0"
    assert media["image"] == cams

    sh = b'{"type":"generate","input_ids":[1]}'
    assert decode_ws_binary_frame(struct.pack(">I", len(sh)) + sh + cams[0])[1] == {
        "image": [cams[0]]
    }
    audio = b"RIFF0000WAVE"
    specs = [
        {"size": len(cams[0]), "modality": "image"},
        {"size": len(audio), "modality": "audio"},
    ]
    mixed = encode_ws_binary_frame(
        {"type": "generate", "binary_frames": specs}, [cams[0], audio]
    )
    assert decode_ws_binary_frame(mixed)[1] == {"image": [cams[0]], "audio": [audio]}

    gen = {"type": "generate"}
    for payload, kw in (
        (b"x" * 129, {"max_message_bytes": 128}),
        (
            struct.pack(">I", 65) + b"{" + b" " * 64,
            {"max_header_bytes": 64, "max_message_bytes": 256},
        ),
        (encode_ws_binary_frame(gen, [b"a" * 33]), {"max_frame_bytes": 32}),
        (encode_ws_binary_frame(gen, [b"a"] * 5), {"max_frames_per_turn": 4}),
    ):
        with pytest.raises(SessionFrameTooLargeError):
            decode_ws_binary_frame(payload, **kw)

    for bad in (
        b"\x00\x01",
        struct.pack(">I", 0),
        struct.pack(">I", 100) + b"{}",
        struct.pack(">I", 3) + b"{no",
        encode_ws_binary_frame({**gen, "binary_frames": [10]}, [b"short"]),
        encode_ws_binary_frame({**gen, "binary_frames": [True]}, [b"a"]),
        encode_ws_binary_frame(
            {**gen, "binary_frames": [{"size": 1, "modality": "lidar"}]}, [b"a"]
        ),
    ):
        with pytest.raises(SessionProtocolError):
            decode_ws_binary_frame(bad)


def test_timeout_resolution_and_server_args_validation():
    rt = resolve_streaming_session_timeout
    assert rt(None, streaming=True, default_timeout=None, max_timeout=None) is None
    assert rt(None, streaming=True, default_timeout=30.0, max_timeout=120.0) == 30.0
    assert rt(300.0, streaming=True, default_timeout=30.0, max_timeout=120.0) == 120.0
    assert rt(None, streaming=True, default_timeout=None, max_timeout=90.0) == 90.0
    assert rt(None, streaming=False, default_timeout=30.0, max_timeout=60.0) is None
    for bad in (0, -5.0, float("nan"), float("inf"), True):
        with pytest.raises(ValueError):
            validate_timeout(bad)

    def _cfg(d, m, c, dp=1, attn_dp=1):
        return NS(
            streaming_session_default_timeout=d,
            streaming_session_max_timeout=m,
            max_streaming_sessions=c,
            dp_size=dp,
            attn_dp_size=attn_dp,
        )

    hook = "sglang.srt.arg_groups.serving_hook.resolving_view"
    with patch(hook, return_value=_cfg(30.0, 60.0, 8, dp=1, attn_dp=1)):
        handle_streaming_session_validation(NS())
    with patch(hook, return_value=_cfg(None, None, None, dp=2)):
        handle_streaming_session_validation(NS())
    with patch(hook, return_value=_cfg(None, None, None, dp=1, attn_dp=2)):
        handle_streaming_session_validation(NS())
    for bad_cfg in (
        _cfg(0.0, None, None),
        _cfg(120.0, 60.0, None),
        _cfg(None, math.nan, None),
        _cfg(None, None, 0),
        _cfg(30.0, None, None, dp=2),
        _cfg(None, 60.0, None, dp=2),
        _cfg(None, None, 2, dp=2),
        _cfg(30.0, None, None, dp=1, attn_dp=2),
        _cfg(None, None, 2, dp=1, attn_dp=2),
    ):
        with patch(hook, return_value=bad_cfg), pytest.raises(ValueError):
            handle_streaming_session_validation(NS())


def test_session_controller_timeout_inflight_cap_reap_and_o1_count():
    cache, reaped_ev, cap_ev, count_ev = _fake_cache(), [], [], []
    ctrl = SessionController(
        cache,
        default_streaming_timeout=4.0,
        max_streaming_timeout=10.0,
        max_streaming_sessions=2,
        on_streaming_session_reaped=reaped_ev.append,
        on_streaming_session_cap_rejected=cap_ev.append,
        on_streaming_session_count_change=count_ev.append,
    )
    observer = SchedulerPoolStatsObserver(
        tree_cache=cache,
        storage=None,
        token_to_kv_pool_allocator=None,
        session_controller=ctrl,
        hisparse_coordinator=None,
        enable_hisparse=False,
    )
    out1, out2 = ctrl.open(_open_req("s1")), ctrl.open(_open_req("s2", timeout=999.0))
    assert (out1.success, out1.timeout, out2.success, out2.timeout) == (
        True,
        4.0,
        True,
        10.0,
    )
    assert ctrl.open(_open_req("plain", streaming=False)).success
    assert observer.streaming_session_count() == 2

    # long-running in-flight turn (> timeout) must NOT be reaped or marked close_on_finish
    s1 = ctrl.get("s1")
    with get_parallel().override(tp_rank=0):
        inflight = _create_req(s1, "long-turn", [1, 2, 3], id="s1")
        s1.last_active_time -= 6.0
        assert not s1.is_timed_out()
        assert ctrl.maybe_reap(time.monotonic(), interval=0.0) == 0
        assert "s1" in ctrl and not s1.close_on_finish
        # finishing resets idle clock so immediate follow-up is not reaped
        inflight.output_ids, inflight.finished_len = array("q", [9]), 1
        inflight.finished_reason = FINISH_LENGTH(length=1)
        s1.finish_req(inflight)
        assert not s1.is_timed_out()
        # aborting an in-flight turn also resets idle clock
        ab = _create_req(s1, "ab-turn", [4], id="s1")
        s1.last_active_time -= 6.0
        s1.abort_req(ab)
        assert not s1.is_timed_out()

    out3 = ctrl.open(_open_req("s3"))
    assert not out3.success and out3.error_code == "too_many_sessions"
    assert cap_ev == [1]

    s1.last_active_time -= 5.0
    assert ctrl.maybe_reap(time.monotonic(), interval=0.0) == 1
    assert "s1" not in ctrl and "s1" in cache.released_session and reaped_ev == [1]
    assert observer.streaming_session_count() == 1
    assert ctrl.open(_open_req("s3")).success

    ctrl.get("s2").last_active_time -= 20.0
    assert ctrl.open(_open_req("s4")).success
    assert "s2" not in ctrl and sum(reaped_ev) == 2 and count_ev[-1] == 2


def test_session_controller_owner_isolation_and_scheduler_close_order():
    cache = _fake_cache()
    ctrl = SessionController(cache)
    alice = hash_owner_token(format_session_token("alice-secret"))
    bob = hash_owner_token(format_session_token("bob-secret"))
    assert ctrl.open(_open_req("owned-1", owner_digest=alice)).success
    session = ctrl.get("owned-1")

    with get_parallel().override(tp_rank=0):
        req1 = _create_req(
            session, "r1", [10, 11, 12], id="owned-1", owner_digest=alice
        )
        assert not isinstance(req1.to_finish, FINISH_ABORT)
        req1.output_ids, req1.finished_len = array("q", [20, 21, 22]), 3
        req1.finished_reason = FINISH_LENGTH(length=3)
        session.finish_req(req1)
        saved_ts = session.last_active_time

        for bad in (bob, None):
            rej = _create_req(session, "rb", [30], id="owned-1", owner_digest=bad)
            assert isinstance(rej.to_finish, FINISH_ABORT)
            assert rej.to_finish.status_code == HTTPStatus.FORBIDDEN
            assert rej.session is None and session.last_active_time == saved_ts

        rej_f = _create_req(
            session, "rf", [30], id="owned-1", offset=-1, owner_digest=bob
        )
        assert isinstance(rej_f.to_finish, FINISH_ABORT)
        assert rej_f.to_finish.status_code == HTTPStatus.FORBIDDEN
        ok_f = _create_req(
            session, "ro", [30], id="owned-1", offset=-1, owner_digest=alice
        )
        assert not isinstance(ok_f.to_finish, FINISH_ABORT)

    # Scheduler.close_session must authorize BEFORE releasing radix cache state
    fake_sched = NS(
        session_controller=ctrl,
        tree_cache=cache,
        enable_session_radix_cache=True,
        rust_server=None,
    )
    with get_parallel().override(pp_rank=0, tp_rank=0, attn_tp_rank=0, attn_cp_rank=0):
        unauth = Scheduler.close_session(
            fake_sched,
            CloseSessionReqInput(rid="c-bad", session_id="owned-1", owner_digest=bob),
        )
        assert (unauth.success, unauth.error_code) == (False, "session_unauthorized")
        assert "owned-1" in ctrl and "owned-1" not in cache.released_radix

        auth = Scheduler.close_session(
            fake_sched,
            CloseSessionReqInput(rid="c-ok", session_id="owned-1", owner_digest=alice),
        )
        assert (
            auth.success and "owned-1" not in ctrl and "owned-1" in cache.released_radix
        )


def test_session_owner_table_and_scheduler_metrics(tmp_path, monkeypatch):
    ext = extract_owner_token_from_headers
    h_all = {
        "authorization": "Bearer k",
        "x-session-owner": "r7",
        "x-session-token": "t",
    }
    assert ext(h_all) == "token:t"
    assert ext({"authorization": "Bearer k", "x-session-owner": "r7"}) == "owner:r7"
    assert ext({"authorization": "Bearer ca"}) == "bearer:ca"
    assert (
        extract_explicit_owner_token_from_headers({"authorization": "Bearer k"}) is None
    )
    assert owner_matches(None, None)
    assert not owner_matches(hash_owner_token("token:a"), None)

    table = SessionOwnerTable(max_entries=3)
    for idx in range(5):
        table.register(f"s{idx}", hash_owner_token(f"token:{idx}"), timeout=60.0)
    assert len(table) == 3 and "s0" not in table._entries
    with pytest.raises(SessionUnauthorizedError):
        table.verify("s4", hash_owner_token("token:wrong"))

    monkeypatch.setenv("PROMETHEUS_MULTIPROC_DIR", str(tmp_path))

    class _FakeMetric:
        def __init__(self, *_a, **_kw):
            self.value = 0.0

        def labels(self, **_kw):
            return self

        def set(self, val):
            self.value = float(val)

        def inc(self, amount=1):
            self.value += float(amount)

    with (
        get_context().override_server_args(model_path="dummy"),
        patch.object(SchedulerMetricsCollector, "_counter_cls", _FakeMetric),
        patch.object(SchedulerMetricsCollector, "_gauge_cls", _FakeMetric),
        patch.object(SchedulerMetricsCollector, "_histogram_cls", _FakeMetric),
        patch.object(SchedulerMetricsCollector, "_summary_cls", _FakeMetric),
    ):
        collector = SchedulerMetricsCollector(
            labels={"model_name": "test", "moe_ep_rank": 0, "dp_rank": 0},
            server_args=ServerArgs(model_path="dummy"),
            enable_streaming_session=True,
        )

    ctrl = SessionController(
        _fake_cache(),
        default_streaming_timeout=1.0,
        max_streaming_sessions=1,
        on_streaming_session_reaped=collector.increment_streaming_session_reaped,
        on_streaming_session_cap_rejected=collector.increment_streaming_session_cap_rejected,
        on_streaming_session_count_change=collector.set_num_streaming_sessions,
    )
    assert ctrl.open(_open_req("m1")).success
    assert collector.num_streaming_sessions.value == 1.0
    assert not ctrl.open(_open_req("m2")).success
    assert collector.streaming_session_cap_rejected_total.value == 1.0
    ctrl.get("m1").last_active_time -= 2.0
    ctrl.maybe_reap(time.monotonic(), interval=0.0)
    assert collector.num_streaming_sessions.value == 0.0
    assert collector.streaming_session_reaped_total.value == 1.0


def test_ws_session_binary_multiframe_validation_and_dp_rejection():
    ctrl = SessionController(
        _fake_cache(), default_streaming_timeout=30.0, max_streaming_sessions=2
    )
    cams = [
        _jpeg(96, 54, (200, 10, 10)),
        _jpeg(64, 36, (10, 200, 10)),
        _jpeg(64, 36, (10, 10, 200)),
    ]

    with _wired_client(ctrl) as (client, bridge):
        with client.websocket_connect("/ws/session") as ws:
            assert _ws_rpc(ws, {"type": "ping", "request_id": "p1"}) == {
                "type": "pong",
                "request_id": "p1",
            }
            opened = _ws_open(ws, request_id="o1")
            assert opened["type"] == "opened" and opened["timeout"] == 30.0
            assert len(opened["session_token"]) >= 32
            sid = opened["session_id"]
            assert _ws_open(ws)["code"] == "session_already_open"

            # invalid native field types, batch-only list shapes, and input_embeds rejected
            for bad_turn in (
                {"type": "generate", "input_ids": [1], "priority": 1.5},
                {"type": "generate", "input_ids": [1], "priority": True},
                {"type": "generate", "input_ids": [1], "logprob_start_len": "bad"},
                {"type": "generate", "input_ids": [1], "return_logprob": [True]},
                {"type": "generate", "input_ids": [1], "top_logprobs_num": [1]},
                {"type": "generate", "input_ids": [1], "token_ids_logprob": [[1]]},
                {"type": "generate", "input_ids": [1], "return_hidden_states": [True]},
                {"type": "generate", "input_ids": [[1, 2]]},
                {"type": "generate", "text": ["a", "b"]},
                {"type": "generate", "input_ids": [1], "lora_path": ["a"]},
                {"type": "generate", "input_ids": [1], "mm_hashes": [["h1"]]},
                {"type": "generate", "input_ids": [1], "image_data": [["a"]]},
                {"type": "generate", "input_embeds": [[0.1, 0.2]]},
            ):
                assert _ws_rpc(ws, bad_turn)["code"] == "invalid_frame"

            turn1 = {
                "type": "append",
                "request_id": "t1",
                "input_ids": [10, 11, 12],
                "priority": 1,
                "sampling_params": {
                    "max_new_tokens": 5,
                    "stop_token_ids": [248046],
                    "stop_token_ids_only": True,
                    "ignore_eos": False,
                },
            }
            resp1 = _ws_rpc(ws, turn1, cams)
            assert resp1["type"] == "response"
            assert resp1["data"]["output_ids"] == [101, 102]
            assert bridge.decoded_image_sizes[-1] == [(96, 54), (64, 36), (64, 36)]
            assert bridge.recorded_sampling_params[-1].stop_token_ids_only is True

            turn2 = {
                "type": "generate",
                "request_id": "t2",
                "input_ids": [20, 21],
                "stream": True,
                "sampling_params": {"max_new_tokens": 2},
            }
            c0 = _ws_rpc(ws, turn2, [cams[0]])
            c1, done = ws.receive_json(), ws.receive_json()
            assert (c0["data"]["text"], c1["data"]["text"]) == ("tok-0", "tok-1")
            assert done == {"type": "done", "request_id": "t2", "session_id": sid}

            closed = _ws_rpc(ws, {"type": "close", "request_id": "c1"})
            assert closed == {"type": "closed", "request_id": "c1", "session_id": sid}
            assert ctrl.active_streaming_session_count() == 0
            assert _ws_open(ws)["type"] == "opened"
            assert ctrl.active_streaming_session_count() == 1

        assert ctrl.active_streaming_session_count() == 0 and len(ctrl.sessions) == 0

    # dp_size > 1 AND attn_dp_size > 1 (num_dp_ranks > 1) cleanly rejected on /ws/session
    for dp_kw in ({"dp_size": 2}, {"dp_size": 1, "attn_dp_size": 2}):
        with _wired_client(SessionController(_fake_cache()), **dp_kw) as (client_dp, _):
            with client_dp.websocket_connect("/ws/session") as ws_dp:
                err = _ws_open(ws_dp)
                assert (err["code"], err["status_code"]) == (
                    "unsupported_configuration",
                    HTTPStatus.NOT_IMPLEMENTED,
                )


def test_ws_session_isolation_http_exc_multiworker_and_api_key():
    ctrl = SessionController(_fake_cache(), max_streaming_sessions=2)
    cam = _jpeg(32, 32, (128, 128, 128))
    open_body = {"capacity_of_str_len": 1000, "streaming": True}
    auth_hdr = {"Authorization": "Bearer server-secret"}

    # 1. --api-key shared bearer header must NOT collapse issue_token or WS clients
    with _wired_client(ctrl, api_key="server-secret") as (client, bridge):
        with pytest.raises(WebSocketDisconnect):
            with client.websocket_connect("/ws/session"):
                pass

        with (
            client.websocket_connect("/ws/session", headers=auth_hdr) as ws1,
            client.websocket_connect("/ws/session", headers=auth_hdr) as ws2,
        ):
            tok1 = _ws_open(ws1, "robot-1")["session_token"]
            tok2 = _ws_open(ws2, "robot-2")["session_token"]
            assert tok1 != tok2
            assert _status(client, "/open_session", open_body, headers=auth_hdr) == 429
            with client.websocket_connect("/ws/session", headers=auth_hdr) as ws3:
                cap = _ws_open(ws3)
                assert (cap["code"], cap["status_code"]) == ("too_many_sessions", 429)

            # full session_params pass-through + spoofed owner_digest refusal
            ev_hdr = {
                "type": "generate",
                "request_id": "ev-1",
                "input_ids": [1, 2, 3],
                "session_params": {
                    "evict_attention_to": 0,
                    "evict_attention_keep_first_token_ids": [248068],
                    "mrope_positions": [[0, 1, 2]] * 3,
                    "rid": "prev-rid",
                    "offset": 0,
                    "replace": False,
                },
                "sampling_params": {"max_new_tokens": 5},
            }
            err = _ws_rpc(ws1, ev_hdr, [cam])
            assert err["type"] == "error"
            assert "attention-eviction session" in err["message"]
            sp = bridge.recorded_session_params[-1]
            assert (sp.id, sp.evict_attention_to) == ("robot-1", 0)
            assert sp.evict_attention_keep_first_token_ids == [248068]
            assert (sp.rid, sp.offset, sp.replace) == ("prev-rid", 0, False)
            assert sp.mrope_positions == [[0, 1, 2]] * 3

            # scheduler-side HTTPException(403) on cache miss returns 403 and keeps WS open
            bridge.session_owners.remove("robot-1")
            unauth_turn = {
                "type": "generate",
                "request_id": "x-1",
                "input_ids": [1, 2],
                "session_params": {"id": "robot-1"},
            }
            err403 = _ws_rpc(ws2, unauth_turn)
            assert (err403["code"], err403["status_code"], err403["request_id"]) == (
                "session_unauthorized",
                HTTPStatus.FORBIDDEN,
                "x-1",
            )
            # ws2's own bound session is still open and usable after the 403 error frame
            ok_turn = {"type": "generate", "input_ids": [1, 2]}
            assert _ws_rpc(ws2, ok_turn)["type"] == "response"

            # unauthorized close on cache miss returns 403 on BOTH WS and HTTP
            err_close = _ws_rpc(ws2, {"type": "close", "session_id": "robot-1"})
            assert (err_close["code"], err_close["status_code"]) == (
                "session_unauthorized",
                HTTPStatus.FORBIDDEN,
            )
            spoof = ctrl.get("robot-1").owner_digest
            gen_spoof = {
                "input_ids": [1, 2],
                "session_params": {"id": "robot-1", "owner_digest": spoof},
            }
            assert _status(client, "/generate", gen_spoof, headers=auth_hdr) == 403
            assert (
                _status(
                    client,
                    "/close_session",
                    {"session_id": "robot-1", "owner_digest": spoof},
                    headers=auth_hdr,
                )
                == HTTPStatus.FORBIDDEN
            )
            gen_ok = {"input_ids": [1, 2], "session_params": {"id": "robot-1"}}
            assert (
                _status(client, "/generate", gen_ok, token=tok1, headers=auth_hdr)
                == HTTPStatus.OK
            )

        assert ctrl.active_streaming_session_count() == 0
        # HTTP issue_token=True still mints a unique token even when --api-key Bearer is sent
        opened = client.post(
            "/open_session", json={**open_body, "issue_token": True}, headers=auth_hdr
        )
        assert opened.status_code == HTTPStatus.OK
        http_sid, http_tok = opened.json(), opened.headers["X-Session-Token"]
        assert len(http_tok) >= 32
        assert (
            _status(
                client, "/close_session", {"session_id": http_sid}, headers=auth_hdr
            )
            == HTTPStatus.FORBIDDEN
        )
        assert (
            _status(
                client,
                "/close_session",
                {"session_id": http_sid},
                token=http_tok,
                headers=auth_hdr,
            )
            == HTTPStatus.OK
        )

    # 2. Multi-tokenizer worker: close+reopen on worker B must not cause stale 403 on worker A
    ctrl_mw = SessionController(_fake_cache())
    with (
        _wired_client(ctrl_mw, tokenizer_worker_num=2) as (worker_a, _),
        _wired_client(ctrl_mw, tokenizer_worker_num=2) as (worker_b, _),
    ):
        assert (
            _status(
                worker_a,
                "/open_session",
                {**open_body, "session_id": "shared"},
                token="alice",
            )
            == HTTPStatus.OK
        )
        assert (
            _status(worker_b, "/close_session", {"session_id": "shared"}, token="alice")
            == HTTPStatus.OK
        )
        assert (
            _status(
                worker_b,
                "/open_session",
                {**open_body, "session_id": "shared"},
                token="bob",
            )
            == HTTPStatus.OK
        )
        turn = {"input_ids": [1, 2], "session_params": {"id": "shared"}}
        assert _status(worker_a, "/generate", turn, token="bob") == HTTPStatus.OK
        assert (
            _status(worker_a, "/generate", turn, token="alice") == HTTPStatus.FORBIDDEN
        )
        assert (
            _status(worker_a, "/close_session", {"session_id": "shared"}, token="bob")
            == HTTPStatus.OK
        )


def test_ws_disconnect_after_ping_and_identity_checked_cleanup():
    # 1. Non-streaming long turn: sending ping then disconnecting still aborts immediately
    ctrl = SessionController(_fake_cache())
    limits = dict(
        max_message_bytes=512,
        max_frame_bytes=128,
        max_header_bytes=256,
        max_frames_per_turn=2,
    )
    with _wired_client(ctrl, stream_delay=0.35, **limits) as (client, bridge):
        with client.websocket_connect("/ws/session") as ws:
            big_frame = encode_ws_binary_frame({"type": "generate"}, [b"a" * 200])
            for send_fn, payload, expected in (
                (ws.send_bytes, b"x" * 600, "payload_too_large"),
                (ws.send_bytes, big_frame, "payload_too_large"),
                (ws.send_text, "{" + " " * 300 + "}", "payload_too_large"),
                (ws.send_text, "not-json", "invalid_frame"),
            ):
                send_fn(payload)
                assert ws.receive_json()["code"] == expected

            assert _ws_open(ws, "ping-drop")["type"] == "opened"
            ws.send_json(
                {
                    "type": "generate",
                    "rid": "turn-nonstream-ping",
                    "input_ids": [1, 2, 3],
                    "stream": False,
                    "sampling_params": {"max_new_tokens": 2},
                }
            )
            ws.send_json({"type": "ping", "request_id": "p-mid"})

        assert "turn-nonstream-ping" in bridge.aborted_rids
        assert ctrl.active_streaming_session_count() == 0 and "ping-drop" not in ctrl

        # mid-stream streaming disconnect aborts in-flight turn and auto-closes
        with client.websocket_connect("/ws/session") as ws_s:
            assert _ws_open(ws_s, "stream-drop")["type"] == "opened"
            ws_s.send_json(
                {
                    "type": "generate",
                    "rid": "turn-midstream",
                    "input_ids": [1, 2, 3],
                    "stream": True,
                    "sampling_params": {"max_new_tokens": 2},
                }
            )
            assert ws_s.receive_json()["type"] == "chunk"
        assert "turn-midstream" in bridge.aborted_rids
        assert ctrl.active_streaming_session_count() == 0 and "stream-drop" not in ctrl

    # 2. Failed final send after completion with reused rid must NOT abort the newer request
    ctrl2 = SessionController(_fake_cache())
    bridge2 = _IntegratedSessionBridge(ctrl2)
    newer_state = NS(rid="reused-rid", dispatched=True)

    class _FailFinalSendWS:
        headers: dict[str, str] = {}

        async def receive(self):
            await asyncio.sleep(10)
            return {"type": "websocket.disconnect", "code": 1000}

        async def send_text(self, _text: str):
            # simulate another request reusing the same rid before final send fails
            bridge2.rid_to_state["reused-rid"] = newer_state
            raise WebSocketDisconnect(code=1006)

    conn = SessionWebSocketConnection(_FailFinalSendWS(), bridge2)
    assert ctrl2.open(_open_req("s-reuse")).success
    conn._bound_session_id = "s-reuse"

    async def _run_failed_send():
        with (
            get_parallel().override(tp_rank=0, dp_size=1, num_dp_ranks=1),
            patch(
                "sglang.srt.managers.tokenizer_manager.get_serving",
                return_value=NS(tokenizer_worker_num=1),
            ),
        ):
            with pytest.raises(WebSocketDisconnect):
                await conn._handle_generate(
                    {
                        "type": "generate",
                        "rid": "reused-rid",
                        "input_ids": [1, 2],
                        "stream": False,
                    },
                    {},
                    "req-1",
                )

    asyncio.run(_run_failed_send())
    assert bridge2.aborted_rids == []
    assert bridge2.rid_to_state.get("reused-rid") is newer_state


def test_close_session_concurrent_same_rid_and_dp_replica_aggregation():
    # 1. Concurrent close_session calls sharing the same client rid must not collide
    alice = hash_owner_token(format_session_token("alice"))
    bob = hash_owner_token(format_session_token("bob"))
    ctrl = SessionController(_fake_cache())
    assert ctrl.open(_open_req("s-a", owner_digest=alice)).success
    assert ctrl.open(_open_req("s-b", owner_digest=alice)).success

    dispatched: list[CloseSessionReqInput] = []

    class _DeferredCloseBridge(_IntegratedSessionBridge):
        def _dispatch_to_scheduler(self, obj) -> None:
            if isinstance(obj, CloseSessionReqInput):
                dispatched.append(obj)

    bridge = _DeferredCloseBridge(ctrl)

    async def _run_concurrent_same_rid():
        with patch(
            "sglang.srt.managers.tokenizer_manager.get_serving",
            return_value=NS(tokenizer_worker_num=2),
        ):
            t1 = asyncio.create_task(
                bridge.close_session(
                    CloseSessionReqInput(
                        rid="dup-rid", session_id="s-a", owner_digest=alice
                    )
                )
            )
            t2 = asyncio.create_task(
                bridge.close_session(
                    CloseSessionReqInput(
                        rid="dup-rid", session_id="s-b", owner_digest=bob
                    )
                )
            )
            await asyncio.sleep(0)
            assert len(dispatched) == 2
            assert dispatched[0].rid != dispatched[1].rid
            assert len(bridge.close_session_futures) == 2
            for req in reversed(dispatched):
                bridge._handle_close_session_req_output(ctrl.close(req))
            await t1
            with pytest.raises(SessionUnauthorizedError):
                await t2

    asyncio.run(_run_concurrent_same_rid())
    assert "s-a" not in ctrl and "s-b" in ctrl

    # 2. DP=2 replicas: expired replica returning 200 first must NOT mask live replica 403
    dp_dispatched: list[CloseSessionReqInput] = []

    class _DpCloseBridge(_IntegratedSessionBridge):
        def _dispatch_to_scheduler(self, obj) -> None:
            if isinstance(obj, CloseSessionReqInput):
                dp_dispatched.append(obj)

    dp_bridge = _DpCloseBridge(SessionController(_fake_cache()), elastic_worker_count=2)

    async def _run_dp_close():
        with patch(
            "sglang.srt.managers.tokenizer_manager.get_serving",
            return_value=NS(tokenizer_worker_num=2),
        ):
            task = asyncio.create_task(
                dp_bridge.close_session(
                    CloseSessionReqInput(session_id="dp-s", owner_digest=bob)
                )
            )
            await asyncio.sleep(0)
            close_rid = dp_dispatched[0].rid
            # expired replica 0 answers success first
            dp_bridge._handle_close_session_req_output(
                CloseSessionReqOutput(rid=close_rid, session_id="dp-s", success=True)
            )
            await asyncio.sleep(0)
            assert not task.done()
            # live replica 1 answers 403 second -> overall close must reject with 403
            dp_bridge._handle_close_session_req_output(
                CloseSessionReqOutput(
                    rid=close_rid,
                    session_id="dp-s",
                    success=False,
                    error_code="session_unauthorized",
                    error_message="Unauthorized access to session.",
                )
            )
            with pytest.raises(SessionUnauthorizedError):
                await task

    asyncio.run(_run_dp_close())


def test_ws_pipelined_overflow_unified_and_error_buffer_release():
    # 1. Pipelined 9th frame during generation must NOT cancel generation or misattribute req_id;
    #    pipelined 9th frame arriving during final send must ALSO return 413 (never dropped).
    ctrl = SessionController(_fake_cache())
    assert ctrl.open(_open_req("s-ovf")).success
    bridge = _IntegratedSessionBridge(ctrl, stream_delay=0.05)

    class _OverflowWS:
        headers: dict[str, str] = {}

        def __init__(
            self, events: list[dict], *, inject_on_response: dict | None = None
        ):
            self._q: asyncio.Queue[dict] = asyncio.Queue()
            for ev in events:
                self._q.put_nowait(ev)
            self._inject_on_response = inject_on_response
            self.sent: list[dict] = []

        async def receive(self):
            return await self._q.get()

        async def send_text(self, text: str):
            parsed = json.loads(text)
            self.sent.append(parsed)
            if (
                parsed.get("type") == "response"
                and self._inject_on_response is not None
            ):
                ev, self._inject_on_response = self._inject_on_response, None
                self._q.put_nowait(ev)
                await asyncio.sleep(0)

    pings_during = [
        {
            "type": "websocket.receive",
            "text": json.dumps({"type": "ping", "request_id": f"p-{i}"}),
        }
        for i in range(WS_MAX_PENDING_EVENTS + 1)
    ]
    ws_gen = _OverflowWS(pings_during)
    conn_gen = SessionWebSocketConnection(ws_gen, bridge)
    conn_gen._bound_session_id = "s-ovf"

    async def _run_overflow_during_gen():
        with (
            get_parallel().override(tp_rank=0, dp_size=1, num_dp_ranks=1),
            patch(
                "sglang.srt.managers.tokenizer_manager.get_serving",
                return_value=NS(tokenizer_worker_num=1),
            ),
        ):
            await conn_gen._handle_generate(
                {
                    "type": "generate",
                    "rid": "active-gen",
                    "input_ids": [1, 2],
                    "stream": False,
                },
                {},
                "gen-req",
            )

    asyncio.run(_run_overflow_during_gen())
    assert bridge.aborted_rids == []
    err_frames = [m for m in ws_gen.sent if m["type"] == "error"]
    resp_frames = [m for m in ws_gen.sent if m["type"] == "response"]
    assert len(resp_frames) == 1 and resp_frames[0]["request_id"] == "gen-req"
    assert len(err_frames) == 1
    assert (
        err_frames[0]["code"],
        err_frames[0]["status_code"],
        err_frames[0]["request_id"],
    ) == (
        "payload_too_large",
        HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
        f"p-{WS_MAX_PENDING_EVENTS}",
    )

    # Overflow arriving during final send is handled by _cleanup_watcher identically (not dropped)
    assert ctrl.open(_open_req("s-ovf2")).success
    bridge_fast = _IntegratedSessionBridge(ctrl, stream_delay=0.0)
    extra_ev = {
        "type": "websocket.receive",
        "text": json.dumps({"type": "ping", "request_id": "p-final"}),
    }
    ws_fin = _OverflowWS([], inject_on_response=extra_ev)
    conn_fin = SessionWebSocketConnection(ws_fin, bridge_fast)
    conn_fin._bound_session_id = "s-ovf2"
    for i in range(WS_MAX_PENDING_EVENTS):
        conn_fin._pending_events.append(
            {
                "type": "websocket.receive",
                "text": json.dumps({"type": "ping", "request_id": f"q-{i}"}),
            }
        )

    async def _run_overflow_during_send():
        with (
            get_parallel().override(tp_rank=0, dp_size=1, num_dp_ranks=1),
            patch(
                "sglang.srt.managers.tokenizer_manager.get_serving",
                return_value=NS(tokenizer_worker_num=1),
            ),
        ):
            await conn_fin._handle_generate(
                {
                    "type": "generate",
                    "rid": "fin-gen",
                    "input_ids": [1, 2],
                    "stream": False,
                },
                {},
                "fin-req",
            )

    asyncio.run(_run_overflow_during_send())
    fin_errs = [m for m in ws_fin.sent if m["type"] == "error"]
    assert len(fin_errs) == 1
    assert (fin_errs[0]["code"], fin_errs[0]["request_id"]) == (
        "payload_too_large",
        "p-final",
    )

    # 2. Per-event finally releases ev, raw_bytes, and media slices on BOTH decode and validation errors
    class _TrackedEvent(dict):
        pass

    ctrl_rel = SessionController(_fake_cache())
    assert ctrl_rel.open(_open_req("s-rel")).success
    bridge_rel = _IntegratedSessionBridge(ctrl_rel)
    cam = _jpeg(64, 36, (10, 20, 30))
    bad_prio_payload = encode_ws_binary_frame(
        {
            "type": "generate",
            "request_id": "bad-prio",
            "input_ids": [1, 2],
            "priority": 1.5,
        },
        [cam],
    )
    bad_decode_payload = b"\x00\x00\x00\x05{bad!"
    ev_prio = _TrackedEvent({"type": "websocket.receive", "bytes": bad_prio_payload})
    ev_decode = _TrackedEvent(
        {"type": "websocket.receive", "bytes": bad_decode_payload}
    )
    ref_prio, ref_decode = weakref.ref(ev_prio), weakref.ref(ev_decode)
    captured_media: list[dict] = []
    real_decode = decode_ws_binary_frame

    def _spy_decode(*a, **kw):
        hdr, media = real_decode(*a, **kw)
        captured_media.append(media)
        return hdr, media

    class _ReleaseCheckWS:
        headers: dict[str, str] = {}

        def __init__(self, seq: list[dict]):
            self._seq = seq
            self.sent: list[dict] = []
            self.alive_on_next_receive: list[tuple[bool, bool, list[int]]] = []

        async def receive(self):
            if self._seq:
                item = self._seq.pop(0)
                return item
            gc.collect()
            self.alive_on_next_receive.append(
                (
                    ref_prio() is not None,
                    ref_decode() is not None,
                    [len(m) for m in captured_media],
                )
            )
            return {"type": "websocket.disconnect", "code": 1000}

        async def send_text(self, text: str):
            self.sent.append(json.loads(text))

    ws_rel = _ReleaseCheckWS([ev_prio, ev_decode])
    del ev_prio, ev_decode
    conn_rel = SessionWebSocketConnection(ws_rel, bridge_rel)
    conn_rel._bound_session_id = "s-rel"

    async def _run_release():
        with (
            get_parallel().override(tp_rank=0, dp_size=1, num_dp_ranks=1),
            patch(
                "sglang.srt.entrypoints.session_ws.decode_ws_binary_frame",
                side_effect=_spy_decode,
            ),
            patch(
                "sglang.srt.managers.tokenizer_manager.get_serving",
                return_value=NS(tokenizer_worker_num=1),
            ),
        ):
            await conn_rel.run()

    asyncio.run(_run_release())
    assert [m["code"] for m in ws_rel.sent] == ["invalid_frame", "invalid_frame"]
    assert ws_rel.alive_on_next_receive == [(False, False, [0])]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
