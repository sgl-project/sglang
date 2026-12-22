from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from sglang.srt.dllm.config import DllmConfig
from sglang.srt.managers.req import Req, ReqKvInfo
from sglang.srt.managers.req_types import FINISH_ABORT, FINISH_LENGTH
from sglang.srt.mem_cache.allocator import BaseTokenToKVPoolAllocator
from sglang.srt.mem_cache.base_prefix_cache import (
    BasePrefixCache,
    MatchResult,
)
from sglang.srt.mem_cache.common import drop_inflight_sampled_tail
from sglang.srt.runtime_context import get_context, publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.srt.session.streaming_session import SessionSlot, StreamingSession
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class _FakeAllocator(BaseTokenToKVPoolAllocator):
    """Single-pool double. Subclassing the base routes free_full / free_segment /
    free_segments into free(), so a new free API cannot slip past the recorder."""

    def __init__(self, page_size: int = 1):
        super().__init__(
            size=1024,
            page_size=page_size,
            dtype=torch.bfloat16,
            device="cpu",
            kvcache=None,
            need_sort=False,
        )
        self.freed = []

    def clear(self):
        self.freed = []

    def alloc(self, need_size: int):
        raise NotImplementedError

    def free(self, free_index: torch.Tensor):
        self.freed.append(free_index.clone())


class _FakeReqToTokenPool:
    def __init__(self, req_to_token):
        self.req_to_token = req_to_token
        self.free_slots = []

    def free(self, req):
        self.free_slots.append(req.kv.req_pool_idx)
        req.kv.req_pool_idx = None


class _FakeInnerCache:
    """Stands in for UnifiedRadixCache: owns the session and tries it first."""

    free_kv_row = BasePrefixCache.free_kv_row
    window_sub_pools = BasePrefixCache.window_sub_pools

    def __init__(
        self,
        req_to_token_pool,
        allocator,
        page_size,
        match_results=None,
        mamba=False,
        fences_loads=True,
    ):
        self.mamba = mamba
        self.fences_loads_behind_forward = fences_loads
        self.req_to_token_pool = req_to_token_pool
        self.token_to_kv_pool_allocator = allocator
        self.logical_page_size = allocator.page_size
        self.page_size = page_size
        self.disable = False
        self.match_results = list(match_results or [])
        self.session = StreamingSession(self)

    def checkpoint(self, req, *, up_to):
        pass

    def supports_mamba(self):
        return self.mamba

    def maybe_hand_to_session(self, req):
        self.session.take(req)

    def match_prefix(self, params):
        result = self.session.try_match_prefix(params)
        if result is not None:
            return result
        if not self.match_results:
            raise AssertionError("Unexpected match_prefix call")
        return self.match_results.pop(0)

    def unlock(self, lock):
        pass


class _FakeReq:
    dllm_config = None
    prefix_match_alignment = Req.prefix_match_alignment
    is_dllm = Req.is_dllm
    finished = Req.finished
    release_mm_inputs_on_abort = Req.release_mm_inputs_on_abort

    def __init__(
        self, session_id: str, req_pool_idx: int, committed: int, allocated: int
    ):
        self.rid = f"{session_id}-{req_pool_idx}"
        self.session = SimpleNamespace(
            session_id=session_id,
            streaming=True,
            finish_req=lambda req: None,
            abort_req=lambda req=None: None,
            _inflight=False,
        )
        self.eviction_request = None
        self.kv = ReqKvInfo(
            req_pool_idx=req_pool_idx,
            kv_committed_len=committed,
            kv_allocated_len=allocated,
            cache_protected_len=0,
        )
        self.prefix_len = 0
        self.origin_input_ids = list(range(committed))
        self.output_ids = []
        self.extra_key = None
        self.cache_salt = None
        self.media_prefix_identity = None
        self._user_cache_salt = None
        self.shares_history = False
        self.last_node = None
        self.swa_branching_seqlen = None
        self.lock = None
        self.to_finish = None
        self.finished_reason = None
        self.finished_len = None
        self.multimodal_inputs = None
        self._session_mm_items = []

    def detach_kv(self):
        kv, self.kv = self.kv, ReqKvInfo()
        return kv


def _single_row_cache():
    req_to_token = torch.arange(128, dtype=torch.int32).reshape(1, 128)
    return _FakeInnerCache(
        _FakeReqToTokenPool(req_to_token), _FakeAllocator(), page_size=1
    )


def _finished_turn(tree_cache, req):
    """The session took the record at allocation; the turn then finished."""
    tree_cache.maybe_hand_to_session(req)
    req.finished_reason = FINISH_LENGTH(length=0)
    assert tree_cache.session.try_cache_finished_req(req)
    return tree_cache.session.slots[req.session.session_id]


def test_finished_turn_leaves_its_record_in_the_slot():
    req = _FakeReq("session-a", req_pool_idx=0, committed=4, allocated=4)
    record = req.kv
    record.mamba_next_track_idx = 1
    record.set_evicted_seqlen("swa", 2)
    req.swa_branching_seqlen = 8

    slot = _finished_turn(_single_row_cache(), req)

    assert slot.kv is record
    assert slot.kv.mamba_next_track_idx == 1
    assert slot.kv.window_evicted_seqlens == {"swa": 2}
    assert req.kv is not record
    assert req.swa_branching_seqlen is None


@pytest.mark.parametrize(
    "forwarded, outputs, finished, kept, freed, page_size, mamba, spec",
    [
        # The overlap scheduler's next decode row forwarded the last token.
        (38, 12, 12, 37, [[37]], 1, False, None),
        # Without overlap the last token's KV was never computed.
        (37, 12, 12, 37, [], 1, False, None),
        # A stop before the last sampled token.
        (37, 12, 11, 37, [], 1, False, None),
        # Paged: a partial page stays allocated until release_session; a page
        # that held only the forwarded token goes back.
        (38, 12, 12, 37, [], 4, False, None),
        (41, 15, 15, 40, [[40, 41, 42, 43]], 4, False, None),
        # A mamba cache keeps its state's token.
        (38, 12, 12, 38, [], 1, True, None),
        # Spec decoding commits whole verified runs.
        (38, 12, 12, 38, [], 1, False, "EAGLE"),
        # Spec v2 overshot finished_len: KV up to the finish is the run's own.
        (38, 13, 12, 38, [], 1, False, None),
    ],
)
def test_finish_leaves_the_last_sampled_token_to_the_next_turn(
    forwarded, outputs, finished, kept, freed, page_size, mamba, spec
):
    """26 prompt tokens, a finish on the last sampled one: the slot keeps the
    KV a non-overlap run computes, so the next turn prefills that token under
    either scheduler."""
    reset_context()
    publish(ServerArgs(model_path="dummy"), role="scheduler")
    try:
        req_to_token = torch.arange(128, dtype=torch.int32).reshape(1, 128)
        tree_cache = _FakeInnerCache(
            _FakeReqToTokenPool(req_to_token),
            _FakeAllocator(page_size=page_size),
            page_size=page_size,
            mamba=mamba,
        )
        allocated = -(-forwarded // page_size) * page_size
        req = _FakeReq(
            "session-a", req_pool_idx=0, committed=forwarded, allocated=allocated
        )
        req.origin_input_ids = list(range(26))
        req.output_ids = list(range(outputs))
        req.finished_len = finished

        with get_context().override_server_args(speculative_algorithm=spec):
            slot = _finished_turn(tree_cache, req)

        assert slot.kv.kv_committed_len == kept
        freed_now = [t.tolist() for t in tree_cache.token_to_kv_pool_allocator.freed]
        assert freed_now == freed
    finally:
        reset_context()


def test_unfenced_loads_keep_the_forwarded_token_in_the_slot():
    """A cache whose loads can write a freed slot before the in-flight forward
    finishes with it (FlexKV) keeps the forwarded token: nothing is freed."""
    reset_context()
    publish(ServerArgs(model_path="dummy"), role="scheduler")
    try:
        req_to_token = torch.arange(128, dtype=torch.int32).reshape(1, 128)
        tree_cache = _FakeInnerCache(
            _FakeReqToTokenPool(req_to_token),
            _FakeAllocator(page_size=1),
            page_size=1,
            fences_loads=False,
        )
        req = _FakeReq("session-a", req_pool_idx=0, committed=38, allocated=38)
        req.origin_input_ids = list(range(26))
        req.output_ids = list(range(12))
        req.finished_len = 12

        slot = _finished_turn(tree_cache, req)

        assert slot.kv.kv_committed_len == 38
        assert tree_cache.token_to_kv_pool_allocator.freed == []
    finally:
        reset_context()


@pytest.mark.parametrize(
    "finished_len, outputs, kv_len, spec, expected",
    [
        (12, 12, 38, None, 37),
        (12, 12, 37, None, 37),
        (None, 12, 38, None, 38),
        (12, 13, 38, None, 38),
        (12, 12, 38, "EAGLE", 38),
    ],
)
def test_drop_inflight_sampled_tail_guards(
    finished_len, outputs, kv_len, spec, expected
):
    reset_context()
    publish(ServerArgs(model_path="dummy"), role="scheduler")
    try:
        req = SimpleNamespace(
            finished_len=finished_len,
            output_ids=list(range(outputs)),
            origin_input_ids=list(range(26)),
        )
        with get_context().override_server_args(speculative_algorithm=spec):
            assert drop_inflight_sampled_tail(req, kv_len) == expected
    finally:
        reset_context()


def test_a_turn_shares_only_under_its_sessions_tree_namespace():
    """Inserting a turn's KV under another key namespace than its session's
    (new media, another cache salt) would own it twice."""
    tree_cache = _single_row_cache()
    _finished_turn(
        tree_cache, _FakeReq("session-a", req_pool_idx=0, committed=4, allocated=4)
    )
    for salt, publishes in ((None, True), ("sglang-mm-v1:other", False)):
        turn = _FakeReq("session-a", req_pool_idx=0, committed=4, allocated=4)
        turn.shares_history = True
        turn.cache_salt = salt
        tree_cache.match_prefix(SimpleNamespace(req=turn, key=list(range(5))))
        assert turn.shares_history is publishes, salt
        assert tree_cache.session.checkpoints_into_tree(turn) is publishes, salt


@pytest.mark.parametrize(
    "committed, key_len, reusable", [(3, 0, 0), (3, 8, 0), (7, 8, 4), (8, 8, 8)]
)
def test_session_only_reuses_complete_denoising_blocks(committed, key_len, reusable):
    cache = _single_row_cache()
    previous = _FakeReq("session-a", 0, committed, committed)
    slot = _finished_turn(cache, previous)
    turn = _FakeReq("session-a", None, 0, 0)
    turn.dllm_config = DllmConfig("LowConfidence", {}, 4, 15, 8)
    result = cache.session.try_match_prefix(
        SimpleNamespace(req=turn, key=list(range(key_len)))
    )
    if not reusable:
        assert result is None
        assert not cache.session.slots
        assert not turn.kv.holds_kv
    else:
        assert result.device_prefix_len == reusable
        assert turn.kv is slot.kv
        assert slot.kv.kv_allocated_len == reusable


@pytest.mark.parametrize("eviction", [False, True])
def test_npu_checks_turn_history_before_page_rewind(monkeypatch, eviction):
    cache = _FakeInnerCache(
        _FakeReqToTokenPool(torch.arange(8).reshape(1, 8)),
        _FakeAllocator(page_size=4),
        page_size=4,
    )
    slot = _finished_turn(cache, _FakeReq("session-a", 0, 7, 8))
    turn = _FakeReq("session-a", None, 0, 0)
    monkeypatch.setattr("sglang.srt.session.streaming_session.is_npu", lambda: True)
    if eviction:
        turn.eviction_request = object()
    else:
        slot.kv.mamba_last_track_seqlen = 7
        monkeypatch.setattr(
            StreamingSession, "_resumes_from_checkpoint", lambda self, kv: True
        )
    result = cache.session.try_match_prefix(
        SimpleNamespace(req=turn, key=list(range(7)), cow_mamba=False)
    )
    assert result.device_prefix_len == 4
    assert turn.kv is slot.kv
    assert turn.kv.kv_committed_len == turn.kv.kv_allocated_len == 4


def test_preabort_detaches_session_and_preserves_slot():
    """A request aborted before its match is detached from the session; the
    slot stays intact."""
    req_to_token = torch.arange(256, dtype=torch.int32).reshape(2, 128)
    req_to_token_pool = _FakeReqToTokenPool(req_to_token)
    allocator = _FakeAllocator(page_size=16)
    inner = _FakeInnerCache(
        req_to_token_pool,
        allocator,
        page_size=16,
        match_results=[
            MatchResult(
                device_prefix_len=0,
                last_device_node=None,
                last_host_node=None,
                best_match_node=None,
            )
        ],
    )
    tree_cache = inner
    tree_cache.session.slots["session-a"] = SessionSlot(
        kv=ReqKvInfo(
            req_pool_idx=0,
            kv_committed_len=48,
            kv_allocated_len=48,
            cache_protected_len=16,
        ),
    )

    req = _FakeReq("session-a", req_pool_idx=1, committed=1, allocated=1)
    req.to_finish = FINISH_ABORT("too long")

    result = tree_cache.match_prefix(
        SimpleNamespace(
            req=req,
            key=SimpleNamespace(token_ids=list(range(64))),
        )
    )

    assert req.session is None
    slot = tree_cache.session.slots["session-a"]
    assert slot.kv.req_pool_idx == 0
    assert slot.kv.kv_committed_len == 48
    assert slot.kv.kv_allocated_len == 48
    assert result.device_prefix_len == 0


def test_trim_overshoot_postcondition():
    """Every per-request KV cursor is capped at origin + finished_len and the
    tail past it is freed."""
    page_size = 1
    req_to_token = torch.arange(128, dtype=torch.int32).reshape(1, 128)
    req_to_token_pool = _FakeReqToTokenPool(req_to_token)
    allocator = _FakeAllocator()
    tree_cache = _FakeInnerCache(req_to_token_pool, allocator, page_size)

    # target = 26 + 12 = 38; the overshoot committed 40 and allocated 44.
    req = _FakeReq("session-a", req_pool_idx=0, committed=40, allocated=44)
    req.origin_input_ids = list(range(26))
    req.output_ids = list(range(14))
    req.kv.set_evicted_seqlen("swa", 42)

    tree_cache.session._trim_overshoot(req, finished_len=12)

    target = 38
    assert req.kv.kv_committed_len == target
    assert req.kv.kv_allocated_len == target
    assert req.kv.get_evicted_seqlen("swa") == target
    assert len(req.output_ids) == 12
    # [38, 42) already gave its SWA back, so the free splits at 42.
    assert [t.tolist() for t in allocator.freed] == [[38, 39, 40, 41], [42, 43]]


@pytest.mark.parametrize(
    "target, end, freed",
    [(17, 20, []), (17, 32, []), (17, 40, [(32, 40)]), (32, 48, [(32, 48)])],
)
def test_free_kv_aligned_skips_a_range_inside_the_partial_page(target, end, freed):
    """Rounding ``target`` up to a page boundary can move the start of the
    range at or past ``end``; such a rewind frees nothing and must not reach
    the cache at all, while a range that still spans a whole page is freed."""
    calls = []
    session = StreamingSession(
        SimpleNamespace(
            page_size=16, free_kv_row=lambda _kv, ranges: calls.extend(ranges)
        )
    )
    session._free_kv_aligned(None, target, end)
    assert calls == freed


@pytest.mark.parametrize("operation", ["trim", "match"])
@pytest.mark.parametrize("component", ["swa", "window_64"])
def test_session_rewind_keeps_component_cursors_page_aligned(operation, component):
    """Rewinding below any component cursor must free whole pages."""
    page_size = 16
    req_to_token = torch.arange(128, dtype=torch.int32).reshape(1, 128)
    req_to_token_pool = _FakeReqToTokenPool(req_to_token)
    allocator = _FakeAllocator(page_size=page_size)
    tree_cache = _FakeInnerCache(req_to_token_pool, allocator, page_size)

    # origin=26, finished=12 -> raw target 38 (mid-page); cursor 48 > target.
    req = _FakeReq("session-a", req_pool_idx=0, committed=52, allocated=64)
    req.origin_input_ids = list(range(26))
    req.output_ids = list(range(14))
    req.kv.set_evicted_seqlen("swa", 16)
    req.kv.set_evicted_seqlen(component, 48)

    if operation == "trim":
        tree_cache.session._trim_overshoot(req, finished_len=12)
        assert len(req.output_ids) == 12
    else:
        tree_cache.session.slots["session-a"] = SessionSlot(kv=req.detach_kv())
        req = _FakeReq("session-a", req_pool_idx=0, committed=0, allocated=0)
        result = tree_cache.match_prefix(SimpleNamespace(req=req, key=list(range(38))))
        assert result.device_prefix_len == 32

    # Rewound to floor_align(38) = 32; every cursor lands page-aligned.
    assert req.kv.kv_allocated_len == 32
    assert req.kv.kv_committed_len == 32
    assert req.kv.get_evicted_seqlen(component) == 32
    assert req.kv.max_evicted_seqlen == 32
    assert req.kv.get_evicted_seqlen("swa") == (32 if component == "swa" else 16)
    assert [t.tolist() for t in allocator.freed] == (
        [list(range(32, 48)), list(range(48, 64))]
        if component == "swa"
        else [list(range(32, 64))]
    )


@pytest.mark.parametrize("page_size", [1, 128])
def test_non_npu_session_keeps_exact_prefix(monkeypatch, page_size):
    from sglang.srt.session import streaming_session

    monkeypatch.setattr(streaming_session, "is_npu", lambda: False)
    cache = _FakeInnerCache(
        _FakeReqToTokenPool(torch.arange(256).reshape(1, 256)),
        _FakeAllocator(page_size=page_size),
        page_size=page_size,
    )
    slot = _finished_turn(cache, _FakeReq("session-a", 0, 129, 129))
    req = _FakeReq("session-a", None, 130, 0)
    result = cache.session.try_match_prefix(
        SimpleNamespace(req=req, key=req.origin_input_ids[:-1])
    )
    assert result.device_prefix_len == 129
    assert req.kv is slot.kv


@pytest.mark.parametrize("retained", [0, 8])
def test_attention_eviction_keeps_live_state_under_dflash(monkeypatch, retained):
    from sglang.srt.session import streaming_session

    monkeypatch.setattr(streaming_session, "is_npu", lambda: False)
    monkeypatch.setattr(
        streaming_session,
        "get_spec",
        lambda: SimpleNamespace(speculative_algorithm="DFLASH"),
    )
    cache = _single_row_cache()
    previous = _FakeReq("session-a", 0, retained, retained)
    previous.eviction_request = object()
    previous.kv.mamba_pool_idx = torch.tensor(1)
    cache.session.take(previous)
    req = _FakeReq("session-a", None, retained + 1, 0)
    req.eviction_request = object()
    params = SimpleNamespace(req=req, key=req.origin_input_ids[:-1], cow_mamba=True)

    result = cache.session.try_match_prefix(params)

    assert result.device_prefix_len == retained
    assert req.kv is previous.kv
    assert req.kv.mamba_cow_src_index is None


@pytest.mark.parametrize("already_borrowed", [False, True])
def test_paged_npu_mamba_rewind_drops_state_before_prefix_rematch(
    monkeypatch, already_borrowed
):
    """Replaying a KV tail must not start from the state after that tail."""
    from sglang.srt.session import streaming_session

    monkeypatch.setattr(streaming_session, "is_npu", lambda: True)
    pool = _FakeReqToTokenPool(torch.arange(256).reshape(1, 256))
    allocator = _FakeAllocator(page_size=128)
    allocator.state = SimpleNamespace(slots=Mock())
    cache = _FakeInnerCache(pool, allocator, page_size=128)
    previous = _FakeReq("session-a", 0, 129, 129)
    previous.kv.mamba_pool_idx = torch.tensor(1)
    cache.session.take(previous)
    slot = cache.session.slots["session-a"]
    req = _FakeReq("session-a", None, 130, 0)
    if already_borrowed:
        req.kv = slot.kv

    result = cache.session.try_match_prefix(
        SimpleNamespace(req=req, key=list(range(129)))
    )

    assert result is None  # Let the cache rematch a compatible KV + Mamba checkpoint.
    assert not req.kv.holds_kv and not req.kv.holds_mamba
    assert not cache.session.slots
    assert pool.free_slots == [0]
    allocator.state_slots.free.assert_called_once()


@pytest.mark.parametrize("cursor,miss", [(65, False), (66, True)])
def test_rewind_checks_each_windows_required_history(monkeypatch, cursor, miss):
    from sglang.srt.session import streaming_session

    monkeypatch.setattr(streaming_session, "is_npu", lambda: True)
    pool = _FakeReqToTokenPool(torch.arange(256).reshape(1, 256))
    cache = _FakeInnerCache(pool, _FakeAllocator(page_size=128), page_size=128)
    cache.window_sub_pools = lambda: (("wide", 63), ("narrow", 16))
    previous = _FakeReq("session-a", 0, 193, 193)
    cache.session.take(previous)
    slot = cache.session.slots["session-a"]
    slot.kv.set_evicted_seqlen("wide", cursor)
    slot.kv.set_evicted_seqlen("narrow", 112)
    req = _FakeReq("session-a", 0, 194, 0)
    result = cache.session.try_match_prefix(
        SimpleNamespace(req=req, key=list(range(193)))
    )
    if miss:
        assert result is None
        assert not cache.session.slots
        assert cache.req_to_token_pool.free_slots == [0]
    else:
        assert result.device_prefix_len == 128
        assert req.kv is slot.kv
        assert cache.req_to_token_pool.free_slots == []


@pytest.mark.parametrize("probe_first", [False, True])
@pytest.mark.parametrize(
    "consumed, depth, empty, quantized, block, expected",
    [
        (128, None, False, False, None, 128),  # No rewind, no checkpoint needed.
        (384, 256, False, False, None, 384),  # Never discard a newer aligned state.
        (129, 128, False, False, None, 128),
        (200, 128, False, False, None, 128),
        (200, 128, True, False, None, None),
        (200, 128, False, True, None, None),
        (200, 256, False, False, None, None),
        (385, 256, False, False, None, None),
        # A 256-token denoising block takes precedence over a 128-token page.
        (385, 256, False, False, 256, 256),
        (385, 384, False, False, 256, None),
    ],
)
def test_npu_mamba_checkpoint_on_page_rewind(
    monkeypatch, probe_first, consumed, depth, empty, quantized, block, expected
):
    from sglang.srt.session import streaming_session

    monkeypatch.setattr(streaming_session, "is_npu", lambda: True)
    monkeypatch.setattr(
        streaming_session,
        "get_spec",
        lambda: SimpleNamespace(speculative_algorithm=None),
    )
    pool = _FakeReqToTokenPool(torch.arange(512).reshape(1, 512))
    pool.get_mamba_ping_pong_keep_idx = lambda req: req.kv.mamba_last_track_idx
    allocator = _FakeAllocator(page_size=128)
    allocator.state = SimpleNamespace(
        slots=Mock(), ckpt_pool=Mock() if quantized else None
    )
    cache = _FakeInnerCache(pool, allocator, page_size=128)
    previous = _FakeReq("session-a", 0, consumed, consumed)
    previous.kv.mamba_pool_idx = torch.tensor(1)
    previous.kv.mamba_ping_pong_track_buffer = torch.tensor([-1 if empty else 7])
    previous.kv.mamba_ping_pong_empty = [empty]
    previous.kv.mamba_last_track_seqlen = depth
    previous.kv.mamba_last_track_idx = 0 if depth else None
    cache.session.take(previous)
    req = _FakeReq("session-a", None, consumed + 1, 0)
    if block is not None:
        req.dllm_config = DllmConfig("LowConfidence", {}, block, 15, 8)
    params = SimpleNamespace(
        req=req, key=list(range(consumed)), cow_mamba=not probe_first
    )
    if expected is None:
        result = cache.session.try_match_prefix(params)
        assert result is None and not req.kv.holds_mamba
    else:
        if probe_first:
            # A probe trims the row without staging the checkpoint copy.
            result = cache.session.try_match_prefix(params)
            assert result.device_prefix_len == req.kv.kv_committed_len == expected
            assert req.kv.mamba_cow_src_index is None
            params.cow_mamba = True

        # Retry admission with the borrowed record and its pending copy intact.
        for _ in range(2):
            result = cache.session.try_match_prefix(params)
            assert req.kv is previous.kv
            assert result.device_prefix_len == req.kv.kv_committed_len == expected
            if expected < consumed:
                assert req.kv.mamba_cow_src_index.tolist() == [7]
            else:
                assert req.kv.mamba_cow_src_index is None
        cache.session.release_session("session-a")
    assert not cache.session.slots
    assert allocator.state_slots.free.call_count == (1 if empty else 2)


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__, "-v"]))
