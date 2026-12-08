from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
import torch

from sglang.srt.environ import InvariantCheckLevel, envs
from sglang.srt.managers.req import Req, ReqKvInfo
from sglang.srt.managers.req_types import FINISH_ABORT, FINISH_LENGTH
from sglang.srt.managers.scheduler_components import request_retirer
from sglang.srt.managers.scheduler_components.request_retirer import RequestRetirer
from sglang.srt.mem_cache.allocator import BaseTokenToKVPoolAllocator
from sglang.srt.mem_cache.base_prefix_cache import (
    BasePrefixCache,
    MatchResult,
)
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.session.session_controller import Session, SessionController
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
    drop_aborted_turn = UnifiedRadixCache.drop_aborted_turn

    def __init__(self, req_to_token_pool, allocator, page_size, match_results=None):
        self.req_to_token_pool = req_to_token_pool
        self.token_to_kv_pool_allocator = allocator
        self.logical_page_size = allocator.page_size
        self.page_size = page_size
        self.match_results = list(match_results or [])
        self.session = StreamingSession(self)

    def checkpoint(self, req, *, up_to):
        pass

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

    def finish(self, handle, outcome):
        pass


class _FakeReq:
    finished = Req.finished
    finish_outside_step = Req.finish_outside_step
    release_mm_inputs_on_abort = Req.release_mm_inputs_on_abort
    owner_list = None
    exit_via = None
    cache_request_handle = None

    def __init__(
        self, session_id: str, req_pool_idx: int, committed: int, allocated: int
    ):
        self.session = SimpleNamespace(
            session_id=session_id,
            streaming=True,
            finish_req=lambda req: None,
            abort_req=lambda: None,
            _inflight=False,
        )
        self.kv = ReqKvInfo(
            req_pool_idx=req_pool_idx,
            kv_committed_len=committed,
            kv_allocated_len=allocated,
            cache_protected_len=0,
        )
        self.origin_input_ids = list(range(committed))
        self.output_ids = []
        self.extra_key = None
        self.cache_salt = None
        self.media_prefix_identity = None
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

    def get_mm_token_counts(self):
        return 0, 0, 0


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


def _session_turn(session, rid, *, committed):
    """A turn of a real streaming session, in flight as create_req leaves it."""
    req = _FakeReq(
        session.session_id, req_pool_idx=0, committed=committed, allocated=committed
    )
    req.rid = rid
    req.session = session
    req.origin_input_ids_unpadded = req.origin_input_ids
    req.full_untruncated_fill_ids = req.origin_input_ids
    session._inflight = True
    return req


def _queue_retirer(tree_cache):
    """The scheduler's retirer, as it aborts a request in the waiting queue."""
    return RequestRetirer(
        tree_cache=tree_cache,
        beam_coordinator=MagicMock(),
        hisparse_coordinator=None,
        uocr_runtime=None,
        sampling_params_pool=MagicMock(),
        send_abort_output=MagicMock(),
        stream_output=MagicMock(),
    )


def _strict():
    return envs.SGLANG_INVARIANT_CHECK.override(int(InvariantCheckLevel.STRICT))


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


def test_retracted_turn_stays_in_flight():
    """A retraction parks the turn's progress for its retry without ending the
    turn: a close waits for it until the retried turn finishes."""
    tree_cache = _single_row_cache()
    session = Session(capacity_of_str_len=0, session_id="session-a", streaming=True)
    req = _session_turn(session, "turn-1", committed=4)
    tree_cache.maybe_hand_to_session(req)
    record = req.kv

    assert tree_cache.session.try_cache_finished_req(req)  # retracted
    slot = tree_cache.session.slots["session-a"]
    assert slot.kv is record and req.kv is not record
    assert session.turns == {}
    assert SessionController._has_live_readers(session)
    assert slot.unfinished_turn is req

    # The retry borrows the record again, then finishes.
    tree_cache.match_prefix(SimpleNamespace(req=req, key=list(range(3))))
    assert req.kv is record
    tree_cache.maybe_hand_to_session(req)
    req.finished_reason = FINISH_LENGTH(length=0)
    assert tree_cache.session.try_cache_finished_req(req)
    assert slot.unfinished_turn is None
    assert session.turns == {"turn-1": req}
    assert not session._inflight


@pytest.mark.parametrize("abort_path", ["retirer", "match"])
def test_abort_of_a_retracted_turn_releases_its_progress(abort_path, monkeypatch):
    """Turn 2 is retracted, then aborted before it borrows the record again.
    The session continues from turn 1, so the record, which holds turn 2's
    progress past turn 1's end, is released."""
    tree_cache = _single_row_cache()
    tree_cache.match_results = [
        MatchResult(
            device_prefix_len=0,
            last_device_node=None,
            last_host_node=None,
            best_match_node=None,
        )
    ]
    session = Session(capacity_of_str_len=0, session_id="session-a", streaming=True)
    turn_1 = _session_turn(session, "turn-1", committed=4)
    tree_cache.maybe_hand_to_session(turn_1)
    turn_1.finished_reason = FINISH_LENGTH(length=0)
    assert tree_cache.session.try_cache_finished_req(turn_1)

    turn_2 = _session_turn(session, "turn-2", committed=0)
    turn_2.origin_input_ids = list(range(8))
    tree_cache.match_prefix(SimpleNamespace(req=turn_2, key=list(range(7))))
    tree_cache.maybe_hand_to_session(turn_2)
    turn_2.kv.kv_committed_len = turn_2.kv.kv_allocated_len = 10
    turn_2.output_ids = [8, 9]
    assert tree_cache.session.try_cache_finished_req(turn_2)  # retracted
    assert tree_cache.session.slots["session-a"].kv.kv_committed_len == 10

    allocator = tree_cache.token_to_kv_pool_allocator
    allocator.clear()
    if abort_path == "retirer":
        # The retracted turn waits in the queue; a client abort ends it there.
        monkeypatch.setattr(request_retirer, "make_abort_req", MagicMock())
        _queue_retirer(tree_cache).abort(turn_2)
    else:
        turn_2.to_finish = FINISH_ABORT("aborted")
        result = tree_cache.match_prefix(
            SimpleNamespace(req=turn_2, key=list(range(9)))
        )
        assert result.device_prefix_len == 0
        assert turn_2.session is None

    assert "session-a" not in tree_cache.session.slots
    assert [t.tolist() for t in allocator.freed] == [list(range(10))]
    assert tree_cache.req_to_token_pool.free_slots == [0]
    assert session.turns == {"turn-1": turn_1}
    assert not session._inflight


def test_no_turn_borrows_the_record_of_an_unfinished_turn():
    tree_cache = _single_row_cache()
    session = Session(capacity_of_str_len=0, session_id="session-a", streaming=True)
    turn_1 = _session_turn(session, "turn-1", committed=4)
    tree_cache.maybe_hand_to_session(turn_1)
    assert tree_cache.session.try_cache_finished_req(turn_1)  # retracted

    turn_2 = _session_turn(session, "turn-2", committed=0)
    with _strict(), pytest.raises(AssertionError, match="one_turn_per_record"):
        tree_cache.match_prefix(SimpleNamespace(req=turn_2, key=list(range(5))))


def test_an_unfinished_turn_is_never_recorded_as_finished():
    session = Session(capacity_of_str_len=0, session_id="session-a", streaming=True)
    turn = _session_turn(session, "turn-1", committed=4)
    with _strict(), pytest.raises(AssertionError, match="finish_of_running_turn"):
        session.finish_req(turn)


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


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__, "-v"]))
