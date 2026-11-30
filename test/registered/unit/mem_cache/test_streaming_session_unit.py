from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.srt.disaggregation.decode import DecodePreallocQueue
from sglang.srt.managers.req import Req, ReqKvInfo
from sglang.srt.managers.req_types import FINISH_ABORT, FINISH_LENGTH
from sglang.srt.mem_cache.allocation import alloc_for_extend
from sglang.srt.mem_cache.allocator import BaseTokenToKVPoolAllocator
from sglang.srt.mem_cache.base_prefix_cache import (
    BasePrefixCache,
    MatchResult,
)
from sglang.srt.model_executor.encoder_swa_replay import resets_swa_window
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.server_args import ServerArgs
from sglang.srt.session.session_controller import Session
from sglang.srt.session.streaming_session import SessionSlot, StreamingSession
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.scheduler_test_utils import release_only_retirer

register_cpu_ci(est_time=11, suite="base-a-test-cpu")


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

    # The release path of a request that runs on a session record.
    def claim_kv_row(self, req):
        return self.session.try_cache_finished_req(req)

    def finish(self, handle, outcome):
        pass

    def on_release(self, req, *, checkpointed):
        pass

    def supports_prefix_sharing(self):
        return False


class _FakeReq:
    release_mm_inputs_on_abort = Req.release_mm_inputs_on_abort
    admission_kv = Req.admission_kv
    borrow_session_slot = Req.borrow_session_slot
    session_slot_to_borrow = None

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
    kv = req.admission_kv()
    assert kv.kv_allocated_len == 32
    assert kv.kv_committed_len == 32
    assert kv.get_evicted_seqlen(component) == 32
    assert kv.max_evicted_seqlen == 32
    assert kv.get_evicted_seqlen("swa") == (32 if component == "swa" else 16)
    assert [t.tolist() for t in allocator.freed] == (
        [list(range(32, 48)), list(range(48, 64))]
        if component == "swa"
        else [list(range(32, 64))]
    )


@pytest.fixture
def published_context():
    # Release and retraction read the serving, speculative and disaggregation bags.
    publish(ServerArgs(model_path="dummy"), role="test")
    yield
    reset_context()


def _matched_waiting_turn():
    """A session whose finished turn left its record (row 0) in the slot, and
    its next turn, matched against the slot but not admitted."""
    cache = _single_row_cache()
    slot = SessionSlot(
        kv=ReqKvInfo(req_pool_idx=0, kv_committed_len=8, kv_allocated_len=8)
    )
    cache.session.slots["session-a"] = slot
    session = Session(1 << 20, session_id="session-a", streaming=True)
    # The turn is in flight from its creation until it finishes or aborts.
    session._inflight = True
    turn = Req("turn", "", list(range(12)), SamplingParams())
    turn.session = session
    result = cache.match_prefix(SimpleNamespace(req=turn, key=list(range(11))))
    assert result.device_prefix_len == 8
    return cache, slot, session, turn


def test_a_match_lends_the_session_record_at_admission():
    """The match only names the slot; the turn runs on its record from
    admission, at the top of the extend allocation or the PD preallocation."""
    for admit in ("alloc_for_extend", "pd_prealloc"):
        cache, slot, session, turn = _matched_waiting_turn()
        assert turn.kv is not slot.kv and not turn.kv.holds_kv
        assert turn.session_slot_to_borrow is slot
        assert turn.admission_kv() is slot.kv

        class Admitted(Exception):
            pass

        def first_step(*_args, **_kwargs):
            # The first thing admission does runs on the lent record.
            assert turn.kv is slot.kv
            raise Admitted

        with pytest.raises(Admitted):
            if admit == "alloc_for_extend":
                alloc_for_extend(
                    SimpleNamespace(reqs=[turn], maybe_evict_swa=first_step)
                )
            else:
                queue = DecodePreallocQueue.__new__(DecodePreallocQueue)
                queue.req_to_token_pool = cache.req_to_token_pool
                queue.token_to_kv_pool_allocator = cache.token_to_kv_pool_allocator
                with patch(
                    "sglang.srt.disaggregation.decode.kv_storage_of",
                    side_effect=first_step,
                ):
                    queue._pre_alloc(turn)
        assert turn.session_slot_to_borrow is None
        assert cache.session.slots.get("session-a") is slot


def test_a_matched_waiting_turn_does_not_reset_the_swa_window():
    """Before admission the turn's own record has no row, but it will run on the
    session's row, so it is not a new request for the SWA window."""
    cache, slot, session, turn = _matched_waiting_turn()
    assert turn.kv.req_pool_idx is None
    assert not resets_swa_window(turn)
    turn.borrow_session_slot()
    assert not resets_swa_window(turn)
    turn.is_retracted = True
    assert resets_swa_window(turn)


def test_aborting_a_matched_waiting_turn_keeps_the_session_record(
    published_context,
):
    """An abort or timeout of a turn that never ran ends that turn only: the
    session keeps its record and row for the next turn."""
    cache, slot, session, turn = _matched_waiting_turn()
    turn.finish_outside_step(FINISH_ABORT("timed out in the queue"))

    release_only_retirer(tree_cache=cache).release(turn, checkpoint=False)

    assert cache.session.slots.get("session-a") is slot
    assert slot.kv.req_pool_idx == 0 and slot.kv.kv_allocated_len == 8
    assert cache.req_to_token_pool.free_slots == []
    assert cache.token_to_kv_pool_allocator.freed == []
    # The aborted turn no longer holds the session.
    assert not session._inflight


def test_retracting_a_matched_waiting_turn_leaves_the_session_alone(
    published_context,
):
    """A turn that never ran is not a finished turn: retracting it neither
    finishes the session turn nor touches the record."""
    cache, slot, session, turn = _matched_waiting_turn()

    resumable = release_only_retirer(tree_cache=cache).retract(
        turn, remaining_req_count=0, offload_kv=False
    )

    assert resumable
    assert session._inflight
    assert session.turns == {}
    assert cache.session.slots.get("session-a") is slot
    assert slot.kv.req_pool_idx == 0 and slot.kv.kv_allocated_len == 8
    assert cache.req_to_token_pool.free_slots == []
    assert turn.session_slot_to_borrow is None


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__, "-v"]))
