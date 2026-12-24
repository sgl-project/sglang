from types import SimpleNamespace

import pytest
import torch

from sglang.srt.dllm.config import DllmConfig
from sglang.srt.managers.req import Req, ReqKvInfo
from sglang.srt.managers.req_types import (
    FINISH_ABORT,
    FINISH_LENGTH,
    MultimodalDataItem,
    MultimodalInputs,
)
from sglang.srt.mem_cache.allocator import BaseTokenToKVPoolAllocator
from sglang.srt.mem_cache.base_prefix_cache import BasePrefixCache, MatchPrefixParams
from sglang.srt.mem_cache.common import drop_inflight_sampled_tail
from sglang.srt.mem_cache.kv.state_storage import ResumePoint, StateStorage
from sglang.srt.mem_cache.prefill_budget import PrefillBudget
from sglang.srt.mem_cache.prefill_match import (
    PendingStateInit,
    PrefillScan,
    PrefixMatchMode,
    take_pending_state_init,
)
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.multimodal.modality import Modality
from sglang.srt.runtime_context import get_context, publish, reset_context
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.server_args import ServerArgs
from sglang.srt.session.session_controller import Session
from sglang.srt.session.streaming_session import (
    ParkedPrefix,
    SessionSlot,
    StreamingSession,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.scheduler_test_utils import release_only_retirer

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
    enable_mamba_extra_buffer_lazy = False

    def __init__(self, req_to_token):
        self.req_to_token = req_to_token
        self.free_slots = []

    def free(self, req):
        self.free_slots.append(req.kv.req_pool_idx)
        req.kv.req_pool_idx = None


class _FakeInnerCache:
    """Cache with a real streaming session and no shared prefix tree."""

    session_windows_cover = UnifiedRadixCache.session_windows_cover

    def window_slots(self):
        return ()

    free_kv_row = BasePrefixCache.free_kv_row
    is_session_owned = BasePrefixCache.is_session_owned
    streaming_session_reusable_prefix_len = (
        UnifiedRadixCache.streaming_session_reusable_prefix_len
    )

    def __init__(
        self,
        req_to_token_pool,
        allocator,
        page_size,
        mamba=False,
        fences_loads=True,
    ):
        self.mamba = mamba
        self.fences_loads_behind_forward = fences_loads
        self.req_to_token_pool = req_to_token_pool
        self.token_to_kv_pool_allocator = allocator
        self.logical_page_size = allocator.page_size
        self.page_size = page_size
        self.session = StreamingSession(self)

    def checkpoint(self, req, *, up_to):
        pass

    def claim_kv_row(self, req):
        return self.session.try_cache_finished_req(req)

    def on_release(self, req, *, checkpointed):
        pass

    def finish(self, handle, outcome):
        pass

    def supports_prefix_sharing(self):
        return False

    def supports_mamba(self):
        return self.mamba

    def maybe_hand_to_session(self, req):
        self.session.take(req)

    def unlock(self, lock):
        pass


class _FakeReq:
    dllm_config = None
    prefix_match_alignment = Req.prefix_match_alignment
    is_dllm = Req.is_dllm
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
            history_namespace=None,
        )
        self.eviction_request = None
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


def _scan(cache, req, limit):
    def prepare(tree, *, match_mode, match_scope):
        hit = tree.session.try_match_prefix(
            MatchPrefixParams(
                req=req, key=range(limit), match_scope=match_scope, cow_mamba=True
            )
        )
        if hit is None:
            req.last_node, req.prefix_len = None, 0
        else:
            req.last_node, req.prefix_len = hit.last_device_node, hit.device_prefix_len

    req.init_next_round_input = prepare
    return PrefillScan(
        cache=cache,
        mode=PrefixMatchMode.PREFILL,
        track_state=cache.mamba,
        budget=PrefillBudget(cache.token_to_kv_pool_allocator, cache),
    ).match(req)


def _admit(cache, req, limit):
    with _scan(cache, req, limit) as match:
        match.keep()


def _finished_turn(tree_cache, req):
    """The session took the record at allocation; the turn then finished."""
    tree_cache.maybe_hand_to_session(req)
    req.finished_reason = FINISH_LENGTH(length=0)
    assert tree_cache.session.try_cache_finished_req(req)
    return tree_cache.session.slots.get(req.session.session_id)


@pytest.mark.parametrize(
    "outcome", ["retry", "abort", "cancel", "pause", "before_take", "empty_before_take"]
)
def test_retraction_keeps_the_append_private(outcome):
    """A yielded turn cannot be appended to or forked until it succeeds."""
    from array import array

    from sglang.srt.managers.io_struct import SessionParams, TokenizedGenerateReqInput
    from sglang.srt.managers.schedule_batch import retract_all, retract_victim
    from sglang.srt.runtime_context import get_parallel
    from sglang.srt.sampling.sampling_params import SamplingParams
    from sglang.srt.session.session_controller import Session, SessionController
    from sglang.test.scheduler_test_utils import release_only_retirer

    session = Session(128, "s", streaming=True, share_history_supported=True)
    cache = _single_row_cache()
    retirer = release_only_retirer(cache)

    def append(rid, ids, parent=None):
        packet = TokenizedGenerateReqInput(
            rid=rid,
            input_text="",
            input_ids=array("q", ids),
            input_embeds=None,
            mm_inputs=None,
            token_type_ids=None,
            sampling_params=SamplingParams(max_new_tokens=8),
            return_logprob=False,
            logprob_start_len=-1,
            top_logprobs_num=0,
            token_ids_logprob=None,
            stream=False,
            session_params=SessionParams(
                id="s", rid=parent, offset=-1 if parent else None
            ),
        )
        return session.create_req(packet, None, 128, set())

    def run(req, tokens):
        req.refresh_fill_ids()
        if not req.kv.holds_kv:
            req.kv = ReqKvInfo(req_pool_idx=0)
        cache.session.take(req)
        req.output_ids.extend(tokens)
        req.refresh_fill_ids()
        req.kv.set_row_len(len(req.full_untruncated_fill_ids) - 1)

    def finish(req):
        req.finish_outside_step(FINISH_LENGTH(length=len(req.output_ids)))
        retirer.release(req, checkpoint=False)

    reset_context()
    publish(ServerArgs(model_path="dummy"), role="scheduler")
    try:
        with get_parallel().override(tp_rank=0):
            a = append("A", [1, 2])
            run(a, [3])
            finish(a)
            b = append("B", [4, 5])
            _admit(
                cache,
                b,
                0 if outcome == "empty_before_take" else len(b.origin_input_ids),
            )
            if outcome in ("before_take", "empty_before_take"):
                b.finish_outside_step(FINISH_ABORT("cancelled before allocation"))
                retirer.release(b, checkpoint=False)
                assert cache.req_to_token_pool.free_slots == [0]
                assert torch.cat(cache.token_to_kv_pool_allocator.freed).tolist() == [
                    0,
                    1,
                ]
                assert not cache.session.slots and session._inflight_req is None
                assert list(append("C", [7]).origin_input_ids) == [1, 2, 3, 7]
                return
            run(b, [6, 8])
            if outcome in ("cancel", "pause"):
                reason = FINISH_ABORT("client cancelled")
                b.request_finish(reason)
                if outcome == "pause":
                    assert retract_all(reqs=[b], request_retirer=retirer) == [b]
                else:
                    assert not retract_victim(
                        b, request_retirer=retirer, evict_for_req_count=1
                    )
                assert b.to_finish is reason
                retirer.send_abort_output = lambda *args: None
                retirer.abort_retracted(b, reason=b.to_finish)
                assert not cache.session.slots and session._inflight_req is None
                assert list(append("C", [7]).origin_input_ids) == [1, 2, 3, 7]
                return
            retry = outcome == "retry"
            assert retirer.retract(b, evict_for_req_count=0, offload_kv=False)
            assert SessionController._has_live_readers(session)
            assert append("blocked", [7]).to_finish is not None
            assert list(append("fork-a", [7], "A").origin_input_ids) == [1, 2, 7]
            assert append("fork-b", [7], "B").to_finish is not None
            assert cache.req_to_token_pool.free_slots == [0]
            assert not cache.session.slots
            if retry:
                run(b, [9])
                assert not cache.session.checkpoints_into_tree(b)
                finish(b)
                assert b.session is session
                expected = [1, 2, 3, 4, 5, 6, 8, 9, 7]
            else:
                b.finish_outside_step(FINISH_ABORT("cancelled"))
                retirer.release(b, checkpoint=False)
                expected = [1, 2, 3, 7]
            assert not SessionController._has_live_readers(session)
            c = append("C", [7])
            assert list(c.origin_input_ids) == expected
            session.finish_req(b)
            assert session._inflight_req is c
            assert list(session.turns) == ["B" if retry else "A"]
            if not retry:
                # A new row cannot publish under a different namespace.
                c.cache_salt = "other"
                c.shares_history = True
                run(c, [])
                assert not cache.session.checkpoints_into_tree(c)
                c.finish_outside_step(FINISH_ABORT("cancelled"))
                cache.checkpoint = lambda *a, **kw: pytest.fail("published private KV")
                retirer.release(c, checkpoint=True)
                assert session._inflight_req is None
    finally:
        reset_context()


def test_only_a_completed_turn_has_a_parked_prefix():
    cache = _single_row_cache()
    session = cache.session
    first = _FakeReq("s", 0, 4, 4)
    session.take(first)
    slot = session.borrowed_slot(first)
    assert slot is not None
    assert session.find_parked_slot(first) is None

    first.finished_reason = FINISH_LENGTH(length=0)
    assert session.try_cache_finished_req(first)
    second = _FakeReq("s", None, 0, 0)
    second.origin_input_ids = list(range(4))
    assert session.find_parked_slot(second) is slot
    parked = slot.parked
    params = MatchPrefixParams(req=second, key=second.origin_input_ids, is_probe=True)
    assert session.try_match_prefix(params).device_prefix_len == 4
    assert slot.parked is parked
    _admit(cache, second, 4)
    assert slot.parked is None
    session.take(second)
    assert session.find_parked_slot(second) is None
    assert session.borrowed_slot(second) is slot

    # Another chunk of the same turn keeps the loan.
    session.take(second)
    assert slot.parked is None
    second.finished_reason = FINISH_LENGTH(length=0)
    assert session.try_cache_finished_req(second)
    assert session.find_parked_slot(second) is slot
    assert slot.parked is not parked
    assert slot.kv.kv_committed_len == 4

    session.release_session("s")
    assert slot.parked is None
    assert cache.req_to_token_pool.free_slots == [0]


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
    for salt, publishes in ((None, True), ("sglang-mm-v1:other", False)):
        tree_cache = _single_row_cache()
        _finished_turn(tree_cache, _FakeReq("session-a", 0, 4, 4))
        turn = _FakeReq("session-a", None, 0, 0)
        turn.shares_history = True
        turn.cache_salt = salt
        _admit(tree_cache, turn, 5)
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
        MatchPrefixParams(req=turn, key=list(range(key_len)), is_probe=True)
    )
    assert cache.session.find_parked_slot(turn) is slot
    assert slot.kv.kv_committed_len == committed
    _admit(cache, turn, key_len)
    if not reusable:
        assert result is None
        assert not cache.session.slots
        assert not turn.kv.holds_kv
    else:
        assert result.device_prefix_len == reusable
        assert turn.kv is slot.kv
        assert slot.kv.kv_allocated_len == reusable


def _recurrent_cache(page_size=4):
    cache = _FakeInnerCache(
        _FakeReqToTokenPool(torch.arange(4 * page_size).reshape(1, -1)),
        _FakeAllocator(page_size=page_size),
        page_size=page_size,
        mamba=True,
    )
    cache.token_to_kv_pool_allocator.state = StateStorage.empty("mamba")
    cache.req_to_token_pool.get_mamba_ping_pong_other_idx = lambda pos: 1 - pos
    return cache


def _tracked_turn(depth=15, latest=12, previous=8):
    req = _FakeReq("session-a", 0, depth, depth)
    kv = req.kv
    kv.mamba_pool_idx = torch.tensor(1)
    kv.mamba_ping_pong_track_buffer = torch.tensor([2, 3])
    kv.mamba_ping_pong_empty = [False, False]
    kv.mamba_last_track_idx = 1
    kv.mamba_next_track_idx = 0
    kv.mamba_last_track_seqlen = latest
    kv.mamba_prev_track_seqlen = previous
    return req


def _recurrent_slot(req=None, *, page_size=4):
    cache = _recurrent_cache(page_size)
    if req is None:
        req = _tracked_turn()
    slot = SessionSlot(kv=req.kv, parked=ParkedPrefix(req.kv.kv_committed_len))
    cache.session.slots["session-a"] = slot
    return cache, slot, _FakeReq("session-a", None, 0, 0)


def test_only_exact_recurrent_sources_are_usable():
    cache, slot, turn = _recurrent_slot()
    select = cache.session.resume_point
    assert select(slot, turn, 15) == ResumePoint(15)
    slot.parked = ParkedPrefix(12)
    assert select(slot, turn, 12) == ResumePoint(12)
    slot.parked = ParkedPrefix(16)  # a trim cannot rewind a state past the stop
    assert select(slot, turn, 15) == ResumePoint(12, 1)
    assert select(slot, turn, 11) == ResumePoint(8, 0)
    slot.kv.mamba_ping_pong_empty[0] = True
    assert select(slot, turn, 11) is None
    slot.kv.mamba_ping_pong_empty[0] = False
    slot.kv.mamba_prev_track_seqlen = None  # another writer claimed it
    assert select(slot, turn, 11) is None
    slot.kv.restore_done_event = object()
    assert select(slot, turn, 15) is None
    slot.kv.restore_done_event = None
    cache.token_to_kv_pool_allocator.state.ckpt_pool = object()
    assert select(slot, turn, 15) is None


@pytest.mark.parametrize("decode_steps", [0, 1])
def test_replay_ring_needs_a_complete_working_state(decode_steps):
    cache = _recurrent_cache()
    turn = _FakeReq("session-a", None, 0, 0)
    previous = _FakeReq("session-a", 0, 5, 5)
    previous.decode_batch_idx = decode_steps
    previous.kv.protect_prefix(4)
    previous.lock = lock = object()
    unlocked = []
    cache.unlock = unlocked.append
    previous.kv.mamba_pool_idx = torch.tensor(1)
    state = cache.token_to_kv_pool_allocator.state
    state.pool = SimpleNamespace(
        replayssm_write_pos=object(), replayssm_spec_write_pos=None
    )
    assert not state.can_resume_after_decode
    reset_context()
    publish(ServerArgs(model_path="dummy"), role="scheduler")
    try:
        parked = _finished_turn(cache, previous)
        if decode_steps:
            assert parked is None
            assert unlocked == [lock]
            assert cache.req_to_token_pool.free_slots == [0]
            assert cache.token_to_kv_pool_allocator.freed[0].tolist() == [4]
        else:
            assert cache.session.resume_point(parked, turn, 5) == ResumePoint(5)
            assert not unlocked
    finally:
        reset_context()


def test_verify_park_returns_pages_after_last_readable_checkpoint(monkeypatch):
    cache = _recurrent_cache()
    turn = _FakeReq("session-a", None, 0, 0)
    previous = _tracked_turn()
    previous.kv.kv_allocated_len = 16
    monkeypatch.setattr(
        "sglang.srt.session.streaming_session.get_spec",
        lambda: SimpleNamespace(speculative_algorithm="EAGLE"),
    )
    parked = _finished_turn(cache, previous)
    assert parked.kv.kv_allocated_len == parked.kv.kv_committed_len == 12
    assert cache.token_to_kv_pool_allocator.freed[0].tolist() == [12, 13, 14]
    assert cache.session.resume_point(parked, turn, 9) == ResumePoint(8, 0)


def test_parking_returns_the_lazy_lookahead_before_another_turn(monkeypatch):
    from sglang.srt.mem_cache.kv.requests import RequestTable

    cache = _recurrent_cache()
    turn = _FakeReq("session-a", None, 0, 0)
    previous = _tracked_turn()
    previous.decode_batch_idx = 1
    cache.token_to_kv_pool_allocator.state.pool = SimpleNamespace(
        replayssm_write_pos=None
    )
    previous.kv.mamba_prev_track_seqlen = None
    table = cache.req_to_token_pool
    table.enable_mamba_extra_buffer_lazy = True
    table.req_index_to_mamba_ping_pong_track_buffer_mapping = torch.tensor([[2, 3]])
    table.set_mamba_ping_pong_slot = RequestTable.set_mamba_ping_pong_slot.__get__(
        table
    )
    released = []
    cache.token_to_kv_pool_allocator.state.slots = SimpleNamespace(
        free=lambda slots: released.append(slots.clone())
    )
    monkeypatch.setattr(
        "sglang.srt.session.streaming_session.get_spec",
        lambda: SimpleNamespace(speculative_algorithm=None),
    )
    parked = _finished_turn(cache, previous)
    assert [slots.tolist() for slots in released] == [[2]]
    assert parked.kv.mamba_ping_pong_empty == [True, False]
    assert parked.kv.mamba_next_track_idx == parked.kv.mamba_last_track_idx == 1
    assert cache.session.resume_point(parked, turn, 12) == ResumePoint(12, 1)
    _admit(cache, turn, 12)
    assert len(released) == 1


def test_eviction_requires_readable_state_even_with_an_empty_tail():
    cache, slot, turn = _recurrent_slot()
    slot.kv.truncate(0)
    turn.eviction_request = SimpleNamespace(previous_committed_len=0)
    turn.session.eviction_state = SimpleNamespace(physical_tokens=15)
    turn.origin_input_ids = [5]
    assert cache.session.resume_point(slot, turn, 0) == ResumePoint(0)
    slot.kv.mamba_needs_clear = True
    with pytest.raises(ValueError, match="recurrent state at depth 0"):
        cache.session.validate_eviction_resume(turn)
    cache.session.slots.clear()
    with pytest.raises(ValueError, match="retained state at depth 0"):
        cache.session.validate_eviction_resume(turn)


def test_window_holes_and_released_locks_exclude_a_checkpoint():
    cache, slot, turn = _recurrent_slot()
    cache.window_slots = lambda: ("short", "long")
    cache.window_sub_pool_of_slot = lambda window: window
    cache.components = {
        "short": SimpleNamespace(sliding_window_size=2),
        "long": SimpleNamespace(sliding_window_size=6),
    }
    slot.kv.protect_prefix(4)
    receipt = SimpleNamespace(
        component_lock_uuids={"short": 1, "long": None}, skipped_lock_components=()
    )
    slot.lock = SimpleNamespace(receipt=receipt, swa_released=False)
    select = cache.session.resume_point
    assert select(slot, turn, 8) == ResumePoint(8, 0)
    receipt.skipped_lock_components = ("long",)
    assert select(slot, turn, 8) is None
    assert select(slot, turn, 12) == ResumePoint(12, 1)
    slot.kv.set_evicted_seqlen("long", 8)
    assert select(slot, turn, 12) is None
    assert select(slot, turn, 15) == ResumePoint(15)
    assert slot.kv.max_evicted_seqlen == 8


def test_eviction_rejects_a_page_rewind_before_releasing_state(monkeypatch):
    cache, slot, turn = _recurrent_slot()
    monkeypatch.setattr("sglang.srt.session.streaming_session.is_npu", lambda: True)
    turn.eviction_request = SimpleNamespace(previous_committed_len=15)
    with pytest.raises(ValueError, match="cannot rewind"):
        cache.session.try_match_prefix(MatchPrefixParams(req=turn, key=range(15)))
    assert cache.session.find_parked_slot(turn) is slot
    assert slot.kv.kv_allocated_len == 15
    assert not cache.token_to_kv_pool_allocator.freed


def test_npu_rewind_requires_state_at_the_aligned_depth(monkeypatch):
    previous = _tracked_turn(depth=300, latest=300, previous=None)
    cache, slot, turn = _recurrent_slot(previous, page_size=128)
    kv = slot.kv
    monkeypatch.setattr("sglang.srt.session.streaming_session.is_npu", lambda: True)
    params = MatchPrefixParams(req=turn, key=range(300), is_probe=True)
    assert cache.session.try_match_prefix(params) is None
    assert slot.kv is kv and kv.kv_allocated_len == 300

    kv.mamba_prev_track_seqlen = 256
    _admit(cache, turn, 300)
    assert turn.prefix_len == turn.kv.mamba_last_track_seqlen == 256
    assert turn.kv.mamba_cow_src_index.tolist() == [2]


@pytest.mark.parametrize(
    "consumed, latest, previous, block, expected, source",
    [
        (128, None, None, None, 128, None),  # Aligned working state.
        (129, None, None, None, None, None),  # Cannot replay from state 129.
        (129, 128, None, None, 128, 3),
        (200, 128, None, None, 128, 3),
        (384, 256, None, None, 384, None),
        (385, 256, None, None, 256, 3),  # Deepest readable page.
        (385, 384, None, 256, None, None),  # Page but not block aligned.
        (385, 384, 256, 256, 256, 2),
    ],
)
def test_npu_mamba_checkpoint_on_page_rewind(
    monkeypatch, consumed, latest, previous, block, expected, source
):
    """Parking can trim KV without rewinding the live Mamba state."""
    from sglang.srt.session import streaming_session

    monkeypatch.setattr(streaming_session, "is_npu", lambda: True)
    monkeypatch.setattr(
        streaming_session,
        "get_spec",
        lambda: SimpleNamespace(speculative_algorithm=None),
    )
    cache = _recurrent_cache(page_size=128)
    first = _tracked_turn(consumed, latest, previous)
    first.decode_batch_idx = 0
    turn = _FakeReq("session-a", None, 0, 0)
    if block is not None:
        first.dllm_config = turn.dllm_config = DllmConfig(
            "LowConfidence", {}, block, 15, 8
        )
    slot = _finished_turn(cache, first)
    if expected is None:
        assert slot is None
        assert cache.req_to_token_pool.free_slots == [0]
        return

    assert slot.kv.kv_committed_len == expected
    assert slot.parked.working_depth == consumed
    probe = MatchPrefixParams(req=turn, key=range(consumed), is_probe=True)
    assert cache.session.try_match_prefix(probe).device_prefix_len == expected
    assert slot.kv.mamba_cow_src_index is None

    _admit(cache, turn, consumed)
    assert turn.prefix_len == expected
    if source is None:
        assert turn.kv.mamba_cow_src_index is None
    else:
        assert turn.kv.mamba_last_track_seqlen == expected
        assert turn.kv.mamba_cow_src_index.tolist() == [source]


def test_non_npu_session_keeps_exact_recurrent_prefix(monkeypatch):
    monkeypatch.setattr("sglang.srt.session.streaming_session.is_npu", lambda: False)
    previous = _tracked_turn(depth=129, latest=128, previous=None)
    cache, slot, turn = _recurrent_slot(previous, page_size=128)
    _admit(cache, turn, 129)
    assert turn.prefix_len == 129
    assert turn.kv is slot.kv
    assert turn.kv.mamba_cow_src_index is None


@pytest.mark.parametrize("retained", [0, 8])
def test_attention_eviction_keeps_live_state_on_admission(retained):
    cache, slot, turn = _recurrent_slot(page_size=1)
    slot.kv.truncate(retained)
    turn.eviction_request = SimpleNamespace(previous_committed_len=retained)
    _admit(cache, turn, retained)
    assert turn.prefix_len == retained
    assert turn.kv is slot.kv
    assert turn.kv.mamba_pool_idx.item() == 1
    assert turn.kv.mamba_cow_src_index is None


def test_short_matches_cannot_consume_the_next_turn():
    cache = _single_row_cache()
    slot = _finished_turn(cache, _FakeReq("s", 0, 12, 12))
    turn = _FakeReq("s", None, 0, 0)
    previous, original, parked = turn.kv, slot.kv, slot.parked

    def assert_rolled_back():
        assert turn.kv is previous
        assert slot.parked is parked and slot.kv is original
        assert original.kv_allocated_len == 12
        assert not cache.token_to_kv_pool_allocator.freed

    with _scan(cache, turn, 4):
        assert turn.kv.kv_allocated_len == 4
    assert_rolled_back()
    with pytest.raises(InterruptedError), _scan(cache, turn, 4):
        assert turn.kv.kv_allocated_len == 4
        raise InterruptedError
    assert_rolled_back()

    _admit(cache, turn, 12)
    assert turn.prefix_len == 12 and turn.kv is slot.kv
    assert slot.parked is None
    assert not cache.token_to_kv_pool_allocator.freed


def test_private_credit_excludes_partial_pages_and_dead_window_rows():
    cache = _single_row_cache()
    slot = _finished_turn(cache, _FakeReq("s", 0, 15, 15))
    slot.kv.set_evicted_seqlen("swa", 12)
    turn = _FakeReq("s", None, 0, 0)
    with _scan(cache, turn, 5) as match:
        assert match.session_match.returned_tokens(4) == 8
        assert match.session_match.returned_tokens(4, "swa") == 4


def test_stale_match_cannot_release_a_reparked_row():
    cache = _single_row_cache()
    slot = _finished_turn(cache, _FakeReq("s", 0, 12, 12))
    turn = _FakeReq("s", None, 0, 0)
    with _scan(cache, turn, 4) as match:
        slot.parked = ParkedPrefix()
        with pytest.raises(RuntimeError, match="changed"):
            match.keep()
    assert not turn.kv.holds_kv
    assert slot.kv.kv_allocated_len == 12
    assert not cache.token_to_kv_pool_allocator.freed


def test_direct_rematch_keeps_the_pending_checkpoint_copy():
    cache, slot, turn = _recurrent_slot()
    params = MatchPrefixParams(req=turn, key=range(9), cow_mamba=True)
    for _ in range(2):
        hit = cache.session.try_match_prefix(params)
        assert hit.device_prefix_len == 8
        assert turn.kv is slot.kv and turn.kv.mamba_cow_src_index.tolist() == [2]
        assert cache.session.find_parked_slot(turn) is None
    cache.session.take(turn)


def test_decode_preallocation_can_repeat_a_match_until_take():
    cache = _single_row_cache()
    slot = _finished_turn(cache, _FakeReq("s", 0, 12, 12))
    turn = _FakeReq("s", None, 0, 0)
    for _ in range(2):
        hit = cache.session.try_match_prefix(MatchPrefixParams(req=turn, key=range(12)))
        turn.last_node, turn.prefix_len = hit.last_device_node, hit.device_prefix_len
        assert turn.kv is slot.kv and turn.prefix_len == 12
    cache.session.take(turn)
    assert cache.session.find_parked_slot(turn) is None
    # Decode with radix disabled rematches after the transfer. An unrelated
    # reader and a ranking probe have no right to that live destination.
    other = _FakeReq("s", None, 0, 0)
    assert (
        cache.session.try_match_prefix(MatchPrefixParams(req=other, key=range(12)))
        is None
    )
    assert (
        cache.session.try_match_prefix(
            MatchPrefixParams(req=turn, key=range(8), is_probe=True)
        )
        is None
    )
    hit = cache.session.try_match_prefix(MatchPrefixParams(req=turn, key=range(12)))
    assert hit.device_prefix_len == 12 and turn.kv is slot.kv
    assert not cache.token_to_kv_pool_allocator.freed


def test_checkpoint_copy_is_staged_once_for_the_admitted_turn():
    cache, slot, turn = _recurrent_slot()
    original = slot.parked
    for _ in range(2):
        with _scan(cache, turn, 9):
            assert turn.kv.mamba_cow_src_index.tolist() == [2]
            assert slot.kv.mamba_cow_src_index is None
        assert turn.kv.mamba_cow_src_index is None
        assert slot.parked is original and slot.kv.kv_allocated_len == 15
        assert cache.session.resume_point(slot, turn, 12) == ResumePoint(12, 1)
    _admit(cache, turn, 9)
    assert turn.prefix_len == 8
    assert turn.kv.mamba_last_track_seqlen == 8
    cache.session.take(turn)
    copy = take_pending_state_init([turn], previous=PendingStateInit())
    assert copy.cow_sources.tolist() == [2]
    cache.session.take(turn)
    assert take_pending_state_init([turn], previous=copy) == PendingStateInit()


def test_preabort_preserves_the_slot_until_retirement():
    """Matching a pending abort cannot settle the turn or consume the slot."""
    cache = _FakeInnerCache(
        _FakeReqToTokenPool(torch.arange(256, dtype=torch.int32).reshape(2, 128)),
        _FakeAllocator(page_size=16),
        page_size=16,
    )
    previous = _FakeReq("s", 0, 48, 48)
    previous.kv.protect_prefix(16)
    previous.lock = object()
    slot = _finished_turn(cache, previous)
    parked = slot.parked
    req = _FakeReq("s", req_pool_idx=1, committed=1, allocated=1)
    req.to_finish = FINISH_ABORT("too long")

    params = MatchPrefixParams(req=req, key=range(64))
    assert cache.session.try_match_prefix(params) is None
    assert req.session is not None
    cache.session.take(req)
    assert cache.session.slots["s"] is slot and slot.parked is parked
    assert slot.kv.req_pool_idx == 0
    assert slot.kv.kv_committed_len == slot.kv.kv_allocated_len == 48
    assert slot.kv.cache_protected_len == 16
    assert not cache.token_to_kv_pool_allocator.freed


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
        tree_cache.session.slots["session-a"] = SessionSlot(
            kv=req.detach_kv(), parked=ParkedPrefix()
        )
        req = _FakeReq("session-a", None, 0, 0)
        _admit(tree_cache, req, 38)
        assert req.prefix_len == 32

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


def test_streaming_session_releases_committed_mm_respecting_retract_and_page_floor(
    monkeypatch,
):
    """Retraction, partial tail pages, unreadable mamba state, and window holes
    never release historical media that a later turn might need to replay."""
    req_to_token = torch.arange(128, dtype=torch.int32).reshape(1, 128)
    tree_cache = _FakeInnerCache(
        _FakeReqToTokenPool(req_to_token), _FakeAllocator(page_size=16), page_size=16
    )
    retirer = release_only_retirer(tree_cache)
    session = Session(
        capacity_of_str_len=0,
        session_id="session-mm",
        streaming=True,
        max_retained_mm_items=0,
        tree_cache=tree_cache,
    )
    req = Req(
        rid="r0",
        origin_input_text=None,
        origin_input_ids=list(range(20)),
        sampling_params=SamplingParams(max_new_tokens=4),
        session=session,
        vocab_size=1024,
    )
    session._inflight_req = req
    early = MultimodalDataItem(
        modality=Modality.IMAGE, offsets=[(2, 12)], feature=torch.ones(1024)
    )
    tail = MultimodalDataItem(
        modality=Modality.IMAGE, offsets=[(14, 18)], feature=torch.ones(1024)
    )
    req.extend_image_inputs(MultimodalInputs(mm_items=[early, tail]))
    req.kv = ReqKvInfo(
        req_pool_idx=0, kv_committed_len=20, kv_allocated_len=20, cache_protected_len=0
    )
    tree_cache.maybe_hand_to_session(req)

    # retraction (finished_reason=None): returns False (drops slot), leaves
    # media features and _session_mm_items intact for subsequent retry/abort
    monkeypatch.setattr(
        "sglang.srt.session.streaming_session.get_spec",
        lambda: SimpleNamespace(speculative_algorithm=None),
    )
    assert tree_cache.session.try_cache_finished_req(req) is False
    assert early.feature is not None and tail.feature is not None
    assert req._session_mm_items == [early, tail]
    assert "session-mm" not in tree_cache.session.slots

    # re-admit and finish via RequestRetirer.release with page_size=16:
    # safe floor is 16 -> early (end=12) freed, tail (end=18) kept
    req.kv = ReqKvInfo(
        req_pool_idx=0, kv_committed_len=20, kv_allocated_len=20, cache_protected_len=0
    )
    tree_cache.maybe_hand_to_session(req)
    req.finished_reason = FINISH_LENGTH(length=0)
    retirer.release(req, checkpoint=True)
    assert early.feature is None
    assert tail.feature is not None
    assert req._session_mm_items == []
    assert tree_cache.session.reusable_prefix_len("session-mm") == 16

    # Mamba slot with working_depth=None (e.g. spec decode / !can_resume_after_decode):
    # no checkpoint -> 0; tracked checkpoint at 16 -> 16; attention eviction -> 16.
    mamba_cache = _FakeInnerCache(
        _FakeReqToTokenPool(req_to_token),
        _FakeAllocator(page_size=16),
        page_size=16,
        mamba=True,
    )
    kv_mamba = ReqKvInfo(
        req_pool_idx=0,
        kv_committed_len=20,
        kv_allocated_len=20,
        cache_protected_len=0,
        mamba_pool_idx=torch.tensor(0),
        mamba_last_track_seqlen=None,
    )
    slot_no_ckpt = SessionSlot(kv=kv_mamba, parked=ParkedPrefix(working_depth=None))
    mamba_cache.token_to_kv_pool_allocator.state = SimpleNamespace(
        resume_points=lambda pool, kv, wd: (
            [ResumePoint(kv.mamba_last_track_seqlen)]
            if kv.mamba_last_track_seqlen is not None
            else []
        )
    )
    assert mamba_cache.session._safe_committed_mm_prefix_len(slot_no_ckpt) == 0
    slot_evict = SessionSlot(
        kv=kv_mamba,
        parked=ParkedPrefix(working_depth=None),
        attention_eviction=True,
    )
    assert mamba_cache.session._safe_committed_mm_prefix_len(slot_evict) == 16
    kv_mamba.mamba_last_track_seqlen = 16
    assert mamba_cache.session._safe_committed_mm_prefix_len(slot_no_ckpt) == 16

    # Window hole reported by session_windows_cover -> safe floor drops to 0.
    monkeypatch.setattr(
        mamba_cache, "session_windows_cover", lambda kv, lock, depth: False
    )
    assert mamba_cache.session._safe_committed_mm_prefix_len(slot_no_ckpt) == 0
    assert mamba_cache.session._safe_committed_mm_prefix_len(slot_evict) == 0


def test_attention_eviction_trim_resets_released_mm_bounds():
    """Dropping evicted tail media keeps released-media bounds consistent with retained KV."""
    tree_cache = _FakeInnerCache(
        _FakeReqToTokenPool(torch.arange(128, dtype=torch.int32).reshape(1, 128)),
        _FakeAllocator(page_size=1),
        page_size=1,
    )
    session = Session(
        capacity_of_str_len=0,
        session_id="session-evict-mm",
        streaming=True,
        max_retained_mm_items=1,
        tree_cache=tree_cache,
        attention_eviction=True,
    )
    img0 = MultimodalDataItem(
        modality=Modality.IMAGE, offsets=[(2, 6)], feature=torch.ones(64)
    )
    img1 = MultimodalDataItem(
        modality=Modality.IMAGE, offsets=[(10, 14)], feature=torch.ones(64)
    )
    mm = MultimodalInputs(mm_items=[img0, img1])
    req = Req(
        rid="r0",
        origin_input_text=None,
        origin_input_ids=list(range(20)),
        sampling_params=SamplingParams(max_new_tokens=4),
        session=session,
        vocab_size=1024,
    )
    req.extend_image_inputs(mm)
    session.turns["r0"] = req

    assert session.release_committed_mm_features(20) == 1
    assert session._released_mm_before_pos == 7
    assert session._next_unreleased_mm_idx == 1

    # Partial eviction retains img0 (released) and drops img1 -> bounds stay at 7.
    StreamingSession._trim_evicted_media(req, retained_len=8)
    session.on_media_trimmed(req.multimodal_inputs)
    assert session._released_mm_before_pos == 7
    assert session._next_unreleased_mm_idx == 1
    assert req.multimodal_inputs.released_mm_before_pos == 7

    # Full eviction drops img0 too -> bounds reset to 0 so later turns continue.
    StreamingSession._trim_evicted_media(req, retained_len=2)
    session.on_media_trimmed(req.multimodal_inputs)
    assert req.multimodal_inputs is None
    assert session._released_mm_before_pos == 0
    assert session._next_unreleased_mm_idx == 0


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__, "-v"]))
