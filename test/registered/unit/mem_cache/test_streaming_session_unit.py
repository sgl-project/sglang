from types import SimpleNamespace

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
from sglang.srt.mem_cache.kv.state_storage import ResumePoint, StateStorage
from sglang.srt.mem_cache.prefill_budget import PrefillBudget
from sglang.srt.mem_cache.prefill_match import (
    PendingStateInit,
    PrefillScan,
    PrefixMatchMode,
    take_pending_state_init,
)
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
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

    discard_prefill_match = BasePrefixCache.discard_prefill_match
    is_session_owned = BasePrefixCache.is_session_owned
    free_kv_row = BasePrefixCache.free_kv_row
    session_windows_cover = UnifiedRadixCache.session_windows_cover

    def window_slots(self):
        return ()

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
        self.match_results = list(match_results or [])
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

    def needs_host_load_back(self):
        return False

    def detach_kv(self):
        kv, self.kv = self.kv, ReqKvInfo()
        return kv


def _accept(cache, req, result):
    req.last_node = result.last_device_node
    req.prefix_len = result.device_prefix_len
    cache.session.offer(req, cache.session.find_active_slot(req)).accept()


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
    return tree_cache.session.slots.get(req.session.session_id)


@pytest.mark.parametrize("outcome", ["retry", "abort", "cancel", "pause"])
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
            result = cache.session.try_match_prefix(
                SimpleNamespace(req=b, key=b.origin_input_ids, cow_mamba=False)
            )
            _accept(cache, b, result)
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


def test_only_parked_rows_can_supply_a_session_prefix():
    cache = _single_row_cache()
    req = _FakeReq("session-a", 0, 4, 4)
    cache.session.take(req)
    probe = SimpleNamespace(req=req, key=range(2), cow_mamba=False)
    assert cache.session.try_match_prefix(probe) is None
    with _scan(cache, req, 2, miss=True).match(req) as scope:
        assert scope.offer is None
    assert req.kv.kv_allocated_len == 4
    assert not cache.token_to_kv_pool_allocator.freed

    req.finished_reason = FINISH_LENGTH(length=0)
    assert cache.session.try_cache_finished_req(req)
    next_turn = _FakeReq("session-a", None, 0, 0)
    probe = SimpleNamespace(req=next_turn, key=range(4), cow_mamba=False)
    assert cache.session.try_match_prefix(probe).device_prefix_len == 4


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
        result = tree_cache.match_prefix(SimpleNamespace(req=turn, key=list(range(5))))
        _accept(tree_cache, turn, result)
        assert turn.shares_history is publishes, salt
        assert tree_cache.session.checkpoints_into_tree(turn) is publishes, salt
        _finished_turn(tree_cache, turn)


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
        assert cache.session.find_active_slot(turn) is slot
        assert not turn.kv.holds_kv
    else:
        assert result.device_prefix_len == reusable
        assert not turn.kv.holds_kv
        _accept(cache, turn, result)
        assert turn.kv is slot.kv
        assert slot.kv.kv_allocated_len == reusable


def _recurrent_slot():
    cache = _FakeInnerCache(
        _FakeReqToTokenPool(torch.arange(32).reshape(1, 32)),
        _FakeAllocator(page_size=4),
        page_size=4,
        mamba=True,
    )
    cache.token_to_kv_pool_allocator.state = StateStorage.empty("mamba")
    cache.req_to_token_pool.get_mamba_ping_pong_other_idx = lambda pos: 1 - pos
    turn = _FakeReq("session-a", None, 0, 0)
    kv = ReqKvInfo(
        req_pool_idx=0,
        kv_committed_len=15,
        kv_allocated_len=15,
        mamba_pool_idx=torch.tensor(1),
        mamba_ping_pong_track_buffer=torch.tensor([2, 3]),
        mamba_ping_pong_empty=[False, False],
        mamba_last_track_idx=1,
        mamba_next_track_idx=0,
        mamba_last_track_seqlen=12,
        mamba_prev_track_seqlen=8,
    )
    slot = SessionSlot(kv=kv, working_depth=15)
    cache.session.slots["session-a"] = slot
    return cache, slot, turn


def _scan(cache, req, limit, *, budget=None, miss=False):
    def prepare(tree, *, match_mode):
        hit = tree.session.try_match_prefix(SimpleNamespace(req=req, key=range(limit)))
        if miss:
            req.last_node, req.prefix_len = None, 0
        else:
            req.last_node, req.prefix_len = hit.last_device_node, hit.device_prefix_len

    req.init_next_round_input = prepare
    return PrefillScan(
        cache=cache,
        mode=PrefixMatchMode.PREFILL,
        budget=budget or SimpleNamespace(),
        track_state=cache.mamba,
    )


def test_probe_rejection_and_interruption_preserve_both_sources():
    cache, slot, turn = _recurrent_slot()
    previous, parked = turn.kv, slot.kv
    scan = _scan(cache, turn, 9)
    for interrupted in (False, True):
        try:
            with scan.match(turn) as scope:
                assert turn.kv is not parked
                assert turn.kv.kv_allocated_len == 8
                assert turn.kv.mamba_cow_src_index is None
                assert scope.offer.valid()
                if interrupted:
                    raise InterruptedError
        except InterruptedError:
            pass
        assert turn.kv is previous and slot.kv is parked
        assert scan.budget.replacement is None
        assert parked.kv_allocated_len == 15
        assert parked.mamba_last_track_seqlen == 12
        assert parked.mamba_prev_track_seqlen == 8
        assert not cache.token_to_kv_pool_allocator.freed
    with scan.match(turn) as scope:
        scope.keep()
    assert turn.kv is slot.kv
    assert len(cache.token_to_kv_pool_allocator.freed) == 1
    assert slot.pending_copy == 0
    assert cache.session.find_parked_slot(turn) is None
    assert cache.session.will_lend_record(turn)
    cache.session.take(turn)
    copy = take_pending_state_init([turn], previous=PendingStateInit())
    assert copy.cow_sources.tolist() == [2]
    assert copy.cow_rows == (0,)
    cache.session.take(turn)
    assert take_pending_state_init([turn], previous=copy) == PendingStateInit()


def test_stale_offer_never_trims_a_replacement_or_a_changed_match():
    cache, slot, turn = _recurrent_slot()
    with _scan(cache, turn, 9).match(turn) as scope:
        slot.in_use = True
        assert not scope.offer.valid()
        slot.in_use = False
        turn.prefix_len = 7
        assert not scope.offer.valid()
        turn.prefix_len = 8
        slot.kv.mamba_ping_pong_empty[0] = True
        assert not scope.offer.valid()
        slot.kv.mamba_ping_pong_empty[0] = False
        cache.session.slots["session-a"] = SessionSlot(kv=slot.kv)
        with pytest.raises(RuntimeError, match="changed"):
            scope.keep()
    assert not turn.kv.holds_kv
    assert not cache.token_to_kv_pool_allocator.freed


def test_zeroed_match_retains_no_copy_and_releases_only_on_accept():
    cache, slot, turn = _recurrent_slot()
    scan = _scan(cache, turn, 9, miss=True)
    with scan.match(turn):
        assert turn.kv.mamba_needs_clear
    assert cache.session.find_active_slot(turn) is slot
    assert not cache.token_to_kv_pool_allocator.freed
    with scan.match(turn) as scope:
        scope.keep()
    assert not cache.session.slots
    assert not turn.kv.holds_kv
    assert turn.kv.mamba_needs_clear
    assert turn.kv.mamba_cow_src_index is None
    assert cache.req_to_token_pool.free_slots == [0]
    assert len(cache.token_to_kv_pool_allocator.freed) == 1


@pytest.mark.parametrize(
    "held,keep,end,free,fits",
    [
        (384, 256, 384, 0, True),
        (384, 256, 385, 0, False),
        (384, 256, 385, 128, True),
        (320, 290, 384, 0, True),
        (320, 290, 385, 0, False),
    ],
)
def test_admission_prices_only_its_own_whole_pages(held, keep, end, free, fits):
    allocator = _FakeAllocator(page_size=128)
    allocator.available_size = lambda: free
    cache = _FakeInnerCache(
        _FakeReqToTokenPool(torch.arange(512).reshape(1, 512)), allocator, 128
    )
    cache.evictable_size = lambda: 0
    turn = _FakeReq("session-a", None, 0, 0)
    slot = SessionSlot(
        kv=ReqKvInfo(req_pool_idx=0, kv_allocated_len=held, kv_committed_len=held)
    )
    cache.session.slots["session-a"] = slot
    budget = PrefillBudget(allocator, cache)
    other = PrefillBudget(allocator, cache)
    with _scan(cache, turn, keep, budget=budget).match(turn) as scope:
        assert other.remaining_current == free
        assert budget.remaining_current == free + (128 if keep == 256 else 0)
        assert (
            budget.check_prefill(
                extend_input_len=end - keep,
                total_tokens=end - keep + 128,
                max_new_tokens=0,
                input_tokens=end,
                chunk_limit=None,
            )[0]
            is fits
        )
        assert not allocator.freed
        if fits:
            scope.keep()
    assert budget.replacement is None
    assert len(allocator.freed) == int(fits and keep == 256)


def test_pd_receiver_releases_the_row_after_each_transfer():
    cache = _single_row_cache()
    cache.mamba = True
    state = StateStorage.empty("mamba")
    freed = []
    state.slots = SimpleNamespace(free=lambda indices: freed.extend(indices.tolist()))
    cache.token_to_kv_pool_allocator.state = state
    reset_context()
    publish(ServerArgs(model_path="dummy"), role="scheduler")
    try:
        with get_context().override_server_args(disaggregation_mode="decode"):
            for length in (4, 8):
                req = _FakeReq("receiver", 0, length, length)
                req.decode_batch_idx = 0
                req.kv.mamba_pool_idx = torch.tensor(1)
                cache.session.take(req)
                # Ranking and prebuilt batch assembly can both match after transfer.
                for cow in (False, True):
                    params = SimpleNamespace(req=req, key=range(length), cow_mamba=cow)
                    assert cache.session.try_match_prefix(params) is None
                    assert req.kv.req_pool_idx == 0
                    assert req.kv.mamba_pool_idx.item() == 1
                    assert not freed and not cache.req_to_token_pool.free_slots
                req.finished_reason = FINISH_LENGTH(length=0)
                assert cache.session.try_cache_finished_req(req)
                assert not cache.session.slots
                assert cache.req_to_token_pool.free_slots.pop() == 0
                assert freed.pop() == 1
    finally:
        reset_context()


def test_only_exact_recurrent_sources_are_usable():
    cache, slot, turn = _recurrent_slot()
    select = cache.session.resume_point
    assert select(slot, turn, 15) == ResumePoint(15)
    slot.working_depth = 12
    assert select(slot, turn, 12) == ResumePoint(12)
    slot.working_depth = 16  # a trim cannot rewind a state past the stop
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
    cache, _, turn = _recurrent_slot()
    cache.session.slots.clear()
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


def test_parked_checkpoint_survives_a_shorter_probe_until_acceptance(monkeypatch):
    cache, slot, turn = _recurrent_slot()
    monkeypatch.setattr("sglang.srt.session.streaming_session.is_npu", lambda: True)
    cache.session.slots.clear()
    previous = _FakeReq("session-a", 0, 15, 15)
    previous.kv = slot.kv
    previous.decode_batch_idx = 0
    reset_context()
    publish(ServerArgs(model_path="dummy"), role="scheduler")
    try:
        parked = _finished_turn(cache, previous)
        assert parked.retained_depth == 12
        with _scan(cache, turn, 9).match(turn):
            assert turn.prefix_len == 8
        assert parked.retained_depth == 12
        assert cache.session.resume_point(parked, turn, 15) == ResumePoint(12, 1)

        parked.kv.mamba_ping_pong_empty[1] = True
        with pytest.raises(RuntimeError, match="depth 12.*recurrent state"):
            cache.session.resume_point(parked, turn, 15)
        parked.kv.mamba_ping_pong_empty[1] = False
        with monkeypatch.context() as patch:
            patch.setattr(
                cache, "session_windows_cover", lambda kv, lock, depth: depth != 12
            )
            with pytest.raises(RuntimeError, match="depth 12.*window coverage"):
                cache.session.resume_point(parked, turn, 15)
        with _scan(cache, turn, 9).match(turn) as scope:
            scope.keep()
        assert parked.retained_depth is None
        assert parked.kv.kv_allocated_len == 8
    finally:
        reset_context()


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


def test_page_rewind_never_relabels_consumed_state(monkeypatch):
    cache, slot, turn = _recurrent_slot()
    monkeypatch.setattr("sglang.srt.session.streaming_session.is_npu", lambda: True)
    params = SimpleNamespace(req=turn, key=list(range(15)), cow_mamba=True)
    turn.eviction_request = SimpleNamespace(previous_committed_len=15)
    turn.origin_input_ids = list(range(16))
    with pytest.raises(ValueError, match="cannot rewind"):
        cache.session.validate_eviction_resume(turn)
    with pytest.raises(ValueError, match="cannot rewind"):
        cache.session.try_match_prefix(params)
    assert slot.kv.kv_committed_len == 15
    turn.eviction_request = None
    slot.kv.mamba_last_track_seqlen = 14
    result = cache.session.try_match_prefix(params)
    assert result.device_prefix_len == 8
    assert not turn.kv.holds_kv
    _accept(cache, turn, result)
    assert turn.kv.mamba_cow_src_index is None
    cache.session.take(turn)
    assert turn.kv.mamba_cow_src_index.tolist() == [2]
    assert turn.kv.mamba_last_track_seqlen == 8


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


def test_preabort_preserves_the_slot_until_retirement():
    """Matching a pending abort cannot settle the turn or consume the slot."""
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

    assert req.session is not None
    tree_cache.session.take(req)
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
        _accept(tree_cache, req, result)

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
