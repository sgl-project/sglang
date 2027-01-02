from array import array
from functools import partial
from types import SimpleNamespace as NS
from unittest.mock import MagicMock, patch

import pytest
import torch

from sglang.srt.managers.req import Req, ReqKvInfo
from sglang.srt.managers.req_types import (
    FINISH_LENGTH,
    FINISH_MATCHED_TOKEN,
    MultimodalDataItem,
    MultimodalInputs,
)
from sglang.srt.mem_cache.allocator import BaseTokenToKVPoolAllocator
from sglang.srt.mem_cache.base_prefix_cache import MatchPrefixParams
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.model_executor.forward_batch_info import (
    ForwardBatch,
    compute_spec_mrope_positions,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.sampling.penalties import _stop_token_ids
from sglang.srt.sampling.sampling_params import SamplingParams as SP
from sglang.srt.session.attention_eviction import (
    AttentionEvictionState,
    EvictionRequest,
)
from sglang.srt.session.session_controller import Session
from sglang.srt.session.streaming_session import SessionSlot, StreamingSession
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")
T = torch.tensor


def _pos(start: int, length: int) -> list[list[int]]:
    a = list(range(start, start + length))
    return [a, a, a]


def _mm(start: int, end: int) -> MultimodalDataItem:
    return MultimodalDataItem(
        feature=torch.ones(end - start + 1, 4), modality="image", offsets=[(start, end)]
    )


class _DummyAlloc(BaseTokenToKVPoolAllocator):
    def __init__(self, page_size: int = 1):
        super().__init__(256, page_size, torch.bfloat16, "cpu", None, False)
        self.freed: list[torch.Tensor] = []

    clear = lambda self: self.freed.clear()
    alloc = lambda self, n: torch.arange(n, dtype=torch.int64)
    free = lambda self, idx: self.freed.append(idx.clone())


class _FakeCache:
    def __init__(self, page_size: int = 1):
        self.page_size, self.freed_ranges, self.unlocked = page_size, [], []
        rows = torch.arange(256, dtype=torch.int64).unsqueeze(0).repeat(4, 1)
        self.req_to_token_pool = NS(req_to_token=rows, holds_state_slots=True)
        self.token_to_kv_pool_allocator = _DummyAlloc(page_size=page_size)
        self.free_kv_row = lambda kv, r: self.freed_ranges.extend(r)
        self.unlock = lambda lock: self.unlocked.append(lock)
        self.supports_mamba = lambda: True


def test_eviction_state_deferred_keep_and_evict():
    st = AttentionEvictionState()
    kw = dict(evict_to=0, keep_first_token_ids=[200, 201], prefill_only=False)
    r1 = st.prepare([10, 11, 12, 13], _pos(0, 4), **kw)
    assert (r1.previous_committed_len, r1.physical_start) == (0, 0)
    assert st.finish(
        r1, input_ids=r1.input_ids, output_ids=[99, 98, 97], consumed_len=6
    ) == (0, True)
    assert (st.committed_len, st.physical_tokens, st.input_ids) == (0, 6, ())

    gapped = [[10, 11, 12], [10, 11, 13], [10, 12, 13]]
    r2 = st.prepare([20, 21, 22], gapped, **kw)
    assert (r2.previous_committed_len, r2.physical_start) == (0, 6)
    assert r2.position_slice(0, 5) == [[*ax, 14, 15] for ax in gapped]
    assert st.finish(
        r2, input_ids=r2.input_ids, output_ids=[200, 205], consumed_len=4
    ) == (4, False)
    assert (st.committed_len, st.physical_tokens) == (4, 10)
    assert st.input_ids == (20, 21, 22, 200, 205)

    r3 = st.prepare([30, 31], _pos(20, 2), evict_to=4, prefill_only=True)
    assert (r3.previous_committed_len, r3.physical_start) == (4, 10)
    n3 = len(r3.input_ids)
    assert st.finish(r3, input_ids=r3.input_ids, output_ids=[], consumed_len=n3) == (
        4,
        True,
    )
    assert (st.committed_len, st.physical_tokens) == (4, 10 + (n3 - 4))


def test_eviction_state_validation_and_abort_poison():
    st = AttentionEvictionState()
    bad = dict(evict_to=None, keep_first_token_ids=[5], prefill_only=False)
    with pytest.raises(ValueError, match="evict_attention_to"):
        st.prepare([1, 2], _pos(0, 2), **bad)
    r1 = st.prepare([1, 2, 3], _pos(0, 3), evict_to=2, prefill_only=True)
    with pytest.raises(ValueError, match="split"):
        r1.validate_input([1, 2, 3], MultimodalInputs(mm_items=[_mm(1, 2)]))
    st.abort(r1, consumed=False)
    assert not st.failed
    r2 = st.prepare([1, 2, 3], _pos(0, 3), evict_to=0, prefill_only=True)
    st.abort(r2, consumed=True)
    assert st.failed
    with pytest.raises(ValueError, match="failed"):
        st.prepare([4], _pos(5, 1), evict_to=None, prefill_only=False)


def test_explicit_mrope_extend_decode_and_spec_verify():
    axes = ((10, 11, 12, 13), (10, 11, 15, 16), (10, 12, 15, 16))
    ev = EvictionRequest((1, 2, 3, 4), axes, 0, 8, 0)
    req_ev, req_pl = (
        NS(eviction_request=ev, session=None),
        NS(eviction_request=None, session=None),
    )
    b_ext = NS(
        reqs=[req_ev, req_pl],
        multimodal_inputs=[None, None],
        extend_lens=[4, 2],
        prefix_lens=[0, 0],
        dllm_config=None,
    )
    fake_exec = NS(deterministic=NS(rl_on_policy_target=None))
    with patch(
        "sglang.srt.model_executor.forward_batch_info.get_exec", return_value=fake_exec
    ):
        ext_pos = ForwardBatch.extend_mrope_positions_cpu(b_ext, T([4, 2]))
    assert ext_pos[:, :4].tolist() == [list(a) for a in axes]
    assert ext_pos[:, 4:].tolist() == [[0, 1]] * 3

    mm_n, mm_d = NS(mrope_position_delta=None), NS(mrope_position_delta=T([[3]]))
    cpu = torch.device("cpu")
    spec = compute_spec_mrope_positions(T([4, 5, 6, 2, 3, 4]), [mm_n, mm_d], 2, cpu)
    assert (
        spec[:, :3].tolist() == [[4, 5, 6]] * 3
        and spec[:, 3:].tolist() == [[5, 6, 7]] * 3
    )

    fb = ForwardBatch(
        forward_mode=ForwardMode.TARGET_VERIFY,
        batch_size=2,
        input_ids=torch.zeros(6, dtype=torch.int64),
        req_pool_indices=T([0, 1]),
        seq_lens=T([4, 2], dtype=torch.int32),
        out_cache_loc=torch.zeros(6, dtype=torch.int64),
        seq_lens_sum=6,
    )
    fb.compute_spec_mrope_positions(
        NS(device=cpu),
        NS(reqs=[req_ev, req_pl], multimodal_inputs=[mm_n, mm_d]),
        seq_positions=T([[4, 5, 6], [2, 3, 4]]),
    )
    assert fb.mrope_positions[:, :3].tolist() == [[17, 18, 19]] * 3
    assert fb.mrope_positions[:, 3:].tolist() == [[5, 6, 7]] * 3


def test_streaming_session_eviction_trim_media_and_dflash_bonus():
    ss = StreamingSession(_FakeCache(page_size=1))
    ss._storage = lambda: NS(park_row=lambda s: None, unpark_row=lambda s: None)

    sess = Session(1024, "ev1", streaming=True, attention_eviction=True)
    ev = sess.eviction_state.prepare(
        [10, 11, 12, 13],
        _pos(0, 4),
        evict_to=0,
        keep_first_token_ids=[999],
        prefill_only=False,
    )
    kv = ReqKvInfo(
        req_pool_idx=0, kv_allocated_len=6, kv_committed_len=6, mamba_pool_idx=T(0)
    )
    mm = _mm(0, 2)
    req = Req("r1", "", [10, 11, 12, 13], SP(max_new_tokens=2), session=sess)
    req.eviction_request, req.kv, req.spec_verify_ct = ev, kv, 1
    req.output_ids, req.finished_len, req.finished_reason = (
        array("q", [42, 43]),
        2,
        FINISH_LENGTH(length=2),
    )
    req.multimodal_inputs, req.mm_token_counts_ready = (
        MultimodalInputs(mm_items=[mm]),
        True,
    )
    sess._inflight_req = req
    ss.slots["ev1"] = SessionSlot(kv=kv, publishes_prompt=False)
    with patch.object(MultimodalDataItem, "release_transport_proxies") as mock_rel:
        assert ss.try_cache_finished_req(req) is True
        mock_rel.assert_called_once()
    es = sess.eviction_state
    assert (es.committed_len, es.physical_tokens) == (0, 5)
    assert (kv.kv_allocated_len, kv.kv_committed_len) == (0, 0)
    assert (
        mm.feature is None
        and req.multimodal_inputs is None
        and not req.mm_token_counts_ready
    )
    pool = ReqToTokenPool(size=2, row_width=16, device="cpu", enable_memory_saver=False)
    assert pool.alloc([NS(kv=kv)]) == [0]


def test_abort_before_turn_registration_releases_eviction_reservation():
    """Rejecting an append after prepare could block every later append."""
    from sglang.test.test_utils import published_topology

    sess = Session(256, "s1", streaming=True, attention_eviction=True)
    req = Req("a", "", [1], SP(max_new_tokens=1), session=sess)
    req.eviction_request = sess.eviction_state.prepare(
        [1], _pos(0, 1), evict_to=None, prefill_only=False
    )
    with published_topology():
        req.set_finish_with_abort("invalid append")
    retry = sess.eviction_state.prepare(
        [2], _pos(0, 1), evict_to=None, prefill_only=False
    )
    assert retry.input_ids == (2,)


def test_session_abort_identity_guard_and_match_tree_bypass():
    sess = Session(256, "s1", streaming=True, attention_eviction=True)
    ev = sess.eviction_state.prepare(
        [1, 2], _pos(0, 2), evict_to=None, prefill_only=False
    )
    req_a = NS(eviction_request=ev, kv=ReqKvInfo())
    sess._inflight_req = req_a
    sess.abort_req(NS(eviction_request=None, kv=ReqKvInfo()))
    assert sess._inflight is True and sess._inflight_req is req_a
    sess.abort_req(req_a)
    assert sess._inflight is False and sess.eviction_state.failed is False
    # A late abort from the previous turn cannot clear its successor.
    next_req = NS(
        eviction_request=sess.eviction_state.prepare(
            [3], _pos(0, 1), evict_to=None, prefill_only=False
        ),
        kv=ReqKvInfo(),
    )
    sess._inflight_req = next_req
    sess.abort_req(NS(eviction_request=ev, kv=ReqKvInfo()))
    assert sess._inflight_req is next_req
    with pytest.raises(ValueError, match="already has an active request"):
        sess.eviction_state.prepare([4], _pos(0, 1), evict_to=None, prefill_only=False)

    empty = object()
    fail = MagicMock(side_effect=AssertionError("must not match tree"))
    fake = NS(disable=False, tree_core=NS(empty_match_result=empty, match_prefix=fail))
    p = MatchPrefixParams(key=array("q", [1, 2]), req=NS(eviction_request=object()))
    assert UnifiedRadixCache._match_tree(fake, p) is empty


def test_stop_token_ids_only_finish_and_penalties():
    from sglang.srt.beam_search.coordinator import BeamCoordinator

    with pytest.raises(ValueError, match="stop_token_ids_only"):
        SP(stop_token_ids_only=True)
    with pytest.raises(ValueError, match="stop_token_ids_only"):
        SP(stop_token_ids=[99], ignore_eos=True, stop_token_ids_only=True)
    sp = SP(max_new_tokens=16, stop_token_ids=[99], stop_token_ids_only=True)
    req = Req("stop-only", None, [10, 11], sp, vocab_size=128, eos_token_ids={2, 4})
    req.tokenizer = NS(eos_token_id=2, additional_stop_token_ids={3})
    cached = req.get_stop_token_ids()
    assert cached == frozenset({99}) and req.get_stop_token_ids() is cached
    assert _stop_token_ids(req, vocab_size=128) == [99]
    assert BeamCoordinator._collect_stop_token_ids(req, sp, vocab_size=128) == [99]
    req.output_ids.extend([2, 3, 4])
    assert req._check_token_based_finish([2, 3, 4]) is False
    assert req.finished_reason is None
    req.output_ids.append(99)
    assert req._check_token_based_finish([99]) is True
    assert isinstance(req.finished_reason, FINISH_MATCHED_TOKEN)
    assert req.finished_reason.matched == 99 and req.finished_len == 4
    req.sampling_params = SP(max_new_tokens=16, stop_token_ids=[88])
    assert req.get_stop_token_ids() == frozenset({2, 3, 4, 88})


def test_dflash_eviction_verify_accept_clamps_at_max_tokens_and_stop():
    from sglang.srt.managers.req_types import InitialReasoningState
    from sglang.srt.sampling.verify_accept import BlockAccept
    from sglang.srt.speculative.dflash_worker_v2 import DFlashWorkerV2

    vmap = {10: "ab", 11: "cd", 12: "ef", 13: "gh", 21: "xy", 99: "<STOP>"}
    tok = NS(
        eos_token_id=2,
        additional_stop_token_ids=set(),
        encode=lambda s, add_special_tokens=False: list(s.encode("utf-8")),
        decode=lambda ids: "".join(vmap.get(int(t), "?") for t in ids),
    )

    def _mk(rid, sp, is_evict=True):
        r = Req(rid, None, [1, 2, 3], sp, vocab_size=128)
        r.tokenizer = tok
        r.output_ids.append(10)  # preserve real array('q')
        if is_evict:
            r.eviction_request = object()
        return r

    sp_b, sp_r = (
        SP(max_new_tokens=32, stop=["bc"]),
        SP(max_new_tokens=32, stop_regex=["b[c]d"]),
    )
    sp_b.normalize(tok)
    sp_r.normalize(tok)
    sp_s = SP(max_new_tokens=32, stop_token_ids=[99], stop_token_ids_only=True)
    reqs = [
        _mk("ev-len", SP(max_new_tokens=5)),
        _mk("ev-stop", sp_s),
        _mk("ev-str", sp_b),
        _mk("ev-rx", sp_r),
        _mk("plain", SP(max_new_tokens=5), is_evict=False),
    ]
    pl = T([100, 200, 300, 400, 500])
    row = list(range(11, 19))
    toks = T([row, [21, 99, 23, 24, 25, 26, 27, 28], row, row, list(range(31, 39))])
    _ba = lambda tk, ln, bn, p: BlockAccept(
        tokens=tk,
        accept_lens=ln,
        num_correct_drafts=ln - 1,
        bonus_tokens=bn,
        new_seq_lens=p + ln.long(),
    )
    lens = T([8, 6, 2, 2, 7], dtype=torch.int32)
    w = NS(
        _streaming_session_enabled=True,
        model_config=None,
        _eviction_clamped_accept_len=DFlashWorkerV2._eviction_clamped_accept_len,
    )
    _cl = lambda rs, mc, ac, p: DFlashWorkerV2._clamp_eviction_verify_accept(
        w, batch=NS(reqs=rs, model_config=mc), accept=ac, prefix_lens=p
    )
    c = _cl(reqs, None, _ba(toks, lens, T([18, 26, 12, 12, 37]), pl), pl)
    assert c.accept_lens.tolist() == [4, 2, 1, 1, 7]
    assert c.bonus_tokens.tolist() == [14, 99, 11, 11, 37]
    assert c.new_seq_lens.tolist() == [104, 202, 301, 401, 507]
    assert c.num_correct_drafts.tolist() == [7, 5, 1, 1, 6]

    class Grammar:
        current_token = 10
        count = 0

        def accept_token(self, token):
            if self.is_terminated():
                return
            self.current_token = token
            self.count += 1

        def is_terminated(self):
            return self.count == self.end

        def rollback(self, count):
            self.count -= count

    grammar = reqs[0].grammar = Grammar()
    for grammar.end, kept in ((1, 1), (2, 2), (6, 4)):
        guarded = _cl(reqs, None, _ba(toks, lens, T([18, 26, 12, 12, 37]), pl), pl)
        assert guarded.accept_lens.tolist() == [kept, 2, 1, 1, 7]
        assert guarded.new_seq_lens[0].item() == 100 + kept
        assert grammar.count == 0 and grammar.current_token == 10

    # A terminated matcher ignores accepts. Rolling one back would erase a real token.
    grammar.end = grammar.count = 1
    with patch.object(grammar, "rollback") as rollback:
        assert DFlashWorkerV2._eviction_clamped_accept_len(reqs[0], row) == 1
        rollback.assert_not_called()

    _dt = lambda fn: NS(decode=fn, eos_token_id=None, additional_stop_token_ids=None)
    sp_a = SP(max_new_tokens=10, stop_regex="^2")
    sp_a.stop_strs, sp_a.stop_regex_strs, sp_a.stop_regex_max_len = [], ["^2"], 1
    ra = Req("r-anchor", None, [0], sp_a, vocab_size=128)
    ra.tokenizer = _dt(lambda ids: "".join(str(int(t)) for t in ids))
    ra.output_ids = array("q", [1, 2])
    assert ra.find_str_stop_accepted_len([3, 4, 5]) == 1
    ra.output_ids.extend([3, 4, 5])
    assert ra._check_str_based_finish(3) is True and ra.finished_len == 3

    vt = {10: "a", 99: "</think>", 20: "STOP", 30: "x", 40: "y"}
    sp_t = SP(max_new_tokens=10, stop="STOP", ignore_stop_in_reasoning=True)
    sp_t.stop_strs, sp_t.stop_str_max_len = ["STOP"], 4
    rt = Req(
        "r-think",
        None,
        [0],
        sp_t,
        vocab_size=128,
        initial_reasoning_state=InitialReasoningState.OPEN,
    )
    rt.tokenizer = _dt(lambda ids: "".join(vt.get(int(t), "?") for t in ids))
    _mc = lambda la: NS(
        think_end_ids=[99],
        think_end_lookahead_id=la,
        think_implicit_end_ids=None,
        think_start_ids=None,
        self_opened_think_start_ids=None,
    )
    mcfg, sched_cfg = _mc(None), _mc(77)
    assert rt.find_str_stop_accepted_len([10, 99, 20, 30, 40], mcfg) == 3
    assert rt._is_reasoning_over is False and rt.reasoning_tokens == 0
    rt.eviction_request, w.model_config = object(), mcfg
    la_acc = _ba(T([[77, 20, 30, 40]]), T([4], dtype=torch.int32), T([40]), T([100]))
    assert _cl([rt], sched_cfg, la_acc, T([100])).accept_lens.tolist() == [2]


def test_eviction_rope_bounds_backend_gate_skip_radix_retract_and_queue_tracking():
    from http import HTTPStatus

    from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
        MambaAttnBackendBase,
    )
    from sglang.srt.layers.attention.linear.gdn_backend import GDNAttnBackend
    from sglang.srt.managers.io_struct import (
        OpenSessionReqInput,
        SessionParams,
        TokenizedGenerateReqInput,
    )
    from sglang.srt.managers.req_types import FINISH_ABORT
    from sglang.srt.managers.scheduler_components.prefill_admission import PrefillAdder
    from sglang.srt.managers.scheduler_components.request_list import (
        IndexedReqList,
        ListKind,
        move,
    )
    from sglang.srt.managers.scheduler_components.request_retirer import RequestRetirer
    from sglang.srt.managers.utils import validate_input_length
    from sglang.srt.session.session_controller import SessionController
    from sglang.test.test_utils import published_topology

    ev = EvictionRequest((1, 2), ((100, 101),) * 3, 0, 0, evict_to=0)
    vp = lambda mpe, mnt: ev.validate_positions(
        max_position_embeddings=mpe, max_new_tokens=mnt, spec_verify_margin=15
    )
    vp(128, 10)
    with pytest.raises(ValueError, match="exceeding RoPE limit"):
        vp(128, 12)
    vp(102, 0)
    assert GDNAttnBackend.supports_retained_recurrent_state is True
    assert MambaAttnBackendBase.supports_retained_recurrent_state is False

    ctrl_bad = SessionController(_FakeCache(), attention_eviction_supported=False)
    o = OpenSessionReqInput(
        session_id="bad",
        capacity_of_str_len=128,
        streaming=True,
        attention_eviction=True,
    )
    with published_topology():
        assert ctrl_bad.open(o).success is False

    def _tok_req(rid: str):
        sp = SessionParams(
            id="ev-skip", evict_attention_to=0, mrope_positions=_pos(0, 2)
        )
        kw = dict(rid=rid, input_text="", input_ids=array("q", [1, 2]), mm_inputs=None)
        kw.update(
            input_embeds=None, token_type_ids=None, sampling_params=SP(max_new_tokens=4)
        )
        kw.update(return_logprob=False, logprob_start_len=-1, top_logprobs_num=0)
        return TokenizedGenerateReqInput(
            **kw, token_ids_logprob=None, stream=False, session_params=sp
        )

    sess = Session(256, "ev-skip", streaming=True, attention_eviction=True)
    built = sess.create_req(_tok_req("r-ev"), None, 128, set())
    assert built.eviction_request is not None and built.skip_radix_cache_insert is True
    err = validate_input_length(built, 1, False, is_multimodal=False)
    assert err is not None and len(built.origin_input_ids) == 2

    with published_topology():
        built.priority = 100
        hi = Req("hi", None, [1, 2], SP(max_new_tokens=4), vocab_size=128)
        hi.priority = 1
        adder = NS(
            chunked_req_waits=False,
            mm_patches_fit=lambda req: True,
            running_batch=NS(reqs=[built]),
            preempt_list=[],
            priority_scheduling_preemption_threshold=0,
            memory_budget=NS(
                remaining_for_preemption=lambda r: 0, prices_by_demand=False
            ),
            estimator=NS(admitted_decode=lambda r: 4, running_decode=lambda r: 100),
            _at_prefill_request_limit=lambda: False,
        )
        for name in ("_preemption_candidates", "_outranks", "_victims_by_tokens"):
            setattr(adder, name, partial(getattr(PrefillAdder, name), adder))
        assert PrefillAdder.preempt_to_schedule(adder, hi, None) is False

    pending = FINISH_ABORT("OOM abort", status_code=HTTPStatus.INTERNAL_SERVER_ERROR)
    built.request_finish(pending)
    noop = lambda *a, **k: None
    r_kw = dict(
        tree_cache=NS(req_to_token_pool=None, token_to_kv_pool_allocator=None),
        sampling_params_pool=NS(release=noop),
        beam_coordinator=NS(retire_group=noop),
        hisparse_coordinator=None,
        uocr_runtime=None,
        stream_output=noop,
        send_abort_output=noop,
    )
    retirer = RequestRetirer(**r_kw)
    evict_p = (
        "sglang.srt.managers.scheduler_components.request_retirer.evict_from_tree_cache"
    )
    with published_topology(), patch(evict_p):
        assert retirer.retract(built, evict_for_req_count=1, offload_kv=False) is False
    assert built.to_finish is pending and built.finished_reason is pending
    assert built.to_finish.status_code == HTTPStatus.INTERNAL_SERVER_ERROR

    tr2 = _tok_req("r-ev2")
    sess2 = Session(256, "ev-skip", streaming=True, attention_eviction=True)
    abort_me = sess2.create_req(tr2, None, 128, set())
    with published_topology():
        abort_me.set_finish_with_abort("logprob_start_len too large")
    assert abort_me.eviction_request is None and list(abort_me.origin_input_ids) == [0]
    retry = sess2.create_req(tr2, None, 128, set())
    assert retry.eviction_request is not None and retry.finished_reason is None

    pred = lambda r: r.kv.holds_kv or (r.session is not None and r.session.streaming)
    q = IndexedReqList(ListKind.WAITING, track_predicate=pred)
    ord_r = Req("ord", None, [1, 2], SP(max_new_tokens=4), vocab_size=128)
    sreq = Req("str", None, [1, 2], SP(max_new_tokens=4), vocab_size=128, session=sess)
    move([ord_r], q)
    assert q.tracked_items() == set()
    move([sreq], q)
    assert q.tracked_items() == {sreq}
    move([sreq], IndexedReqList(ListKind.DECODING))
    assert q.tracked_items() == set()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
