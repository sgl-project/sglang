from array import array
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
            memory_budget=NS(remaining_for_preemption=lambda r: 0),
            estimator=NS(admitted_decode=lambda r: 4, running_decode=lambda r: 100),
        )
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


def test_session_controller_open_overlap_and_mamba_strategy_gates():
    from sglang.srt.managers.io_struct import OpenSessionReqInput
    from sglang.srt.runtime_context import publish, reset_context
    from sglang.srt.server_args import ServerArgs
    from sglang.srt.session.session_controller import SessionController

    class _FakeUnifiedCache(UnifiedRadixCache):
        def __init__(self, *, can_resume: bool = True, holds_state: bool = True):
            self.req_to_token_pool = NS(holds_state_slots=holds_state)
            self.token_to_kv_pool_allocator = NS(
                state=NS(can_resume_after_decode=can_resume)
            )

    def _try_open(
        *,
        disable_overlap: bool,
        mamba_strategy: str,
        spec_algo=None,
        disagg: str = "null",
        streaming: bool = True,
    ) -> bool:
        reset_context()
        sa = ServerArgs(
            model_path="dummy",
            disable_overlap_schedule=disable_overlap,
            mamba_radix_cache_strategy=mamba_strategy,
            speculative_algorithm=spec_algo,
            disaggregation_mode=disagg,
        )
        publish(sa, role="scheduler")
        try:
            ctrl = SessionController(
                _FakeUnifiedCache(), attention_eviction_supported=True
            )
            req = OpenSessionReqInput(
                session_id="s-overlap",
                capacity_of_str_len=256,
                streaming=streaming,
                attention_eviction=True,
            )
            return ctrl.open(req).success
        finally:
            reset_context()

    # overlap ON with extra_buffer / extra_buffer_lazy works (with or without DFLASH)
    assert _try_open(disable_overlap=False, mamba_strategy="extra_buffer") is True
    assert _try_open(disable_overlap=False, mamba_strategy="extra_buffer_lazy") is True
    assert (
        _try_open(
            disable_overlap=False,
            mamba_strategy="extra_buffer",
            spec_algo="DFLASH",
        )
        is True
    )
    # no_buffer remains rejected under overlap, allowed with --disable-overlap-schedule
    assert _try_open(disable_overlap=False, mamba_strategy="no_buffer") is False
    assert _try_open(disable_overlap=True, mamba_strategy="no_buffer") is True
    # unsupported spec, disagg, or non-streaming remain rejected
    assert (
        _try_open(
            disable_overlap=False,
            mamba_strategy="extra_buffer",
            spec_algo="EAGLE",
        )
        is False
    )
    assert (
        _try_open(
            disable_overlap=False,
            mamba_strategy="extra_buffer",
            disagg="prefill",
        )
        is False
    )
    assert (
        _try_open(
            disable_overlap=False,
            mamba_strategy="extra_buffer",
            streaming=False,
        )
        is False
    )


def test_eviction_decode_tracking_alternates_ping_pong_and_skips_radix():
    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.mem_cache.decode_tracking import (
        plan_verify_tracking,
        prepare_decode_tracking,
        prepare_verify_tracking,
        settle_decode_tracking,
    )
    from sglang.srt.mem_cache.prefill_checkpoint import prepare_prefill_checkpoints
    from sglang.srt.runtime_context import get_context, publish, reset_context
    from sglang.srt.server_args import ServerArgs

    def _mk_req(rid: str, *, eviction: bool, max_new: int, ignore_eos: bool = False):
        sp = SP(
            max_new_tokens=max_new,
            ignore_eos=ignore_eos,
            stop_token_ids=None if ignore_eos else [99],
            stop_token_ids_only=not ignore_eos,
        )
        r = Req(rid, "", array("q", [1, 2, 3]), sp, vocab_size=128)
        r.kv = ReqKvInfo(
            req_pool_idx=0,
            kv_allocated_len=5,
            kv_committed_len=5,
            mamba_pool_idx=T(10),
            mamba_ping_pong_track_buffer=T([20, 21]),
            mamba_ping_pong_empty=[False, False],
            mamba_next_track_idx=0,
            mamba_last_track_idx=1,
        )
        r.prefix_len = 0
        r.extend_end = 3
        if eviction:
            r.eviction_request = EvictionRequest((1, 2, 3), _pos(0, 3), 0, 0, 0)
        return r

    reset_context()
    publish(
        ServerArgs(
            model_path="dummy",
            disable_overlap_schedule=False,
            mamba_radix_cache_strategy="extra_buffer",
        ),
        role="scheduler",
    )
    try:
        pool = NS(
            req_index_to_mamba_ping_pong_track_buffer_mapping=T([[20, 21], [30, 31]]),
            get_mamba_ping_pong_other_idx=lambda idx: 1 - idx,
        )
        alloc = NS(
            storage=None,
            state=NS(tracks_decode_state=True),
        )
        tree = NS(
            page_size=4,
            supports_mamba=lambda: True,
            window_slots=lambda: (),
            is_session_owned=lambda r: False,
        )
        ev_early = _mk_req("ev-early", eviction=True, max_new=5, ignore_eos=False)
        ev_len_only = _mk_req("ev-len", eviction=True, max_new=5, ignore_eos=True)
        ev_early.kv.req_pool_idx = 0
        ev_len_only.kv.req_pool_idx = 1

        # prefill checkpoints never reserve ping-pong radix depth for eviction reqs
        with (
            get_context().override_server_args(
                mamba_radix_cache_strategy="extra_buffer",
                disable_overlap_schedule=False,
                mamba_track_interval=4,
                _mamba_cache_chunk_size=4,
            ),
            patch.object(torch.Tensor, "pin_memory", lambda tensor: tensor),
        ):
            ckpts = prepare_prefill_checkpoints(
                [ev_early, ev_len_only],
                tree_cache=tree,
                model_config=NS(hf_text_config=NS(mamba_chunk_size=4)),
                pool=pool,
                allocator=alloc,
            )
            assert ckpts is not None and all(row.depth is None for row in ckpts.rows)

            # decode tracking alternates slots by decode_batch_idx & 1 on early-stoppable turns
            batch = ScheduleBatch(reqs=[ev_early, ev_len_only], has_eviction_reqs=True)
            batch.req_to_token_pool = pool
            batch.token_to_kv_pool_allocator = alloc
            batch.tree_cache = tree
            batch.device = "cpu"
            batch.req_pool_indices = T([0, 1], dtype=torch.int64)
            batch.seq_lens_cpu = T([5, 5], dtype=torch.int64)

            ev_early.decode_batch_idx = 1
            ev_len_only.decode_batch_idx = 1
            plan1, meta1 = prepare_decode_tracking(batch)
            assert plan1.boundaries.mask == (True, False)
            assert plan1.positions[0] == 1
            assert meta1.indices[0].item() == 21

            ev_early.decode_batch_idx = 2
            plan2, meta2 = prepare_decode_tracking(batch)
            assert plan2.boundaries.mask == (True, False)
            assert plan2.positions[0] == 0
            assert meta2.indices[0].item() == 20

            # final length-bounded decode step skips snapshot (step k+1 will not run)
            ev_early.decode_batch_idx = 4
            plan4, _ = prepare_decode_tracking(batch)
            assert plan4.boundaries.mask == (False, False)

            # settling an eviction decode row never asserts interval alignment or publishes
            batch.decode_tracking = plan1
            ev_early.output_ids.append(12)
            assert (
                settle_decode_tracking(tree, ev_early, batch, 0, verify=None) is False
            )
            assert ev_early.kv.mamba_last_track_seqlen is None

            # verify tracking always skips eviction requests (-1)
            assert prepare_verify_tracking(batch, max_span=16).positions == (-1, -1)
            assert plan_verify_tracking(batch, 16, 16).positions == (-1, -1)

        # extra_buffer_lazy: an eviction row in the same batch must not freeze a
        # regular row's position before _reserve_boundary_slots rotates it
        ev_lazy = _mk_req("ev-lazy", eviction=True, max_new=8, ignore_eos=False)
        reg_lazy = _mk_req("reg-lazy", eviction=False, max_new=8, ignore_eos=False)
        ev_lazy.kv.req_pool_idx = 0
        reg_lazy.kv.req_pool_idx = 1
        ev_lazy.kv.mamba_ping_pong_track_buffer = T([20, -1])
        ev_lazy.kv.mamba_ping_pong_empty = [False, True]
        ev_lazy.kv.mamba_next_track_idx = 0
        reg_lazy.kv.mamba_ping_pong_track_buffer = T([30, -1])
        reg_lazy.kv.mamba_ping_pong_empty = [False, True]
        reg_lazy.kv.mamba_next_track_idx = 0
        reg_lazy.kv.mamba_last_track_idx = 0
        lazy_mapping = T([[20, -1], [30, -1]])

        def _set_slot(req, idx, val):
            req.kv.mamba_ping_pong_track_buffer[idx] = val
            req.kv.mamba_ping_pong_empty[idx] = val == -1
            lazy_mapping[req.kv.req_pool_idx, idx] = val

        lazy_pool = NS(
            req_index_to_mamba_ping_pong_track_buffer_mapping=lazy_mapping,
            get_mamba_ping_pong_other_idx=lambda idx: 1 - idx,
            set_mamba_ping_pong_slot=_set_slot,
        )
        lazy_storage = NS(
            advance=lambda req, tracking=None: (
                setattr(req.kv, "mamba_next_track_idx", tracking.next_position)
                if tracking is not None and tracking.next_position is not None
                else None
            ),
        )
        lazy_alloc = NS(
            storage=lazy_storage,
            state=NS(tracks_decode_state=True),
        )
        lazy_batch = ScheduleBatch(reqs=[ev_lazy, reg_lazy], has_eviction_reqs=True)
        lazy_batch.req_to_token_pool = lazy_pool
        lazy_batch.token_to_kv_pool_allocator = lazy_alloc
        lazy_batch.tree_cache = tree
        lazy_batch.device = "cpu"
        lazy_batch.req_pool_indices = T([0, 1], dtype=torch.int64)
        # both sit on interval boundary 4; only reg_lazy rotates 0 -> 1
        lazy_batch.seq_lens_cpu = T([4, 4], dtype=torch.int64)
        with (
            get_context().override_server_args(
                mamba_radix_cache_strategy="extra_buffer_lazy",
                disable_overlap_schedule=False,
                mamba_track_interval=4,
                _mamba_cache_chunk_size=4,
            ),
            patch.object(torch.Tensor, "pin_memory", lambda tensor: tensor),
            patch(
                "sglang.srt.mem_cache.decode_tracking._alloc_tracking_slots",
                side_effect=lambda b, cands: [
                    (_set_slot(r, pos, 31) or True) for r, pos in cands
                ],
            ),
        ):
            lazy_plan, lazy_meta = prepare_decode_tracking(lazy_batch)
            assert lazy_plan.boundaries.mask == (False, True)
            assert reg_lazy.kv.mamba_next_track_idx == 1
            assert lazy_plan.positions == (0, 1)
            assert lazy_meta.indices.tolist() == [20, 31]
    finally:
        reset_context()


@pytest.mark.parametrize("keep_turn", [False, True])
@pytest.mark.parametrize("early_step", ["prefill", "decode", "mixed_extra"])
def test_eviction_overlap_early_stop_rollback_and_zero_kv_leak(keep_turn, early_step):
    from sglang.srt.layers.logits_processor import LogitsProcessorOutput
    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.managers.scheduler_components.batch_result_processor import (
        SchedulerBatchResultProcessor,
    )
    from sglang.srt.managers.scheduler_components.request_list import (
        KeyedReqList,
        ListKind,
        move,
    )
    from sglang.srt.managers.utils import GenerationBatchResult
    from sglang.srt.model_executor.forward_mode import ForwardMode
    from sglang.srt.runtime_context import publish, reset_context
    from sglang.srt.server_args import ServerArgs
    from sglang.srt.session.attention_eviction import EvictionRollbackSnapshot
    from sglang.test.scheduler_test_utils import release_only_retirer

    reset_context()
    publish(
        ServerArgs(
            model_path="dummy",
            disable_overlap_schedule=False,
            mamba_radix_cache_strategy="extra_buffer",
        ),
        role="scheduler",
    )
    try:
        copied: list[tuple[list[int], list[int]]] = []
        pool = NS(
            req_to_token=torch.arange(64, dtype=torch.int32).reshape(1, 64),
            holds_state_slots=True,
            enable_mamba_extra_buffer_lazy=False,
            free=lambda r: None,
        )
        alloc = _DummyAlloc(page_size=1)
        alloc.state = NS(
            sub_pool="mamba",
            pool=NS(
                copy_from=lambda src, dst: copied.append((src.tolist(), dst.tolist()))
            ),
            slots=NS(free=lambda s, owned=True: None),
            tracks_decode_state=False,
            can_resume_after_decode=True,
        )
        alloc.state_ids = lambda sub_pool: NS(ids=lambda x: x)
        alloc.storage = None
        freed_ranges: list[tuple[int, int]] = []
        cache = NS(
            page_size=1,
            logical_page_size=1,
            req_to_token_pool=pool,
            token_to_kv_pool_allocator=alloc,
            fences_loads_behind_forward=True,
            supports_mamba=lambda: True,
            supports_swa=lambda: False,
            supports_prefix_sharing=lambda: False,
            window_slots=lambda: (),
            free_kv_row=lambda kv, ranges, rotation_base=None: freed_ranges.extend(
                ranges
            ),
            unlock=lambda lock: None,
            finish=lambda h, o: None,
            on_release=lambda r, checkpointed=False: None,
            checkpoint=lambda r, up_to: None,
            is_session_owned=lambda r: True,
            streaming_session_reusable_prefix_len=lambda sid: 0,
            lease_checkpoint_state_slots=lambda reqs: patch("builtins.id"),
        )
        cache.session = StreamingSession(cache)
        cache.session._storage = lambda: NS(
            park_row=lambda s: None,
            unpark_row=lambda s: None,
            advance=lambda r, tracking=None: None,
            release_row=lambda s: None,
            end_network_transfer=lambda r: None,
        )
        cache.claim_kv_row = cache.session.try_cache_finished_req

        sess = Session(256, "ev-rb", streaming=True, attention_eviction=True)
        stop_tok = 99
        first_tok = 200 if keep_turn else 50
        sp = SP(
            max_new_tokens=10,
            stop_token_ids=[stop_tok],
            stop_token_ids_only=True,
            ignore_eos=False,
        )
        sp.normalize(None)
        ev = sess.eviction_state.prepare(
            [10, 11, 12, 13],
            _pos(0, 4),
            evict_to=0,
            keep_first_token_ids=(
                [stop_tok] if (early_step == "prefill" and keep_turn) else [200]
            ),
            prefill_only=False,
        )
        req = Req(
            "r-rb", "", array("q", [10, 11, 12, 13]), sp, vocab_size=256, session=sess
        )
        req.eviction_request = ev
        req.skip_radix_cache_insert = True
        sess._inflight_req = req

        committed_k = 4 if early_step == "prefill" else 5
        slot_pos = 0 if early_step == "prefill" else 1
        # step k+1 already launched: inflight_steps == 2 and kv allocated/committed +1
        req.kv = ReqKvInfo(
            req_pool_idx=0,
            kv_allocated_len=committed_k + 1,
            kv_committed_len=committed_k + 1,
            mamba_pool_idx=T(10),
            mamba_ping_pong_track_buffer=T([20, 21]),
            mamba_ping_pong_empty=[False, False],
        )
        if early_step != "prefill":
            req.output_ids.append(first_tok)
        req.inflight_steps = 2
        cache.session.take(req)

        running_list = KeyedReqList(ListKind.DECODING)
        move([req], running_list)
        streamed: list[list[str]] = []
        retirer = release_only_retirer(cache)
        metrics = MagicMock()
        metrics.num_generated_tokens = 0
        metrics.forward_ct_decode = 0
        proc = SchedulerBatchResultProcessor(
            model_config=NS(
                think_end_ids=None,
                think_end_lookahead_id=None,
                think_implicit_end_ids=None,
                think_start_ids=None,
                self_opened_think_start_ids=None,
            ),
            is_generation=True,
            tree_cache=cache,
            req_to_token_pool=pool,
            token_to_kv_pool_allocator=alloc,
            tp_worker=NS(),
            spec_worker=None,
            request_retirer=retirer,
            output_streamer=NS(
                stream_output=lambda reqs, *a, **kw: streamed.append(
                    [r.rid for r in reqs]
                )
            ),
            logprob_result_processor=MagicMock(),
            metrics_reporter=metrics,
            metrics_collector=None,
            beam_coordinator=MagicMock(),
            hisparse_coordinator=None,
            uocr_runtime=None,
            decode_offload_manager=None,
            kv_weight_version_tracker=None,
            abort_request=lambda *a, **kw: None,
            still_in_batch=lambda r: r in running_list,
            prefill_launched_reqs=KeyedReqList(ListKind.PREFILL_LAUNCHED),
        )

        # Step k: emits stop token while step k+1 is already in flight
        b_k = ScheduleBatch(reqs=[req], has_eviction_reqs=True)
        b_k.forward_mode = (
            ForwardMode.EXTEND if early_step == "prefill" else ForwardMode.DECODE
        )
        b_k.spec_algorithm = NS(is_none=lambda: True)
        b_k.return_logprob = False
        b_k.return_hidden_states = False
        b_k.prefill_stats = None
        b_k.prefix_lens = [0]
        b_k.extend_lens = [4]
        res_k = GenerationBatchResult(
            logits_output=LogitsProcessorOutput(next_token_logits=T([[0.0]])),
            next_token_ids=T([stop_tok]),
            eviction_rollback_snapshots={
                0: EvictionRollbackSnapshot(
                    slot_pos=slot_pos, committed_len=committed_k
                )
            },
        )
        if early_step == "prefill":
            proc.process_batch_result_prefill(b_k, res_k)
        else:
            proc.process_batch_result_decode(b_k, res_k)
        req.inflight_steps -= 1

        # deferred: not streamed, not released, eviction state not yet committed
        assert req.finished() is True
        assert req.pending_eviction_rollback is not None
        assert streamed == [[]]
        assert sess._inflight_req is req
        assert copied == []
        assert freed_ranges == []

        # Step k+1: extra overlapped step completes -> rollback GDN + trim KV + stream + release
        b_next = ScheduleBatch(reqs=[req], has_eviction_reqs=True)
        b_next.forward_mode = (
            ForwardMode.MIXED if early_step == "mixed_extra" else ForwardMode.DECODE
        )
        b_next.spec_algorithm = NS(is_none=lambda: True)
        b_next.return_logprob = False
        b_next.return_hidden_states = False
        b_next.prefill_stats = None
        b_next.prefix_lens = [committed_k]
        b_next.extend_lens = [1]
        b_next.decoding_reqs = [req] if early_step == "mixed_extra" else None
        res_next = GenerationBatchResult(
            logits_output=LogitsProcessorOutput(next_token_logits=T([[0.0]])),
            next_token_ids=T([77]),  # junk token must be discarded
        )
        if early_step == "mixed_extra":
            proc.process_batch_result_prefill(b_next, res_next)
        else:
            proc.process_batch_result_decode(b_next, res_next)
        req.inflight_steps -= 1

        assert req.pending_eviction_rollback is None
        assert streamed == [[], ["r-rb"]]
        assert sess._inflight_req is None
        assert copied == [([20 + slot_pos], [10])]
        # junk token 77 was never appended
        expected_out = [stop_tok] if early_step == "prefill" else [first_tok, stop_tok]
        assert list(req.output_ids) == expected_out
        if early_step != "mixed_extra":
            # discarded token did not inflate num_generated_tokens
            assert metrics.num_generated_tokens == (0 if early_step == "prefill" else 1)
        # eviction state & KV slot accounting match non-overlap identically (zero leaks)
        es = sess.eviction_state
        slot = cache.session.slots["ev-rb"]
        assert es.physical_tokens == committed_k
        if keep_turn:
            assert es.committed_len == committed_k
            assert slot.kv.kv_allocated_len == committed_k
            assert slot.kv.kv_committed_len == committed_k
            assert freed_ranges == [(committed_k, committed_k + 1)]
        else:
            assert es.committed_len == 0
            assert slot.kv.kv_allocated_len == 0
            assert slot.kv.kv_committed_len == 0
            assert freed_ranges == [(committed_k, committed_k + 1), (0, committed_k)]
    finally:
        reset_context()


@pytest.mark.parametrize("keep_turn", [False, True])
def test_dflash_mixed_tail_finish_without_verify_drops_unconsumed_token(keep_turn):
    """DFlash + mixed chunking can finish a turn at max_new_tokens=2 before its
    first verify (spec_verify_ct == 0) with over-allocated KV headroom; the
    unconsumed last sampled token must not be committed or parked."""
    cache = _FakeCache(page_size=1)
    ss = StreamingSession(cache)
    ss._storage = lambda: NS(park_row=lambda s: None, unpark_row=lambda s: None)

    sess = Session(1024, "ev-dflash-mix", streaming=True, attention_eviction=True)
    ev = sess.eviction_state.prepare(
        [10, 11, 12, 13],
        _pos(0, 4),
        evict_to=0,
        keep_first_token_ids=[42] if keep_turn else [999],
        prefill_only=False,
    )
    # alloc_for_spec_decode over-allocated headroom to 20; GDN consumed prompt(4) + tok0(1) = 5
    kv = ReqKvInfo(
        req_pool_idx=0, kv_allocated_len=20, kv_committed_len=4, mamba_pool_idx=T(0)
    )
    req = Req(
        "r-dmix", "", array("q", [10, 11, 12, 13]), SP(max_new_tokens=2), session=sess
    )
    req.eviction_request, req.kv, req.spec_verify_ct = ev, kv, 0
    req.output_ids = array("q", [42, 43])
    req.finished_len = 2
    req.finished_reason = FINISH_LENGTH(length=2)
    sess._inflight_req = req
    ss.slots["ev-dflash-mix"] = SessionSlot(kv=kv, publishes_prompt=False)

    assert ss.try_cache_finished_req(req) is True
    es = sess.eviction_state
    assert es.physical_tokens == 5
    if keep_turn:
        assert es.committed_len == 5
        assert es.input_ids == (10, 11, 12, 13, 42, 43)
        assert (kv.kv_allocated_len, kv.kv_committed_len) == (5, 5)
        assert cache.freed_ranges == [(6, 20), (5, 6)]
    else:
        assert es.committed_len == 0
        assert (kv.kv_allocated_len, kv.kv_committed_len) == (0, 0)
        assert cache.freed_ranges == [(6, 20), (0, 6)]


def test_eviction_overlap_abort_close_reap_and_dflash_serialization_gates():
    from sglang.srt.managers.io_struct import CloseSessionReqInput
    from sglang.srt.managers.req_types import FINISH_ABORT
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.runtime_context import get_context, publish, reset_context
    from sglang.srt.server_args import ServerArgs
    from sglang.srt.session.session_controller import SessionController
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

    # 1. CloseSession / maybe_reap defers while a text-only streaming turn is still in flight
    released_sessions: list[str] = []
    fake_cache = NS(
        release_radix_session=lambda sid: None,
        release_session=lambda sid: released_sessions.append(sid),
    )
    ctrl = SessionController(fake_cache)
    sess = Session(256, "s-close", streaming=True, attention_eviction=True)
    turn = Req("t0", "", array("q", [1, 2]), SP(max_new_tokens=4), session=sess)
    turn.finished_reason = FINISH_LENGTH(length=1)
    turn.multimodal_inputs = None
    turn.inflight_steps = 1
    sess.turns["t0"] = turn
    ctrl.sessions["s-close"] = sess

    ctrl.close(CloseSessionReqInput(session_id="s-close"))
    assert sess.close_on_finish is True
    assert "s-close" in ctrl.sessions and released_sessions == []

    turn.inflight_steps = 0
    ctrl.maybe_reap(now=10.0, interval=0.0)
    assert "s-close" not in ctrl.sessions and released_sessions == ["s-close"]

    # 2. _reqs_finishing_inflight excludes aborted eviction reqs; DFlash / no-extra-buffer sync gate
    reset_context()
    publish(
        ServerArgs(
            model_path="dummy",
            disable_overlap_schedule=False,
            mamba_radix_cache_strategy="extra_buffer",
        ),
        role="scheduler",
    )
    try:
        ev_req = Req(
            "r-ev",
            "",
            array("q", [1, 2]),
            SP(
                max_new_tokens=8,
                stop_token_ids=[99],
                stop_token_ids_only=True,
                ignore_eos=False,
            ),
            vocab_size=128,
        )
        ev_req.eviction_request = EvictionRequest((1, 2), _pos(0, 2), 0, 0, 0)
        ev_req.inflight_steps = 1
        ev_req.kv = ReqKvInfo(
            req_pool_idx=0,
            mamba_pool_idx=T(1),
            mamba_ping_pong_track_buffer=T([2, 3]),
            mamba_ping_pong_empty=[False, False],
        )

        # non-spec with two eager ping-pong slots overlaps without draining
        sched_nonspec = NS(
            enable_skip_finishing_decode=True,
            spec_algorithm=SpeculativeAlgorithm.NONE,
        )
        assert (
            Scheduler._reqs_finishing_inflight(
                sched_nonspec, NS(reqs=[ev_req], has_eviction_reqs=True)
            )
            == []
        )
        assert (
            Scheduler._eviction_req_needs_sync_before_decode(sched_nonspec, ev_req)
            is False
        )

        # client abort immediately excludes eviction req from next decode step
        ev_req.request_finish(FINISH_ABORT("cancelled"))
        assert Scheduler._reqs_finishing_inflight(
            sched_nonspec, NS(reqs=[ev_req], has_eviction_reqs=True)
        ) == [ev_req]
        ev_req.clear_requested_finish()

        # without ping-pong slots (e.g. --disable-radix-cache), early-stoppable req syncs
        ev_req.kv.mamba_ping_pong_track_buffer = None
        assert (
            Scheduler._eviction_req_needs_sync_before_decode(sched_nonspec, ev_req)
            is True
        )

        # pure length-only eviction req overlaps even without ping-pong slots
        ev_len = Req(
            "r-len",
            "",
            array("q", [1, 2]),
            SP(max_new_tokens=8, ignore_eos=True),
            vocab_size=128,
        )
        ev_len.eviction_request = EvictionRequest((1, 2), _pos(0, 2), 0, 0, 0)
        ev_len.inflight_steps = 1
        assert (
            Scheduler._eviction_req_needs_sync_before_decode(sched_nonspec, ev_len)
            is False
        )

        # DFlash2 always syncs in-flight eviction reqs before their next verify
        sched_dflash = NS(
            enable_skip_finishing_decode=True,
            spec_algorithm=SpeculativeAlgorithm.DFLASH,
        )
        assert (
            Scheduler._eviction_req_needs_sync_before_decode(sched_dflash, ev_len)
            is True
        )

        # _mix_prefill_with_running holds back ONLY dependent eviction rows while
        # letting regular running requests mix into the prefill step
        from sglang.srt.managers.schedule_batch import ScheduleBatch

        sched_dflash.is_mixed_chunk = True
        sched_dflash._reqs_finishing_inflight = lambda b: (
            Scheduler._reqs_finishing_inflight(sched_dflash, b)
        )
        sched_dflash._eviction_req_needs_sync_before_decode = lambda r: (
            Scheduler._eviction_req_needs_sync_before_decode(sched_dflash, r)
        )

        # 2a. all-held running batch: stays unmixed without mutating running_batch
        new_batch_all = NS(
            input_embeds=None, reqs=[NS(is_prefill_only=False)], decoding_reqs="x"
        )
        running_all = ScheduleBatch(reqs=[ev_len], has_eviction_reqs=True)
        running_all.model_config = NS(is_encoder_decoder=False)
        returned_all = Scheduler._mix_prefill_with_running(
            sched_dflash, new_batch=new_batch_all, running_batch=running_all
        )
        assert returned_all is running_all
        assert returned_all.reqs == [ev_len]
        assert new_batch_all.decoding_reqs is None

        # 2b. mixed running batch [reg_req, ev_len]: reg_req mixes, ev_len stays held
        reg_req = Req(
            "r-reg", "", array("q", [3, 4]), SP(max_new_tokens=8), vocab_size=128
        )
        reg_req.inflight_steps = 1
        mixed_seen: list[list[Req]] = []
        new_batch_part = NS(
            input_embeds=None,
            reqs=[NS(is_prefill_only=False)],
            decoding_reqs=None,
            mix_with_running=lambda mb: mixed_seen.append(list(mb.reqs)),
        )

        # use real DFlashDraftInputV2 with overlap future_indices to verify both
        # partitions' relay indices and nxt_kv_lens_cpu after partial hold-back
        from sglang.srt.speculative.dflash_info_v2 import DFlashDraftInputV2

        spec_info = DFlashDraftInputV2(
            topk_p=torch.zeros((2, 1)),
            topk_index=torch.zeros((2, 1), dtype=torch.int64),
            bonus_tokens=T([100, 200]),
            new_seq_lens=T([2, 2]),
            hidden_states=torch.zeros((2, 1)),
            nxt_kv_lens_cpu=T([10, 20], dtype=torch.int32),
            future_indices=T([10, 20]),
        )
        mix_spec_info_seen: list[DFlashDraftInputV2] = []
        mem_selected_seen: list[list[int] | None] = []
        running_part = ScheduleBatch(
            reqs=[reg_req, ev_len],
            has_eviction_reqs=True,
            device="cpu",
            model_config=NS(is_encoder_decoder=False),
            req_pool_indices=T([0, 1]),
            req_pool_indices_cpu=T([0, 1]),
            seq_lens=T([2, 2]),
            seq_lens_cpu=T([2, 2]),
            orig_seq_lens=T([2, 2], dtype=torch.int32),
            spec_info=spec_info,
        )
        running_part.check_decode_mem = lambda selected_indices=None: (
            mem_selected_seen.append(selected_indices) or True
        )
        running_part.prepare_for_decode = lambda: None
        new_batch_part.mix_with_running = lambda mb: (
            mixed_seen.append(list(mb.reqs)),
            mix_spec_info_seen.append(mb.spec_info),
        )
        returned_part = Scheduler._mix_prefill_with_running(
            sched_dflash, new_batch=new_batch_part, running_batch=running_part
        )
        assert mem_selected_seen == [[0]]
        assert mixed_seen == [[reg_req]]
        assert new_batch_part.decoding_reqs == [reg_req]
        assert returned_part.reqs == [ev_len]
        assert returned_part.has_eviction_reqs is True
        assert returned_part.spec_info.future_indices.tolist() == [20]
        assert returned_part.spec_info.nxt_kv_lens_cpu.tolist() == [20]
        assert mix_spec_info_seen[0].future_indices.tolist() == [10]
        assert mix_spec_info_seen[0].nxt_kv_lens_cpu.tolist() == [10]

        # 2c. partial hold when KV cannot fit mix_indices exits before copy/filter
        new_batch_oom = NS(
            input_embeds=None, reqs=[NS(is_prefill_only=False)], decoding_reqs="x"
        )
        oom_selected: list[list[int] | None] = []
        running_oom = ScheduleBatch(
            reqs=[reg_req, ev_len],
            has_eviction_reqs=True,
            device="cpu",
            model_config=NS(is_encoder_decoder=False),
            req_pool_indices=T([0, 1]),
            req_pool_indices_cpu=T([0, 1]),
            seq_lens=T([2, 2]),
            seq_lens_cpu=T([2, 2]),
            orig_seq_lens=T([2, 2], dtype=torch.int32),
            spec_info=DFlashDraftInputV2(
                topk_p=torch.zeros((2, 1)),
                topk_index=torch.zeros((2, 1), dtype=torch.int64),
                bonus_tokens=T([100, 200]),
                new_seq_lens=T([2, 2]),
                hidden_states=torch.zeros((2, 1)),
                future_indices=T([10, 20]),
            ),
        )
        running_oom.check_decode_mem = lambda selected_indices=None: (
            oom_selected.append(selected_indices) and False
        )
        returned_oom = Scheduler._mix_prefill_with_running(
            sched_dflash, new_batch=new_batch_oom, running_batch=running_oom
        )
        assert oom_selected == [[0]]
        assert returned_oom is running_oom
        assert returned_oom.reqs == [reg_req, ev_len]
        assert returned_oom.spec_info.future_indices.tolist() == [10, 20]
        assert new_batch_oom.decoding_reqs is None

        # 3. Same-session vs multi-session serialization check:
        # same session drains pending inflight_steps; a different session does not.
        from sglang.srt.managers.io_struct import (
            SessionParams,
            TokenizedGenerateReqInput,
        )
        from sglang.srt.managers.scheduler_components.inflight_steps import (
            InflightStep,
            InflightSteps,
        )

        sess_a = Session(256, "sess-a", streaming=True, attention_eviction=True)
        sess_b = Session(256, "sess-b", streaming=True, attention_eviction=True)
        req_a1 = Req("a1", "", array("q", [1, 2]), SP(max_new_tokens=2), session=sess_a)
        req_a1.eviction_request = sess_a.eviction_state.prepare(
            [1, 2], _pos(0, 2), evict_to=0, prefill_only=False
        )
        req_a1.inflight_steps = 1
        sess_a._inflight_req = req_a1

        drained: list[str] = []
        inflight = InflightSteps()
        inflight.push(InflightStep(batch=NS(reqs=[req_a1]), result=NS()))

        def _drain():
            drained.append("drained")
            inflight.popleft()
            req_a1.inflight_steps = 0
            sess_a.eviction_state.finish(
                req_a1.eviction_request,
                input_ids=[1, 2],
                output_ids=[3, 4],
                consumed_len=3,
            )
            req_a1.finished_reason = FINISH_LENGTH(length=2)
            sess_a.finish_req(req_a1)

        ctrl2 = SessionController(fake_cache)
        ctrl2.sessions["sess-a"] = sess_a
        ctrl2.sessions["sess-b"] = sess_b

        def _make_recv(sid: str, rid: str):
            return TokenizedGenerateReqInput(
                rid=rid,
                input_text="",
                input_ids=array("q", [5, 6]),
                mm_inputs=None,
                input_embeds=None,
                token_type_ids=None,
                sampling_params=SP(max_new_tokens=2),
                return_logprob=False,
                logprob_start_len=-1,
                top_logprobs_num=0,
                token_ids_logprob=None,
                stream=False,
                session_params=SessionParams(
                    id=sid, evict_attention_to=0, mrope_positions=_pos(0, 2)
                ),
            )

        drain_sched = NS(
            inflight_steps=inflight,
            _drain_overlap_results=_drain,
        )

        # Different session B arrives while session A is in flight -> NO drain!
        recv_b = _make_recv("sess-b", "b1")
        assert Scheduler._drain_if_same_session_inflight(drain_sched, sess_b) is False
        req_b1 = sess_b.create_req(recv_b, None, 128, set())
        assert req_b1.finished_reason is None and drained == []

        # Same session A turn 2 arrives while turn 1 is in flight -> drains first, then succeeds!
        recv_a2 = _make_recv("sess-a", "a2")
        assert Scheduler._drain_if_same_session_inflight(drain_sched, sess_a) is True
        req_a2 = sess_a.create_req(recv_a2, None, 128, set())
        assert drained == ["drained"]
        assert req_a2.finished_reason is None
        assert req_a2.eviction_request.physical_start == 3
        assert req_a2.eviction_request.previous_committed_len == 0

        # 4. _try_update_running_batch skips eviction drain on ordinary batches (O(1))
        # and reuses finishing_reqs filtering before draining dependent eviction rows
        inflight2 = InflightSteps()
        inflight2.push(InflightStep(batch=NS(reqs=[ev_len]), result=NS()))
        drained2: list[str] = []
        dflash_drain_sched = NS(
            enable_skip_finishing_decode=True,
            spec_algorithm=SpeculativeAlgorithm.DFLASH,
            inflight_steps=inflight2,
            uocr_runtime=None,
            forward_ct=0,
            _drain_overlap_results=lambda: drained2.append("drained"),
            _finish_running_batch=lambda batch, initial_bs: batch,
        )
        dflash_drain_sched._reqs_finishing_inflight = lambda b: (
            Scheduler._reqs_finishing_inflight(dflash_drain_sched, b)
        )
        dflash_drain_sched._eviction_req_needs_sync_before_decode = lambda r: (
            Scheduler._eviction_req_needs_sync_before_decode(dflash_drain_sched, r)
        )
        dflash_drain_sched._drain_for_eviction_decode_if_needed = lambda b: (
            Scheduler._drain_for_eviction_decode_if_needed(dflash_drain_sched, b)
        )
        # ordinary batch (has_eviction_reqs=False) -> _try_update_running_batch skips drain in O(1)
        ord_batch = ScheduleBatch(reqs=[reg_req], has_eviction_reqs=False)
        ord_batch.model_config = NS(is_encoder_decoder=False)
        ord_batch.check_decode_mem = lambda: True
        assert (
            Scheduler._try_update_running_batch(dflash_drain_sched, ord_batch)
            is ord_batch
        )
        assert drained2 == []

        # eviction batch with non-finishing DFlash req -> drains via _try_update_running_batch
        ev_batch = ScheduleBatch(reqs=[ev_len], has_eviction_reqs=True)
        ev_batch.model_config = NS(is_encoder_decoder=False)
        ev_batch.check_decode_mem = lambda: True
        Scheduler._try_update_running_batch(dflash_drain_sched, ev_batch)
        assert drained2 == ["drained"]

        # drain with a finishing row when KV stays full clears finishing_reqs so
        # remaining rows enter DecodePressure instead of skipping decode
        from sglang.srt.managers.schedule_batch import DecodePressure

        fin_req = Req(
            "r-fin",
            "",
            array("q", [1, 2]),
            SP(max_new_tokens=0, ignore_eos=True),
            vocab_size=128,
        )
        fin_req.inflight_steps = 1
        pressure_batch = ScheduleBatch(
            reqs=[fin_req, ev_len],
            has_eviction_reqs=True,
            device="cpu",
            model_config=NS(is_encoder_decoder=False),
            req_pool_indices=T([0, 1]),
            req_pool_indices_cpu=T([0, 1]),
            seq_lens=T([2, 2]),
            seq_lens_cpu=T([2, 2]),
            orig_seq_lens=T([2, 2], dtype=torch.int32),
        )
        pressure_batch.check_decode_mem = lambda: False
        pressure_res = Scheduler._try_update_running_batch(
            dflash_drain_sched, pressure_batch
        )
        assert isinstance(pressure_res, DecodePressure)
        assert pressure_res.kv_full is True
        assert pressure_batch.reqs == [ev_len]
        assert drained2 == ["drained", "drained"]

        # prefill-only (max_new_tokens=0) eviction req is filtered as finishing first -> no drain
        ev_pf0 = Req(
            "r-pf0",
            "",
            array("q", [1, 2]),
            SP(max_new_tokens=0, ignore_eos=True),
            vocab_size=128,
        )
        ev_pf0.eviction_request = EvictionRequest((1, 2), _pos(0, 2), 0, 0, 0)
        ev_pf0.inflight_steps = 1
        pf0_batch = ScheduleBatch(reqs=[ev_pf0], has_eviction_reqs=True)
        pf0_batch.model_config = NS(is_encoder_decoder=False)
        Scheduler._try_update_running_batch(dflash_drain_sched, pf0_batch)
        assert pf0_batch.is_empty()
        assert drained2 == ["drained", "drained"]

        # 5. ScheduleBatch.init_new gates has_eviction_reqs scan on enable_streaming_session
        mc = NS(token_id_vocab_size=128)
        b_off = ScheduleBatch.init_new(
            [ev_len],
            None,
            None,
            None,
            mc,
            SpeculativeAlgorithm.NONE,
            device="cpu",
        )
        assert b_off.has_eviction_reqs is False
        with get_context().override_server_args(enable_streaming_session=True):
            b_on = ScheduleBatch.init_new(
                [ev_len],
                None,
                None,
                None,
                mc,
                SpeculativeAlgorithm.NONE,
                device="cpu",
            )
            assert b_on.has_eviction_reqs is True
    finally:
        reset_context()

    # empty ScheduleBatch.init_new short-circuits before reading runtime_context
    b_empty = ScheduleBatch.init_new(
        [],
        None,
        None,
        None,
        NS(token_id_vocab_size=128),
        SpeculativeAlgorithm.NONE,
        device="cpu",
    )
    assert b_empty.has_eviction_reqs is False


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
