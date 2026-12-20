from array import array
from types import SimpleNamespace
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
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.session.attention_eviction import (
    AttentionEvictionState,
    EvictionRequest,
)
from sglang.srt.session.session_controller import Session
from sglang.srt.session.streaming_session import SessionSlot, StreamingSession
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _make_positions(start: int, length: int) -> list[list[int]]:
    axis = list(range(start, start + length))
    return [axis, axis, axis]


def _make_mm_item(start: int, end: int) -> MultimodalDataItem:
    return MultimodalDataItem(
        feature=torch.ones(end - start + 1, 4),
        modality="image",
        offsets=[(start, end)],
    )


class _DummyAllocator(BaseTokenToKVPoolAllocator):
    def __init__(self, page_size: int = 1):
        super().__init__(256, page_size, torch.bfloat16, "cpu", None, False)
        self.freed: list[torch.Tensor] = []

    def clear(self):
        self.freed.clear()

    def alloc(self, need_size: int):
        return torch.arange(need_size, dtype=torch.int64)

    def free(self, free_index: torch.Tensor):
        self.freed.append(free_index.clone())


class _FakeCache:
    def __init__(self, page_size: int = 1):
        self.page_size = page_size
        self.req_to_token_pool = SimpleNamespace(
            req_to_token=torch.arange(256, dtype=torch.int64).unsqueeze(0).repeat(4, 1),
            holds_state_slots=True,
        )
        self.token_to_kv_pool_allocator = _DummyAllocator(page_size=page_size)
        self.freed_ranges: list[tuple[int, int]] = []
        self.unlocked = []

    def free_kv_row(self, kv: ReqKvInfo, ranges: list[tuple[int, int]]):
        self.freed_ranges.extend(ranges)

    def unlock(self, lock):
        self.unlocked.append(lock)

    def supports_mamba(self) -> bool:
        return True


def test_eviction_state_deferred_keep_and_evict():
    state = AttentionEvictionState()
    # turn 1: transient observation -> action token 99 not in keep_ids -> evict to 0
    req1 = state.prepare(
        [10, 11, 12, 13],
        _make_positions(0, 4),
        evict_to=0,
        keep_first_token_ids=[200, 201],
        prefill_only=False,
    )
    assert (req1.previous_committed_len, req1.physical_start) == (0, 0)
    assert state.finish(
        req1, input_ids=req1.input_ids, output_ids=[99, 98, 97], consumed_len=6
    ) == (0, True)
    assert (state.committed_len, state.physical_tokens, state.input_ids) == (0, 6, ())

    # turn 2: gapped positions; first token 200 IS in keep_ids -> keep full turn
    req2 = state.prepare(
        [20, 21, 22],
        [[10, 11, 12], [10, 11, 13], [10, 12, 13]],
        evict_to=0,
        keep_first_token_ids=[200, 201],
        prefill_only=False,
    )
    assert (req2.previous_committed_len, req2.physical_start) == (0, 6)
    assert req2.position_slice(0, 5) == [
        [10, 11, 12, 14, 15],
        [10, 11, 13, 14, 15],
        [10, 12, 13, 14, 15],
    ]
    assert state.finish(
        req2, input_ids=req2.input_ids, output_ids=[200, 205], consumed_len=4
    ) == (4, False)
    assert (state.committed_len, state.physical_tokens, state.input_ids) == (
        4,
        10,
        (20, 21, 22, 200, 205),
    )

    # turn 3: prefill-only flush evicting back to 4 (the kept turn)
    req3 = state.prepare(
        [30, 31], _make_positions(20, 2), evict_to=4, prefill_only=True
    )
    assert (req3.previous_committed_len, req3.physical_start) == (4, 10)
    assert state.finish(
        req3, input_ids=req3.input_ids, output_ids=[], consumed_len=len(req3.input_ids)
    ) == (4, True)
    assert (state.committed_len, state.physical_tokens) == (
        4,
        10 + (len(req3.input_ids) - 4),
    )


def test_eviction_state_validation_and_abort_poison():
    state = AttentionEvictionState()
    with pytest.raises(ValueError, match="evict_attention_to"):
        state.prepare(
            [1, 2],
            _make_positions(0, 2),
            evict_to=None,
            keep_first_token_ids=[5],
            prefill_only=False,
        )
    req = state.prepare([1, 2, 3], _make_positions(0, 3), evict_to=2, prefill_only=True)
    with pytest.raises(ValueError, match="split"):
        req.validate_input([1, 2, 3], MultimodalInputs(mm_items=[_make_mm_item(1, 2)]))
    state.abort(req, consumed=False)
    assert not state.failed
    req2 = state.prepare(
        [1, 2, 3], _make_positions(0, 3), evict_to=0, prefill_only=True
    )
    state.abort(req2, consumed=True)
    assert state.failed
    with pytest.raises(ValueError, match="failed"):
        state.prepare([4], _make_positions(5, 1), evict_to=None, prefill_only=False)


def test_explicit_mrope_extend_decode_and_spec_verify():
    ev_req = EvictionRequest(
        input_ids=(1, 2, 3, 4),
        positions=((10, 11, 12, 13), (10, 11, 15, 16), (10, 12, 15, 16)),
        previous_committed_len=0,
        physical_start=8,
        evict_to=0,
    )
    req_ev = SimpleNamespace(eviction_request=ev_req, session=None)
    req_plain = SimpleNamespace(eviction_request=None, session=None)

    # extend: uses explicit gapped positions even when mm_input is None
    batch_ext = SimpleNamespace(
        reqs=[req_ev, req_plain],
        multimodal_inputs=[None, None],
        extend_lens=[4, 2],
        prefix_lens=[0, 0],
        dllm_config=None,
    )
    fake_exec = SimpleNamespace(deterministic=SimpleNamespace(rl_on_policy_target=None))
    with patch(
        "sglang.srt.model_executor.forward_batch_info.get_exec",
        return_value=fake_exec,
    ):
        ext_pos = ForwardBatch.extend_mrope_positions_cpu(
            batch_ext, torch.tensor([4, 2], dtype=torch.int64)
        )
    assert ext_pos[:, :4].tolist() == [
        [10, 11, 12, 13],
        [10, 11, 15, 16],
        [10, 12, 15, 16],
    ]
    assert ext_pos[:, 4:].tolist() == [[0, 1], [0, 1], [0, 1]]

    # target verify: handles None mrope_position_delta and overrides eviction rows
    mm_no_delta = SimpleNamespace(mrope_position_delta=None)
    mm_delta = SimpleNamespace(
        mrope_position_delta=torch.tensor([[3]], dtype=torch.int64)
    )
    spec_pos = compute_spec_mrope_positions(
        torch.tensor([4, 5, 6, 2, 3, 4], dtype=torch.int64),
        [mm_no_delta, mm_delta],
        batch_size=2,
        device=torch.device("cpu"),
    )
    assert spec_pos[:, :3].tolist() == [[4, 5, 6], [4, 5, 6], [4, 5, 6]]
    assert spec_pos[:, 3:].tolist() == [[5, 6, 7], [5, 6, 7], [5, 6, 7]]

    fb = ForwardBatch(
        forward_mode=ForwardMode.TARGET_VERIFY,
        batch_size=2,
        input_ids=torch.zeros(6, dtype=torch.int64),
        req_pool_indices=torch.tensor([0, 1], dtype=torch.int64),
        seq_lens=torch.tensor([4, 2], dtype=torch.int32),
        out_cache_loc=torch.zeros(6, dtype=torch.int64),
        seq_lens_sum=6,
    )
    fb.compute_spec_mrope_positions(
        SimpleNamespace(device=torch.device("cpu")),
        SimpleNamespace(
            reqs=[req_ev, req_plain], multimodal_inputs=[mm_no_delta, mm_delta]
        ),
        seq_positions=torch.tensor([[4, 5, 6], [2, 3, 4]], dtype=torch.int64),
    )
    # ev_req._next_position == 17, so indices 4,5,6 map to 17,18,19
    assert fb.mrope_positions[:, :3].tolist() == [
        [17, 18, 19],
        [17, 18, 19],
        [17, 18, 19],
    ]
    assert fb.mrope_positions[:, 3:].tolist() == [[5, 6, 7], [5, 6, 7], [5, 6, 7]]


def test_streaming_session_eviction_trim_media_and_dflash_bonus():
    cache = _FakeCache(page_size=1)
    ss = StreamingSession(cache)
    ss._storage = lambda: SimpleNamespace(
        park_row=lambda slot: None, unpark_row=lambda slot: None
    )

    session = Session(
        capacity_of_str_len=1024,
        session_id="ev1",
        streaming=True,
        attention_eviction=True,
    )
    ev_req = session.eviction_state.prepare(
        [10, 11, 12, 13],
        _make_positions(0, 4),
        evict_to=0,
        keep_first_token_ids=[999],
        prefill_only=False,
    )
    kv = ReqKvInfo()
    kv.req_pool_idx = 0
    kv.kv_allocated_len = 6
    kv.kv_committed_len = 6
    kv.mamba_pool_idx = torch.tensor(0, dtype=torch.int64)
    kv.mamba_needs_clear = False

    mm_item = _make_mm_item(0, 2)
    req = SimpleNamespace(
        rid="r1",
        session=session,
        eviction_request=ev_req,
        origin_input_ids=array("q", [10, 11, 12, 13]),
        origin_input_ids_unpadded=array("q", [10, 11, 12, 13]),
        full_untruncated_fill_ids=array("q", [10, 11, 12, 13]),
        output_ids=[42, 43],
        finished_len=2,
        finished_reason=FINISH_LENGTH(length=2),
        spec_verify_ct=1,  # DFlash verified turn: bonus token is unconsumed -> commit target - 1
        kv=kv,
        lock=None,
        last_node=None,
        swa_branching_seqlen=None,
        multimodal_inputs=MultimodalInputs(mm_items=[mm_item]),
        mm_token_counts_ready=True,
        sampling_params=SamplingParams(max_new_tokens=2),
        extra_key=None,
        cache_salt=None,
        media_prefix_enabled=False,
        mm_prefix_key=None,
        detach_kv=lambda: None,
        release_mm_inputs_on_abort=MagicMock(),
    )
    session._inflight = True
    session._inflight_req = req
    ss.slots["ev1"] = SessionSlot(kv=kv, publishes_prompt=False)

    with patch.object(MultimodalDataItem, "release_transport_proxies") as mock_release:
        assert ss.try_cache_finished_req(req) is True
        mock_release.assert_called_once()
    assert (
        session.eviction_state.committed_len,
        session.eviction_state.physical_tokens,
    ) == (0, 5)
    assert (kv.kv_allocated_len, kv.kv_committed_len) == (0, 0)
    assert (
        mm_item.feature is None
        and req.multimodal_inputs is None
        and req.mm_token_counts_ready is False
    )
    pool = ReqToTokenPool(size=2, row_width=16, device="cpu", enable_memory_saver=False)
    assert pool.alloc([SimpleNamespace(kv=kv)]) == [0]


def test_session_abort_identity_guard_and_match_tree_bypass():
    session = Session(256, "s1", streaming=True, attention_eviction=True)
    req_a = SimpleNamespace(
        eviction_request=session.eviction_state.prepare(
            [1, 2], _make_positions(0, 2), evict_to=None, prefill_only=False
        ),
        kv=ReqKvInfo(),
    )
    session._inflight, session._inflight_req = True, req_a
    session.abort_req(SimpleNamespace(eviction_request=None, kv=ReqKvInfo()))
    assert session._inflight is True and session._inflight_req is req_a
    session.abort_req(req_a)
    assert session._inflight is False and session.eviction_state.failed is False

    empty = object()
    fake_self = SimpleNamespace(
        disable=False,
        tree_core=SimpleNamespace(
            empty_match_result=empty,
            match_prefix=MagicMock(side_effect=AssertionError("must not match tree")),
        ),
    )
    assert (
        UnifiedRadixCache._match_tree(
            fake_self,
            MatchPrefixParams(
                key=array("q", [1, 2]), req=SimpleNamespace(eviction_request=object())
            ),
        )
        is empty
    )


def test_stop_token_ids_only_finish_and_penalties():
    with pytest.raises(ValueError, match="stop_token_ids_only"):
        SamplingParams(stop_token_ids_only=True)
    with pytest.raises(ValueError, match="stop_token_ids_only"):
        SamplingParams(stop_token_ids=[99], ignore_eos=True, stop_token_ids_only=True)
    req = Req(
        "stop-only",
        None,
        [10, 11],
        SamplingParams(
            max_new_tokens=16, stop_token_ids=[99], stop_token_ids_only=True
        ),
        vocab_size=128,
        eos_token_ids={2, 4},
    )
    req.tokenizer = SimpleNamespace(eos_token_id=2, additional_stop_token_ids={3})
    cached_ids = req.get_stop_token_ids()
    assert cached_ids == frozenset({99})
    assert req.get_stop_token_ids() is cached_ids
    assert _stop_token_ids(req, vocab_size=128) == [99]
    from sglang.srt.beam_search.coordinator import BeamCoordinator

    assert BeamCoordinator._collect_stop_token_ids(
        req, req.sampling_params, vocab_size=128
    ) == [99]
    req.output_ids.extend([2, 3, 4])
    assert (
        req._check_token_based_finish([2, 3, 4]) is False
        and req.finished_reason is None
    )
    req.output_ids.append(99)
    assert req._check_token_based_finish([99]) is True
    assert (
        isinstance(req.finished_reason, FINISH_MATCHED_TOKEN)
        and req.finished_reason.matched == 99
        and req.finished_len == 4
    )
    # cache invalidates when sampling_params changes
    req.sampling_params = SamplingParams(max_new_tokens=16, stop_token_ids=[88])
    assert req.get_stop_token_ids() == frozenset({2, 3, 4, 88})


def test_dflash_eviction_verify_accept_clamps_at_max_tokens_and_stop():
    from sglang.srt.sampling.verify_accept import BlockAccept
    from sglang.srt.speculative.dflash_worker_v2 import DFlashWorkerV2

    vocab_map = {10: "ab", 11: "cd", 12: "ef", 13: "gh", 21: "xy", 99: "<STOP>"}
    fake_tok = SimpleNamespace(
        eos_token_id=2,
        additional_stop_token_ids=set(),
        encode=lambda s, add_special_tokens=False: list(s.encode("utf-8")),
        decode=lambda ids: "".join(vocab_map.get(int(t), "?") for t in ids),
    )

    def _mk(rid, sp, is_evict=True, prev_tok=10):
        r = Req(rid, None, [1, 2, 3], sp, vocab_size=128)
        r.tokenizer = fake_tok
        r.output_ids.append(prev_tok)  # keep real array('q') type
        if is_evict:
            r.eviction_request = object()
        return r

    sp_boundary = SamplingParams(max_new_tokens=32, stop=["bc"])
    sp_boundary.normalize(fake_tok)
    sp_regex = SamplingParams(max_new_tokens=32, stop_regex=["b[c]d"])
    sp_regex.normalize(fake_tok)

    reqs = [
        _mk("evict-len", SamplingParams(max_new_tokens=5)),
        _mk(
            "evict-stop",
            SamplingParams(
                max_new_tokens=32, stop_token_ids=[99], stop_token_ids_only=True
            ),
        ),
        _mk("evict-str-boundary", sp_boundary),
        _mk("evict-regex-boundary", sp_regex),
        _mk("plain", SamplingParams(max_new_tokens=5), is_evict=False),
    ]
    prefix_lens = torch.tensor([100, 200, 300, 400, 500], dtype=torch.int64)
    tokens = torch.tensor(
        [
            [11, 12, 13, 14, 15, 16, 17, 18],
            [21, 99, 23, 24, 25, 26, 27, 28],
            [11, 12, 13, 14, 15, 16, 17, 18],
            [11, 12, 13, 14, 15, 16, 17, 18],
            [31, 32, 33, 34, 35, 36, 37, 38],
        ],
        dtype=torch.int64,
    )
    lens = torch.tensor([8, 6, 2, 2, 7], dtype=torch.int32)
    accept = BlockAccept(
        num_correct_drafts=lens - 1,
        bonus_tokens=torch.tensor([18, 26, 12, 12, 37], dtype=torch.int64),
        accept_lens=lens,
        tokens=tokens,
        new_seq_lens=prefix_lens + lens.to(torch.int64),
    )
    worker = SimpleNamespace(
        _streaming_session_enabled=True,
        _eviction_clamped_accept_len=DFlashWorkerV2._eviction_clamped_accept_len,
    )
    clamped = DFlashWorkerV2._clamp_eviction_verify_accept(
        worker,
        batch=SimpleNamespace(reqs=reqs),
        accept=accept,
        prefix_lens=prefix_lens,
    )
    assert clamped.accept_lens.tolist() == [4, 2, 1, 1, 7]
    assert clamped.bonus_tokens.tolist() == [14, 99, 11, 11, 37]
    assert clamped.new_seq_lens.tolist() == [104, 202, 301, 401, 507]
    assert clamped.num_correct_drafts.tolist() == [7, 5, 1, 1, 6]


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
    from sglang.srt.managers.scheduler_components.request_list import (
        IndexedReqList,
        ListKind,
        move,
    )
    from sglang.srt.managers.scheduler_components.request_retirer import RequestRetirer
    from sglang.srt.session.session_controller import SessionController

    # 1. RoPE position upper bound checks prompt + max_new_tokens + verify margin
    ev = EvictionRequest(
        input_ids=(1, 2),
        positions=((100, 101), (100, 101), (100, 101)),
        previous_committed_len=0,
        physical_start=0,
        evict_to=0,
    )
    ev.validate_positions(
        max_position_embeddings=128, max_new_tokens=10, spec_verify_margin=15
    )
    with pytest.raises(ValueError, match="exceeding RoPE limit"):
        ev.validate_positions(
            max_position_embeddings=128, max_new_tokens=12, spec_verify_margin=15
        )
    ev.validate_positions(
        max_position_embeddings=102, max_new_tokens=0, spec_verify_margin=15
    )

    # 2. Backend support flag: GDN only, not generic Mamba/KDA
    assert GDNAttnBackend.supports_retained_recurrent_state is True
    assert MambaAttnBackendBase.supports_retained_recurrent_state is False

    from sglang.srt.managers.scheduler_components.prefill_admission import PrefillAdder
    from sglang.srt.managers.utils import validate_input_length
    from sglang.test.test_utils import published_topology

    # 3. SessionController.open refuses unsupported backend/non-MRoPE models
    ctrl_bad = SessionController(_FakeCache(), attention_eviction_supported=False)
    with published_topology():
        res_bad = ctrl_bad.open(
            OpenSessionReqInput(
                session_id="bad",
                capacity_of_str_len=128,
                streaming=True,
                attention_eviction=True,
            )
        )
    assert res_bad.success is False

    # 4. Eviction request sets skip_radix_cache_insert=True from creation and rejects auto-truncate
    session = Session(256, "ev-skip", streaming=True, attention_eviction=True)
    tok_req = TokenizedGenerateReqInput(
        rid="r-ev",
        input_text="",
        input_ids=array("q", [1, 2]),
        mm_inputs=None,
        input_embeds=None,
        token_type_ids=None,
        sampling_params=SamplingParams(max_new_tokens=4),
        return_logprob=False,
        logprob_start_len=-1,
        top_logprobs_num=0,
        token_ids_logprob=None,
        stream=False,
        session_params=SessionParams(
            id="ev-skip", evict_attention_to=0, mrope_positions=_make_positions(0, 2)
        ),
    )
    built = session.create_req(
        tok_req, tokenizer=None, vocab_size=128, eos_token_ids=set()
    )
    assert built.eviction_request is not None
    assert built.skip_radix_cache_insert is True
    err = validate_input_length(built, 1, False, is_multimodal=False)
    assert err is not None and len(built.origin_input_ids) == 2

    # 4b. Priority preemption skips non-resumable eviction victims
    with published_topology():
        fake_adder = SimpleNamespace(
            chunked_req_waits=False,
            running_batch=SimpleNamespace(reqs=[built]),
            preempt_list=[],
            rem_total_tokens=0,
            priority_scheduling_preemption_threshold=0,
            _request_slot_reserve_for_req=lambda r: 0,
            _get_running_request_total_token_offset=lambda r: 100,
        )
        built.priority = 100
        high_prio = Req(
            "hi", None, [1, 2], SamplingParams(max_new_tokens=4), vocab_size=128
        )
        high_prio.priority = 1
        assert PrefillAdder.preempt_to_schedule(fake_adder, high_prio, None) is False

    # 5. RequestRetirer.retract preserves pending req.to_finish abort reason on OOM
    pending = FINISH_ABORT("OOM abort", status_code=HTTPStatus.INTERNAL_SERVER_ERROR)
    built.request_finish(pending)
    retirer = RequestRetirer(
        tree_cache=SimpleNamespace(
            req_to_token_pool=None, token_to_kv_pool_allocator=None
        ),
        sampling_params_pool=SimpleNamespace(release=lambda r: None),
        beam_coordinator=SimpleNamespace(retire_group=lambda r: None),
        hisparse_coordinator=None,
        uocr_runtime=None,
        stream_output=lambda *a, **k: None,
        send_abort_output=lambda *a, **k: None,
    )
    with (
        published_topology(),
        patch(
            "sglang.srt.managers.scheduler_components.request_retirer.evict_from_tree_cache"
        ),
    ):
        resumable = retirer.retract(built, evict_for_req_count=1, offload_kv=False)
    assert resumable is False
    assert built.to_finish is pending
    assert built.to_finish.status_code == HTTPStatus.INTERNAL_SERVER_ERROR
    assert built.finished_reason is pending

    # 6. IndexedReqList O(1) held-row tracking keeps ordinary waiting requests untracked
    q = IndexedReqList(
        ListKind.WAITING,
        track_predicate=lambda r: (
            r.kv.holds_kv or (r.session is not None and r.session.streaming)
        ),
    )
    ordinary = Req(
        "ord", None, [1, 2], SamplingParams(max_new_tokens=4), vocab_size=128
    )
    streaming_req = Req(
        "str",
        None,
        [1, 2],
        SamplingParams(max_new_tokens=4),
        vocab_size=128,
        session=session,
    )
    move([ordinary], q)
    assert q.tracked_items() == set()
    move([streaming_req], q)
    assert q.tracked_items() == {streaming_req}
    decoding = IndexedReqList(ListKind.DECODING)
    move([streaming_req], decoding)
    assert q.tracked_items() == set()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
