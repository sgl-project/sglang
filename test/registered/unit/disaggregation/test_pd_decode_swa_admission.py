from __future__ import annotations

import sys
from contextlib import ExitStack
from types import SimpleNamespace as NS
from unittest.mock import patch

import pytest
import torch

from sglang.srt.disaggregation.decode import (
    CLIP_MAX_NEW_TOKEN,
    DecodePreallocQueue,
    _ReceiveScan,
)
from sglang.srt.managers.req import ReqKvInfo
from sglang.srt.mem_cache.allocation_sizing import (
    decode_alloc_targets,
    get_req_to_token_row_width,
    get_spec_decode_headroom,
)
from sglang.srt.mem_cache.allocator.base import BaseTokenToKVPoolAllocator
from sglang.srt.mem_cache.decode_prealloc import DecodePreallocator, ReceiveStatus
from sglang.srt.mem_cache.kv.advance import retire_window_rows
from sglang.srt.mem_cache.kv.alloc.demand import (
    decode_window_cap,
    decode_window_peak_tokens,
    window_retirement,
)
from sglang.srt.mem_cache.kv.sizing import (
    DEFAULT_REQ_TO_TOKEN_BUDGET_BYTES,
    estimate_default_max_running_requests,
)
from sglang.srt.mem_cache.kv.storage import window_tail_len
from sglang.srt.model_executor.pool_configurator import compute_swa_request_cap
from sglang.srt.runtime_context import get_context
from sglang.srt.utils.common import ceil_align
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")
_NOP = lambda *_, **__: None


class _StubAlloc(BaseTokenToKVPoolAllocator):
    state, request_allocators, page_size, size = None, (), 64, 200_000
    alloc = free = clear = _NOP
    window_pool_names = lambda s: ("swa",)
    sub_pool_roles = lambda s: ("full", ("swa",), None)
    full_available_size = owner_available_size = available_size = lambda s: s._full
    window_available_size = lambda s, _n: s._win
    window_capacity_and_available = lambda s, _n: (s.size_swa, s._win)

    def __init__(self, win_cap: int):
        self._full, self.size_swa, self._win = 200_000, win_cap, win_cap

    def adjust(self, full_delta: int, swa_delta: int) -> None:
        self._full, self._win = self._full + full_delta, self._win + swa_delta


class _Q(DecodePreallocQueue):
    def __init__(self):
        pass


def _req(rid: str, prompt: int = 200, alloc: int = 0, prot: int = 0, evict: int = 0):
    kv, out = ReqKvInfo(), [2] * max(0, alloc - prompt)
    kv.kv_allocated_len, kv.cache_protected_len = alloc, prot
    if evict:
        kv.set_evicted_seqlen("swa", evict)
    sp = NS(max_new_tokens=32768)
    r = NS(rid=rid, origin_input_ids=[1] * prompt, kv=kv, output_ids=out)
    r.sampling_params, r.is_retracted, r.lock = sp, False, None
    r.finished_reason, r.return_logprob, r.finish_outside_step = None, False, _NOP
    return r


def _queue(win_cap=4736, window=128, reserved=512, running=(), ev=0, ckpt=0, rep=0):
    alloc = _StubAlloc(win_cap)
    rp = NS(holds_state_slots=False, available_size=lambda: 16)
    tfn = lambda s, *, keep_insert_boundary: {
        "swa": window_tail_len(s, window, 64, keep_insert_boundary=keep_insert_boundary)
    }
    st = NS(retained_window_lengths=lambda: {"swa": window}, window_tails=tfn)
    tree = NS(full_evictable_size=lambda: 0, evictable_size=lambda: 0)
    tree.supports_prefix_sharing, tree.window_evictable_size = (
        lambda: False,
        lambda _: ev,
    )
    tree.window_checkpoint_interval = lambda: ckpt
    tree.window_reprefill_tail_tokens = lambda _=None: rep
    pkw = dict(bind_window_tails=True, tree_cache=tree, full_counters=True)
    pa = DecodePreallocator(rp, alloc, reserved, **pkw)
    sched = NS(running_batch=NS(reqs=list(running)), waiting_queue=[], last_batch=None)
    sched.schedule_stream, sched.forward_stream = NS(wait_stream=_NOP), None
    sched.enable_hisparse, sched.enable_decode_hicache = False, False
    sched.tp_worker = NS(is_hybrid_swa=True)
    q = _Q()
    q.token_to_kv_pool_allocator, q.req_to_token_pool, q.tree_cache = alloc, rp, tree
    q.num_reserved_decode_tokens, q.max_total_num_tokens = reserved, 200_000
    q.retracted_queue, q.scheduler, q.preallocator = [], sched, pa
    q.draft_kv_ring, q.corrector_context = None, None
    q.request_retirer = NS(retire_unadmitted=_NOP)
    q.transfer_queue = NS(queue=NS(items=lambda: []))
    q._hicache_pending_restore_tokens = lambda: 0
    pa.storage = q._storage = lambda: st
    return q, alloc


def _admit(q: DecodePreallocQueue, alloc: _StubAlloc, req) -> bool:
    cr = q.preallocator.running_credit(q.scheduler.running_batch.reqs)
    bg = q._admission_budget(credit=cr, extra_reserved_reqs=0)
    fill, af = len(req.origin_input_ids), ceil_align(len(req.origin_input_ids), 64)
    kw = dict(allocated=af, resident=0, credit=cr, budget=bg, clip=CLIP_MAX_NEW_TOKEN)
    if q.preallocator.admit_receive(req, **kw) is not ReceiveStatus.READY:
        return False
    tail = q.preallocator.window_tails(fill)["swa"]
    alloc.adjust(-af, -ceil_align(tail, 64))
    req.kv.kv_allocated_len = af
    req.kv.set_evicted_seqlen("swa", fill - tail)
    return True


def _ctx(stack: ExitStack, shares: bool = False, algo="EAGLE", draft=4):
    kw = dict(disaggregation_mode="decode", page_size=64, max_running_requests=4)
    kw.update(disable_radix_cache=not shares, disaggregation_decode_extra_slots=0)
    kw.update(disaggregation_decode_enable_radix_cache=shares)
    kw.update(speculative_algorithm=algo, speculative_eagle_topk=1 if algo else None)
    kw.update(speculative_num_steps=3 if algo == "EAGLE" else (1 if algo else None))
    kw.update(speculative_num_draft_tokens=draft if algo else None)
    ov = get_context().override_server_args(**kw)
    ov.install()
    stack.callback(ov.restore)


def test_decode_window_cap_oom_guard_and_retractable_credit():
    for algo, draft, win in ((None, 0, 128), ("EAGLE", 4, 128), ("DFLASH", 16, 8192)):
        with ExitStack() as s:
            _ctx(s, algo=algo, draft=draft)
            ret = window_retirement(shares_prefixes=False)
            ckw = dict(eviction_interval=ret.eviction_interval)
            ckw.update(decode_retire_lag=ret.decode_retire_lag)
            ckw.update(headroom=get_spec_decode_headroom(64))
            skw = dict(page_size=64, window=win, attn_dp_size=4)
            cap_one = compute_swa_request_cap(max_running_requests=4, **skw)
            assert decode_window_cap(win, 64, **ckw) <= ceil_align(cap_one, 64)
    pkw = dict(window=0, page_size=64, eviction_interval=128)
    assert decode_window_peak_tokens(200, 4096, **pkw) == 4296

    with ExitStack() as s:
        _ctx(s)
        q, alloc = _queue(win_cap=1500)
        for i in range(4):
            r = _req(f"r{i}")
            assert _admit(q, alloc, r)
            q.scheduler.running_batch.reqs.append(r)
        over = _req("over")
        assert not _admit(q, alloc, over)
        alloc.adjust(q.scheduler.running_batch.reqs.pop(0).kv.kv_allocated_len, 192)
        assert _admit(q, alloc, over)

        long_r = _req("long", prompt=512, alloc=3520, evict=3264)
        qr, ar = _queue(win_cap=448, reserved=0, running=[long_r])
        ar.adjust(-3520, -256)
        assert qr.preallocator._window_retractable_lens(long_r) == {"swa": 256}
        assert not _admit(qr, ar, _req("inc"))

        qb, ab = _queue(win_cap=4608, window=8192, reserved=0)
        big = _req("big", prompt=94)
        assert not _admit(qb, ab, big) and qb._check_if_req_exceed_kv_capacity(big)

    with ExitStack() as s:
        _ctx(s, shares=True)
        hit = _req("hit", 512, 512, 512, 320)
        q_hit, _ = _queue(running=[hit], ev=192)
        assert q_hit.preallocator._window_retractable_lens(hit) == {"swa": 0}


def test_forward_cadence_retirement_matches_real_peak():
    env_p = "sglang.srt.environ.envs.SGLANG_SWA_EVICTION_INTERVAL.get"
    fwd_p = "sglang.srt.mem_cache.kv.alloc.demand.windows_retire_by_forward"
    for shares, ckpt, rep in ((False, 0, 0), (True, 256, 128)):
        with ExitStack() as s:
            _ctx(s, shares=shares)
            s.enter_context(patch(env_p, return_value=16))
            s.enter_context(patch(fwd_p, return_value=True))
            kv = ReqKvInfo()
            kv.req_pool_idx, kv.kv_allocated_len, kv.kv_committed_len = 0, 64, 63
            t0 = window_tail_len(63, 128, 64, keep_insert_boundary=shares)
            kv.set_evicted_seqlen("swa", 63 - t0)
            sim = NS(kv=kv)
            rp = NS(req_to_token=torch.zeros((1, 4096), dtype=torch.int32))
            rkw = dict(sliding_window_size=128, page_size=64, req_to_token_pool=rp)
            rkw.update(
                token_to_kv_pool_allocator=NS(page_size=64, free_swa_segment=_NOP)
            )
            rkw.update(supports_prefix_sharing=shares, eviction_interval=1)
            rkw.update(window_sub_pool="swa", reprefill_tail_tokens=rep)
            peak = 64 - kv.get_evicted_seqlen("swa")
            for step in range(160):
                if step >= 1 and step % 16 == 0:
                    f = kv.kv_committed_len - 1
                    fl = ((f // ckpt) * ckpt - 128) if (ckpt and shares) else None
                    retire_window_rows(sim, f, retain_floor=fl, **rkw)
                kv.kv_allocated_len = decode_alloc_targets([sim], page_size=64)[1][0]
                peak = max(peak, kv.kv_allocated_len - kv.get_evicted_seqlen("swa"))
                kv.kv_committed_len += 4
            q, alloc = _queue(win_cap=peak - 64, ckpt=ckpt, rep=rep)
            req = _req("fwd", prompt=63)
            assert q.preallocator._window_admission_tokens(req, {})["swa"] >= peak
            assert not _admit(q, alloc, req)


def test_short_requests_keep_bounded_peaks_and_scan_running_once():
    with ExitStack() as s:
        _ctx(s, algo=None, draft=0)
        running = []
        for i in range(16):
            r = _req(f"run{i}", prompt=32, alloc=64)
            r.output_ids = []
            r.kv.kv_committed_len = 32
            r.sampling_params.max_new_tokens = 8
            running.append(r)
        q, alloc = _queue(win_cap=8192, window=4096, reserved=512, running=running)
        alloc.adjust(-64 * len(running), -64 * len(running))

        peak_calls = 0
        orig_peak = q.preallocator._window_decode_peak_tokens

        def counted_peak(*args, **kwargs):
            nonlocal peak_calls
            peak_calls += 1
            return orig_peak(*args, **kwargs)

        s.enter_context(
            patch.object(q.preallocator, "_window_decode_peak_tokens", counted_peak)
        )
        scan = _ReceiveScan(q)
        assert peak_calls == 0

        for i in range(8):
            inc = _req(f"short{i}", prompt=32)
            inc.sampling_params.max_new_tokens = 8
            assert scan.prepare(inc, will_match=False)
            assert scan.admit(inc, 32, 0) is ReceiveStatus.READY
            alloc.adjust(-64, -64)
            inc.kv.kv_allocated_len, inc.kv.kv_committed_len = 64, 32
            scan.record_take(0, req=inc)
        assert peak_calls == len(running) + 2 * 8

        long_req = _req("long_tail", prompt=32)
        long_req.sampling_params.max_new_tokens = 32768
        assert scan.admit(long_req, 32, 0) is ReceiveStatus.READY
        alloc.adjust(-64, -64)
        long_req.kv.kv_allocated_len, long_req.kv.kv_committed_len = 64, 32
        scan.record_take(0, req=long_req)

        second_long = _req("second_long", prompt=32)
        second_long.sampling_params.max_new_tokens = 32768
        assert scan.admit(second_long, 32, 0) is ReceiveStatus.NO_ROOM
        assert peak_calls == len(running) + 2 * 8 + 3

        peak_calls = 0
        load_calls = 0
        orig_load = q._decode_load

        def counted_load(**kwargs):
            nonlocal load_calls
            load_calls += 1
            return orig_load(**kwargs)

        def stub_pre_alloc(r):
            alloc.adjust(-64, -64)
            r.kv.kv_allocated_len, r.kv.kv_committed_len = 64, 32

        retracted = []
        for i in range(4):
            rr = _req(f"ret{i}", prompt=32)
            rr.sampling_params.max_new_tokens = 8
            rr.is_retracted = True
            retracted.append(rr)
        q.retracted_queue = list(retracted)
        dst = []
        with (
            patch.object(q, "_decode_load", counted_load),
            patch.object(q, "_pre_alloc", stub_pre_alloc),
            patch("sglang.srt.disaggregation.decode.restore_kv_cache", _NOP),
            patch("sglang.srt.disaggregation.decode.move", _NOP),
        ):
            resumed = q.move_resumed(dst)
        assert len(resumed) == 4 and load_calls == 1
        assert peak_calls == len(running) + 2 * 4

        qd, ad = _queue(win_cap=2304, window=128, reserved=512)
        active_xfer = _req("xfer", prompt=32, alloc=64)
        active_xfer.output_ids = []
        active_xfer.kv.kv_committed_len = 32
        qd.transfer_queue = NS(
            queue=NS(items=lambda: [NS(req=active_xfer, host_staged=False)])
        )
        ad.adjust(-2112, -2112)
        probe = _req("probe", prompt=32)
        probe.sampling_params.max_new_tokens = 8
        assert not _admit(qd, ad, probe)
        ad.adjust(2048, 2048)
        assert _admit(qd, ad, probe)

        qm, _ = _queue(running=running[:2])
        qm.preallocator.bind_window_tails = False
        qm.scheduler.waiting_queue = [_req("w0"), _req("w1")]
        qm.transfer_queue = NS(
            queue=NS(
                items=lambda: [
                    NS(req=_req("t0"), host_staged=False),
                    NS(req=_req("th"), host_staged=True),
                ]
            )
        )
        mha_load = qm._decode_load(credit=None, extra_reserved_reqs=2)
        assert mha_load.in_flight == () and mha_load.active == 2 + 1 + 2 + 2


def test_long_context_request_table_budget_includes_padding_and_extra_slots():
    with ExitStack() as s:
        _ctx(s, algo=None, draft=0)
        for ctx, extra_slots in (
            (1_048_576, 0),
            (1_048_576, 128),
            (8_388_608, 0),
            (8_388_608, 32),
        ):
            row_width = get_req_to_token_row_width(ctx)
            running = estimate_default_max_running_requests(
                token_capacity=16_777_216,
                context_len=ctx,
                req_to_token_row_width=row_width,
                pre_alloc_rows=extra_slots,
            )
            physical_rows = running + extra_slots + 1
            assert physical_rows * row_width * 4 <= DEFAULT_REQ_TO_TOKEN_BUDGET_BYTES
        assert (
            estimate_default_max_running_requests(
                token_capacity=1 << 30,
                context_len=1 << 30,
                req_to_token_row_width=(1 << 30) + 64,
                pre_alloc_rows=128,
            )
            == 1
        )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
