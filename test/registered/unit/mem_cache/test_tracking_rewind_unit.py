from types import SimpleNamespace

import pytest
import torch

from sglang.srt.managers.req import ReqKvInfo
from sglang.srt.mem_cache.kv.advance import advance_tracking, tracking_rewind
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


def _table(slots: int, lazy: bool = False):
    return SimpleNamespace(
        enable_mamba_extra_buffer_lazy=lazy,
        get_mamba_ping_pong_other_idx=lambda idx: 1 - idx if slots == 2 else idx,
    )


def _kv(last, prev, *, last_idx=1, empty=(False, False)):
    kv = ReqKvInfo()
    kv.mamba_ping_pong_track_buffer = torch.tensor([7, 8])
    kv.mamba_ping_pong_empty = list(empty)
    kv.mamba_last_track_idx = last_idx
    kv.mamba_next_track_idx = 1 - last_idx
    kv.mamba_last_track_seqlen = last
    kv.mamba_prev_track_seqlen = prev
    return kv


def _rewind(table, kv, end):
    advance_tracking(None, SimpleNamespace(kv=kv), tracking_rewind(table, kv, end))
    return (
        kv.mamba_last_track_seqlen,
        kv.mamba_last_track_idx,
        kv.mamba_next_track_idx,
        kv.mamba_prev_track_seqlen,
    )


@pytest.mark.parametrize(
    "last, prev, end, kept",
    [
        # (last seqlen, last slot, next slot, prev seqlen) after the rewind.
        (256, 128, 300, (256, 1, 0, None)),
        (256, 128, 256, (256, 1, 0, None)),
        (256, 128, 255, (128, 0, 1, None)),
        (256, 128, 100, (None, 1, 0, None)),
        (256, None, 255, (None, 1, 0, None)),
        (None, None, 255, (None, 1, 0, None)),
    ],
)
def test_a_rewind_keeps_the_latest_checkpoint_within_the_end(last, prev, end, kept):
    assert _rewind(_table(slots=2), _kv(last, prev), end) == kept


def test_a_rewind_takes_no_checkpoint_from_a_slot_that_holds_none():
    kv = _kv(256, 128, empty=(True, False))
    assert _rewind(_table(slots=2), kv, 255)[0] is None
    kv = _kv(256, 128, last_idx=0)
    assert _rewind(_table(slots=1), kv, 255)[0] is None


def test_a_lazy_rewind_writes_the_next_checkpoint_over_the_kept_one():
    kv = _kv(256, None, empty=(True, False))
    assert _rewind(_table(slots=2, lazy=True), kv, 300) == (256, 1, 1, None)
