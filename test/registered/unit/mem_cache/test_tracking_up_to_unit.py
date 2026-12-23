from types import SimpleNamespace

import pytest
import torch

from sglang.srt.managers.req import ReqKvInfo
from sglang.srt.mem_cache.kv.advance import (
    TrackingAdvance,
    advance_tracking,
    tracking_up_to,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


def _table(slots: int):
    return SimpleNamespace(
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


def _cut(table, kv, up_to):
    advance_tracking(None, SimpleNamespace(kv=kv), tracking_up_to(table, kv, up_to))
    return (
        kv.mamba_last_track_seqlen,
        kv.mamba_last_track_idx,
        kv.mamba_next_track_idx,
        kv.mamba_prev_track_seqlen,
    )


@pytest.mark.parametrize(
    "last, prev, up_to, kept",
    [
        # (last seqlen, last slot, next slot, prev seqlen) after the cut.
        (256, 128, 300, (256, 1, 0, None)),
        (256, 128, 256, (256, 1, 0, None)),
        (256, 128, 255, (128, 0, 1, None)),
        (256, 128, 100, (None, 1, 0, None)),
        (256, None, 255, (None, 1, 0, None)),
        (None, 128, 255, (128, 0, 1, None)),
        (None, None, 255, (None, 1, 0, None)),
    ],
)
def test_a_cut_record_keeps_its_latest_checkpoint_up_to_the_cut(
    last, prev, up_to, kept
):
    assert _cut(_table(slots=2), _kv(last, prev), up_to) == kept


def test_prefill_overwriting_the_previous_slot_prevents_a_stale_restore():
    """A cut before the new checkpoint cannot recover the depth it overwrote."""
    kv = _kv(256, 128)
    advance_tracking(
        None,
        SimpleNamespace(kv=kv),
        TrackingAdvance(boundary=384, last_position=0, next_position=1),
    )
    assert kv.mamba_prev_track_seqlen is None
    assert _cut(_table(slots=2), kv, 255)[0] is None


def test_a_cut_record_takes_no_checkpoint_from_a_slot_that_holds_none():
    kv = _kv(256, 128, empty=(True, False))
    assert _cut(_table(slots=2), kv, 255)[0] is None
    kv = _kv(256, 128, empty=(False, True))
    assert _cut(_table(slots=2), kv, 256)[0] == 128
    kv = _kv(256, 128, last_idx=0)
    assert _cut(_table(slots=1), kv, 255)[0] is None


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
