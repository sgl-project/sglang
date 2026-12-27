"""Streaming admission with the radix cache's forced-miss debug setting."""

import sys
from array import array
from types import SimpleNamespace

import pytest
import torch
from test_streaming_session_unit import _FakeReq, _finished_turn, _single_row_cache

from sglang.srt.environ import envs
from sglang.srt.mem_cache.common import match_kv_cache
from sglang.srt.mem_cache.prefill_budget import PrefillBudget
from sglang.srt.mem_cache.prefill_match import PrefillScan, PrefixMatchMode
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, stage="weekly", runner_config="cpu")


@pytest.mark.parametrize("eviction", [False, True])
def test_force_miss_keeps_the_private_hit_of_a_borrowed_row(eviction):
    """A forced miss applies to the shared tree only: a turn that borrows its
    session's row keeps the row's prefix, so the extend never overwrites its pages."""
    cache = _single_row_cache()
    cache.match_prefix = cache.session.try_match_prefix
    root = object()
    cache.window_reprefill_tail_tokens = lambda req: 0
    cache.supports_prefix_sharing = lambda: True
    cache.root_node_handle = lambda extra_key: root
    slot = _finished_turn(cache, _FakeReq("s", 0, 12, 12))
    turn = _FakeReq("s", None, 0, 0)
    if eviction:
        turn.eviction_request = SimpleNamespace(previous_committed_len=12)
        slot.kv.mamba_pool_idx = torch.tensor(1)
    turn.bidir_prefix_len = -1
    turn._compute_max_prefix_len = lambda n: n - 1

    def prepare(tree, **kwargs):
        match_kv_cache(turn, tree, array("q", range(16)), **kwargs)

    turn.init_next_round_input = prepare
    scan = PrefillScan(
        cache=cache,
        mode=PrefixMatchMode.PREFILL,
        track_state=False,
        budget=PrefillBudget(cache.token_to_kv_pool_allocator, cache),
    )
    original = slot.kv
    with envs.SGLANG_RADIX_FORCE_MISS.override(True):
        with scan.match(turn):
            assert turn.prefix_len == 12 and turn.last_node is slot.virtual_node
        assert not turn.kv.holds_kv
        assert slot.kv is original and slot.parked is not None
        with scan.match(turn) as match:
            match.keep()
    assert turn.last_node is slot.virtual_node and turn.prefix_len == 12
    assert turn.kv is slot.kv and turn.kv.req_pool_idx == 0
    assert turn.kv.kv_committed_len == 12
    assert not cache.token_to_kv_pool_allocator.freed


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
