"""CPU contracts shared by the full and breakable prefill attention paths."""

import sys
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    use_breakable_capture_recorder,
)
from sglang.srt.model_executor.runner_utils.forward_batch import (
    set_forward_batch,
)
from sglang.srt.model_executor.runner_utils.prefill_graph import (
    PrefillAttentionBreaks,
    PrefillAttentionState,
    get_prefill_raw_num_tokens,
    is_in_full_prefill_graph,
    prefill_graph_scope,
    record_prefill_attention_breaks,
    replay_prefill_attention_breaks,
    restore_prefill_attention_state,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


@contextmanager
def attention_scope(
    batch, backend, *, full_graph=False, raw_num_tokens=None, zero_padded_tail=True
):
    with (
        forward_context(ForwardContext(backend)),
        set_forward_batch(batch),
        prefill_graph_scope(
            full_graph=full_graph,
            raw_num_tokens=raw_num_tokens,
            zero_padded_tail=zero_padded_tail,
        ),
    ):
        yield


def make_batch(tokens=2, rows=4, return_lse=False):
    return SimpleNamespace(
        forward_mode=SimpleNamespace(
            is_extend=lambda: True, is_target_verify=lambda: False
        ),
        global_num_token_non_padded_cpu=tokens,
        out_cache_loc=torch.arange(rows),
        positions=torch.arange(rows),
        _attn_output=None,
        mha_return_lse=return_lse,
    )


@pytest.mark.parametrize("breakable", [False, True])
@pytest.mark.parametrize("return_lse", [False, True])
@pytest.mark.parametrize("tokens", [0, 2, 4])
@pytest.mark.parametrize("flat_q", [False, True])
def test_dense_outputs_padding_and_lse(breakable, return_lse, tokens, flat_q):
    layer = RadixAttention(2, 3, 1.0, 2, 7)
    batch = make_batch(tokens=tokens, return_lse=return_lse)
    original = batch.out_cache_loc, batch.positions
    calls = []

    def attention(q, k, v, actual_layer, live_batch, save_kv_cache, **kwargs):
        assert actual_layer is layer
        assert live_batch is batch
        assert q.shape[0] == tokens
        assert k.shape[0] == v.shape[0] == 3
        assert batch.positions.shape[0] == batch.out_cache_loc.shape[0] == tokens
        calls.append(q)
        out = torch.full_like(q, 3)
        if return_lse:
            return out, torch.full((tokens, 2), 7.0)
        return out

    q = torch.zeros(4, 6) if flat_q else torch.zeros(4, 2, 3)
    with (
        attention_scope(
            batch,
            SimpleNamespace(forward=attention),
            full_graph=not breakable,
            raw_num_tokens=tokens,
        ),
        patch(
            "sglang.srt.layers.radix_attention.is_in_breakable_cuda_graph",
            return_value=breakable,
        ),
    ):
        result = layer(q, q, q, batch, key_value_num_tokens=3)
    output, lse = result if return_lse else (result, None)
    torch.testing.assert_close(output[:tokens], torch.full_like(output[:tokens], 3))
    assert torch.count_nonzero(output[tokens:]) == 0
    assert len(calls) == bool(tokens)
    assert batch.out_cache_loc is original[0] and batch.positions is original[1]
    assert batch._attn_output is None
    if return_lse:
        assert lse.shape == (4, 2)
        assert torch.all(lse[:tokens] == 7)
        assert torch.count_nonzero(lse[tokens:]) == 0


def test_extra_kwargs_and_exception_restore():
    layer = RadixAttention(2, 3, 1.0, 2, 0)
    batch = make_batch()
    sentinel = torch.empty(1)
    batch._attn_output = sentinel
    original = batch.out_cache_loc, batch.positions
    modifier = lambda score: score
    q = torch.zeros(4, 2, 3)
    aux = [torch.arange(4)]

    def attention(q, k, v, actual_layer, live_batch, save_kv_cache, **kwargs):
        assert kwargs["score_mod"] is modifier
        assert kwargs["aux_tensors"][0].shape == (2,)
        assert kwargs["q_rope"].shape[0] == 2
        assert kwargs["k_rope"].shape[0] == 3
        assert kwargs["q_descale"].shape[0] == 2
        raise RuntimeError("backend failed")

    with attention_scope(
        batch, SimpleNamespace(forward=attention), full_graph=True, raw_num_tokens=2
    ):
        with pytest.raises(RuntimeError, match="backend failed"):
            layer(
                q,
                q,
                q,
                batch,
                key_value_num_tokens=3,
                score_mod=modifier,
                aux_tensors=aux,
                q_rope=q,
                k_rope=q,
                q_descale=q,
            )
    assert batch.out_cache_loc is original[0] and batch.positions is original[1]
    assert batch._attn_output is sentinel
    assert aux[0].shape == (4,)


def test_prefill_graph_policy_restores_after_exception():

    with prefill_graph_scope(full_graph=True, raw_num_tokens=3):
        with pytest.raises(RuntimeError):
            with prefill_graph_scope(full_graph=False, raw_num_tokens=1):
                assert not is_in_full_prefill_graph()
                assert get_prefill_raw_num_tokens() == 1
                raise RuntimeError("forward failed")
        assert is_in_full_prefill_graph()
        assert get_prefill_raw_num_tokens() == 3
    assert not is_in_full_prefill_graph()
    assert get_prefill_raw_num_tokens() is None


MHA = PrefillAttentionState(
    mha_one_shot=True, mha_return_lse=False, attn_attend_prefix_cache=False
)
PREFIX_PASS = PrefillAttentionState(
    mha_one_shot=False, mha_return_lse=True, attn_attend_prefix_cache=True
)


def make_state_batch():
    """A batch in the default attention state, as load_batch builds each replay's."""
    batch = make_batch()
    batch.set_attn_attend_prefix_cache = lambda value: setattr(
        batch, "attn_attend_prefix_cache", value
    )
    PrefillAttentionState().apply(batch)
    return batch


class _FakeCapture:
    """Registers eager breaks the way a breakable graph capture does."""

    def __init__(self):
        self.breaks = []

    def end_current_segment(self):
        pass

    def begin_next_segment(self):
        pass

    def register_eager_call(self, callback):
        self.breaks.append(callback)

    def retain_for_replay(self, value):
        return value


def state_recording_backend(seen):
    def forward(q, k, v, layer, forward_batch, *args, **kwargs):
        seen.append((layer, PrefillAttentionState.of(forward_batch)))
        out = torch.zeros_like(q)
        if forward_batch.mha_return_lse:
            return out, torch.zeros(q.shape[0], q.shape[1])
        return out

    return SimpleNamespace(forward=forward)


@contextmanager
def breakable_capture_scope(batch, backend):
    with (
        attention_scope(batch, backend, raw_num_tokens=2),
        patch(
            "sglang.srt.layers.radix_attention.is_in_breakable_cuda_graph",
            return_value=True,
        ),
    ):
        yield


def test_breakable_replay_returns_lse_requested_by_keyword():
    """DCP requests the pair without setting the batch's MHA flag."""
    layer = RadixAttention(2, 3, 1.0, 2, 0)
    q = torch.zeros(4, 2, 3)
    captured_batch = make_state_batch()
    live_batch = make_state_batch()
    live_batch.global_num_token_non_padded_cpu = 1
    capture = _FakeCapture()

    def attention(query, key, value, actual_layer, batch, save_kv_cache, **kwargs):
        assert batch is live_batch and not batch.mha_return_lse
        assert kwargs["return_lse"] is True
        return torch.ones_like(query), torch.full((query.shape[0], 2), 2.0)

    backend = SimpleNamespace(forward=attention)
    with (
        breakable_capture_scope(captured_batch, backend),
        record_prefill_attention_breaks() as breaks,
        use_breakable_capture_recorder(capture),
    ):
        output, lse = layer(q, q, q, captured_batch, return_lse=True)

    (replay_break,) = capture.breaks
    with (
        attention_scope(live_batch, backend, raw_num_tokens=1),
        replay_prefill_attention_breaks(breaks, "graph 4"),
    ):
        replay_break()
    assert torch.all(output[:1] == 1) and torch.count_nonzero(output[1:]) == 0
    assert torch.all(lse[:1] == 2) and torch.count_nonzero(lse[1:]) == 0


def test_breakable_replay_restores_each_captured_break_in_order():
    """Capture records the state at each break it registers, per layer in order;
    replay restores it at that break, so a layer that breaks twice in different
    states replays both. An eager run outside the capture records nothing."""
    first = RadixAttention(2, 3, 1.0, 2, 7)
    second = RadixAttention(2, 3, 1.0, 2, 8)
    q = torch.zeros(4, 2, 3)
    capture = _FakeCapture()
    batch = make_state_batch()
    with (
        breakable_capture_scope(batch, state_recording_backend([])),
        record_prefill_attention_breaks() as breaks,
    ):
        MHA.apply(batch)
        first(q, q, q, batch, key_value_num_tokens=3)
        with use_breakable_capture_recorder(capture):
            for layer, state in (
                (first, MHA),
                (second, PrefillAttentionState()),
                (first, PREFIX_PASS),
            ):
                state.apply(batch)
                layer(q, q, q, batch, key_value_num_tokens=3)
    assert breaks.states == {
        first: [MHA, PREFIX_PASS],
        second: [PrefillAttentionState()],
    }
    assert breaks.num_breaks == len(capture.breaks) == 3

    seen = []
    replay_batch = make_state_batch()
    with (
        attention_scope(replay_batch, state_recording_backend(seen), raw_num_tokens=2),
        replay_prefill_attention_breaks(breaks, "graph 4"),
    ):
        for replay_break in capture.breaks:
            replay_break()
    assert seen == [
        (first, MHA),
        (second, PrefillAttentionState()),
        (first, PREFIX_PASS),
    ]


def test_breakable_replay_runs_exactly_the_captured_breaks():
    """A replay that runs more or fewer breaks of a layer than its capture
    registered fails with what went wrong, and a complete one checks only a
    count. An attention body that runs inside another break, for a layer that
    registered none, reads the state the replay left; outside a replay nothing
    is restored."""
    layer = RadixAttention(2, 3, 1.0, 2, 7)
    nested = RadixAttention(2, 3, 1.0, 2, 9)

    class _NoWalk(dict):
        def items(self):
            raise AssertionError("a complete replay walked the layers")

    # A replay that ran every break checks its count, not each layer.
    batch = make_state_batch()
    with replay_prefill_attention_breaks(
        PrefillAttentionBreaks(states=_NoWalk({layer: [MHA, PREFIX_PASS]})), "graph 4"
    ):
        restore_prefill_attention_state(layer, batch)
        restore_prefill_attention_state(layer, batch)
    assert PrefillAttentionState.of(batch) == PREFIX_PASS

    breaks = PrefillAttentionBreaks(states={layer: [MHA]})
    batch = make_state_batch()
    with pytest.raises(
        RuntimeError,
        match="graph 4 reached attention break 2 of RadixAttention 7, but its "
        "capture registered 1",
    ):
        with replay_prefill_attention_breaks(breaks, "graph 4"):
            restore_prefill_attention_state(layer, batch)
            restore_prefill_attention_state(layer, batch)
    with pytest.raises(
        RuntimeError,
        match=r"graph 4 did not run every attention break .*\(RadixAttention 7: "
        r"0 of 1\)",
    ):
        with replay_prefill_attention_breaks(breaks, "graph 4"):
            pass

    seen = []
    q = torch.zeros(4, 2, 3)
    batch = make_state_batch()
    with (
        attention_scope(batch, state_recording_backend(seen), raw_num_tokens=2),
        replay_prefill_attention_breaks(breaks, "graph 4"),
    ):
        restore_prefill_attention_state(layer, batch)
        nested._eager_attention.run_eager(
            q, q, q, torch.empty_like(q), key_value_num_tokens=3
        )
    assert seen == [(nested, MHA)]

    batch = make_state_batch()
    restore_prefill_attention_state(layer, batch)
    assert PrefillAttentionState.of(batch) == PrefillAttentionState()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
