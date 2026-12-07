"""CPU contracts shared by the full and breakable prefill attention paths."""

import sys
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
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


def test_breakable_attention_records_the_batch_state_it_breaks_on():
    """Capture must see each break's layer and MHA fields, or BCG replays them unset."""
    layer = RadixAttention(2, 3, 1.0, 2, 7)
    batch = make_batch()
    batch.mha_one_shot = True
    batch.attn_attend_prefix_cache = False
    backend = SimpleNamespace(forward=lambda q, *args, **kwargs: torch.zeros_like(q))
    q = torch.zeros(4, 2, 3)
    with (
        attention_scope(batch, backend, raw_num_tokens=2),
        patch(
            "sglang.srt.layers.radix_attention.is_in_breakable_cuda_graph",
            return_value=True,
        ),
    ):
        with record_prefill_attention_breaks() as breaks:
            layer(q, q, q, batch, key_value_num_tokens=3)
            layer(q, q, q, batch, key_value_num_tokens=3)
    assert breaks.states == {
        layer: PrefillAttentionState(
            mha_one_shot=True, mha_return_lse=False, attn_attend_prefix_cache=False
        )
    }
    assert not breaks.ambiguous_layers

    # Breaks of one layer in two states leave replay no state to restore.
    with (
        attention_scope(batch, backend, raw_num_tokens=2),
        patch(
            "sglang.srt.layers.radix_attention.is_in_breakable_cuda_graph",
            return_value=True,
        ),
        record_prefill_attention_breaks() as breaks,
    ):
        layer(q, q, q, batch, key_value_num_tokens=3)
        batch.mha_one_shot = False
        layer(q, q, q, batch, key_value_num_tokens=3)
    assert breaks.ambiguous_layers == {layer}


def test_breakable_replay_restores_each_layer_state_at_its_break():
    """Replay skips the model code that set each break's state, so every break
    must get back the state its own layer was captured in."""
    mha_layer = RadixAttention(2, 3, 1.0, 2, 7)
    mla_layer = RadixAttention(2, 3, 1.0, 2, 8)
    mha = PrefillAttentionState(
        mha_one_shot=True, mha_return_lse=False, attn_attend_prefix_cache=False
    )
    batch = make_batch()
    batch.mha_one_shot = None
    batch.mha_return_lse = None
    batch.attn_attend_prefix_cache = None
    batch.set_attn_attend_prefix_cache = lambda value: setattr(
        batch, "attn_attend_prefix_cache", value
    )
    seen = []

    def backend_forward(q, k, v, layer, forward_batch, *args, **kwargs):
        seen.append((layer, PrefillAttentionState.of(forward_batch)))
        return torch.zeros_like(q)

    q = torch.zeros(4, 2, 3)
    breaks = PrefillAttentionBreaks(
        states={mha_layer: mha, mla_layer: PrefillAttentionState()}
    )
    with (
        attention_scope(
            batch, SimpleNamespace(forward=backend_forward), raw_num_tokens=2
        ),
        patch(
            "sglang.srt.layers.radix_attention.is_in_breakable_cuda_graph",
            return_value=True,
        ),
    ):
        with replay_prefill_attention_breaks(breaks):
            for layer in (mha_layer, mla_layer, mha_layer):
                layer(q, q, q, batch, key_value_num_tokens=3)
        # Outside a replay the break leaves the batch alone.
        mla_layer(q, q, q, batch, key_value_num_tokens=3)
    assert seen == [
        (mha_layer, mha),
        (mla_layer, PrefillAttentionState()),
        (mha_layer, mha),
        (mla_layer, mha),
    ]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
