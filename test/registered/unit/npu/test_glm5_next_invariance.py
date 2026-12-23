"""Exercise cache and reduction semantics without needing an Ascend runtime."""

import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.srt.hardware_backend.npu import glm5_next
from sglang.srt.hardware_backend.npu.attention import invariant_kda
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=6, suite="base-a-test-cpu")


def _case():
    gen = torch.Generator().manual_seed(12)
    layer = SimpleNamespace(
        conv_weights=torch.randn(12, 4, generator=gen),
        bias=None,
        q_dim=4,
        k_dim=4,
        v_dim=4,
        head_q_dim=2,
        head_k_dim=2,
        head_v_dim=2,
        lower_bound=-5.0,
        A_log=None,
        dt_bias=None,
    )
    cache = SimpleNamespace(
        conv=[torch.randn(5, 3, 12, generator=gen, dtype=torch.bfloat16)],
        temporal=torch.ones(5, 2, 2, 2),
    )
    x = torch.randn(8, 12, generator=gen, dtype=torch.bfloat16)
    return layer, cache, x


def _track(history, tokens, live, starts, slots, total):
    assert tokens.shape[0] == total.item()
    for row in live.nonzero().flatten():
        history[slots[row]] = tokens.narrow(0, starts[row].item(), history.shape[1])


@pytest.mark.parametrize("ids", [[0], [2, 0], [-1, 2, -1, 0], [0, -1, 1, -1], [-1] * 4])
def test_decode_preserves_live_history(ids, monkeypatch):
    monkeypatch.setattr(invariant_kda, "kda_track_conv_window", _track)
    layer, cache, x = _case()
    history = cache.conv[0]
    expected = history.clone()
    slots = torch.tensor(ids, dtype=torch.int32)
    for tokens in x.split(len(ids)):
        actual = invariant_kda.decode_conv(layer, tokens, history, slots)
        for row, slot in enumerate(ids):
            if slot < 0:
                continue
            window = torch.cat([expected[slot], tokens[row : row + 1]])
            expected[slot] = window[1:]
            one = invariant_kda._convolve(layer, window.unsqueeze(0))
            assert torch.equal(actual[row], one[0, 0])
        assert torch.equal(expected, history)


def _recurrent(v, ssm_states, cache_indices, query_start_loc, **kwargs):
    # A stateful, shape-preserving stand-in for the Triton recurrence.
    assert query_start_loc.tolist() == [0, v.shape[1]]
    state = ssm_states[cache_indices.item(), :, 0]
    out = torch.empty_like(v)
    for t in range(v.shape[1]):
        state.add_(v[0, t].float())
        out[0, t] = state
    return out


@pytest.mark.parametrize("checkpoint", [1, 3, 5, 8])
def test_prefill_reuses_the_exact_prefix(checkpoint):
    layer, cache, x = _case()

    def run(tokens, slot, prefix=0, track=None):
        return invariant_kda.prefill_kda(
            layer,
            SimpleNamespace(
                extend_seq_lens_cpu=[len(tokens)], extend_prefix_lens_cpu=[prefix]
            ),
            cache,
            torch.tensor([slot]),
            tokens,
            tokens[:, :4],
            tokens[:, :2],
            track,
            _recurrent,
        )

    full = run(x, 0)
    track = SimpleNamespace(conv_rows=[(0, checkpoint)], dst=torch.tensor([2]))
    split = run(x, 1, track=track)
    assert torch.equal(full, split)
    if checkpoint < len(x):
        tail = run(x[checkpoint:], 2, prefix=checkpoint)
        assert torch.equal(full[:, checkpoint:], tail)
    for states in (cache.temporal, cache.conv[0]):
        assert torch.equal(states[0], states[1])
        assert torch.equal(states[0], states[2])


def test_reduce_scatter_adds_in_fp32_in_source_order():
    group = SimpleNamespace(size=lambda: 4, rank=lambda: 1)
    sizes = [0, 2, 1, 0]
    x = torch.zeros(sum(sizes), 1, dtype=torch.bfloat16)
    buffer = torch.empty(2, 1, dtype=x.dtype)

    def exchange(dst, src, output_split_sizes, input_split_sizes, group):
        assert output_split_sizes == [2] * 4 and input_split_sizes == sizes
        dst.view(4, 2).copy_(
            torch.tensor([[256, 2**24], [1, 1], [-256, -(2**24)], [1, 1]])
        )

    with patch.object(glm5_next.dist, "all_to_all_single", exchange):
        assert glm5_next.reduce_rank_order(x, sizes, group, buffer) is buffer
    assert buffer.flatten().tolist() == [2, 1]


def test_rank_local_experts_reject_incompatible_layouts():
    cfg = SimpleNamespace(
        num_experts=288,
        top_k=8,
        params_dtype=torch.bfloat16,
        num_local_experts=18,
        num_fused_shared_experts=0,
        apply_router_weight_on_input=False,
        no_combine=False,
    )
    parallel = SimpleNamespace(
        tp_size=16, attn_dp_size=16, moe_ep_size=16, moe_tp_size=1, dwdp_size=1
    )
    assert glm5_next.supports_local_experts(cfg, parallel)
    cfg.num_local_experts = 288
    assert not glm5_next.supports_local_experts(cfg, parallel)
    cfg.num_local_experts = 18
    parallel.attn_dp_size = 8
    assert not glm5_next.supports_local_experts(cfg, parallel)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
