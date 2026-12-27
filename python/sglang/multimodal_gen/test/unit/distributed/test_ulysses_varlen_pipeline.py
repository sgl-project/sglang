# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.multimodal_gen.runtime.distributed.device_communicators.ipc_a2a_multi import (
    IpcA2AMultiState,
    _auto_pipeline_group_sizes,
    _PipelinePlan,
    _PipelineSlots,
)
from sglang.multimodal_gen.runtime.layers.attention import layer as attention
from sglang.multimodal_gen.runtime.layers.attention.backends.attention_backend import (
    AttentionImpl,
)
from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum


def _plan(rank, local_rows, lengths, *, replica=None, filled=False):
    state = IpcA2AMultiState()
    state.rank = rank
    state.world = 4
    state.plan_device_profile = (132, (9, 0))
    q = torch.empty(1, local_rows, 24, 128, dtype=torch.bfloat16)
    with patch.object(state, "_prebuild_group_copies"):
        return state._plan(q, q, q, (replica,) * 3, True, -1, filled, lengths)


def test_uneven_shards_share_a_pipeline_plan():
    seq_lens = (28807, 28806, 28806, 28806)
    plans = [_plan(rank, rows, seq_lens) for rank, rows in enumerate(seq_lens)]
    assert all(plan is not None for plan in plans)
    slots_list = [_PipelineSlots(plan, torch.bfloat16) for plan in plans]
    assert len(set(plans)) == 1
    plan = plans[0]
    assert plan.groups == 6
    assert plan.group_sizes == (1,) * 6
    assert plan.s_local == 28807
    assert plan.seq_lens == seq_lens
    assert plan.total_shard_rows() == sum(seq_lens)
    assert plan.rows(0) == sum(seq_lens)
    assert [plan.rank_rows(r) for r in range(4)] == list(seq_lens)
    assert [plan.out_rows_for(r) for r in range(4)] == list(seq_lens)
    assert [plan.shard_row(0, r) for r in range(4)] == [
        0,
        28807,
        28807 + 28806,
        28807 + 2 * 28806,
    ]
    assert len({(s.in_total, s.out_total) for s in slots_list}) == 1


def test_uniform_lengths_use_the_fixed_size_plan():
    rows = 28864
    plan = _plan(1, rows, (rows,) * 4)
    assert plan.seq_lens == ()
    assert plan.s_local == rows
    assert plan.groups == 6


def test_varlen_rejects_inconsistent_lengths_and_padding():
    rows = 28864
    for lengths in [(rows, rows), (rows, 0, rows, rows), (rows, rows + 1, rows, rows)]:
        assert _plan(1, rows, lengths) is None, lengths

    uneven = (rows + 1, rows, rows, rows)
    replica = torch.empty(1, 8, 24, 128, dtype=torch.bfloat16)
    assert _plan(1, rows, uneven, replica=replica) is None
    assert _plan(1, rows, uneven, filled=True) is None


def test_h3_uses_seven_groups_for_14_local_heads():
    plan_h3 = _PipelinePlan(
        batch=1,
        s_local=9440,
        heads=(56, 56, 56),
        head_dim=128,
        replicated=(0, 0, 0),
        replicated_first=True,
        world=4,
        groups=-1,
    )
    assert (
        _auto_pipeline_group_sizes(plan_h3, sm_count=132, capability=(9, 0)) == (2,) * 7
    )


class _DummyImpl(AttentionImpl):
    def __init__(self, **kwargs):
        pass

    def forward(self, query, key, value, attn_metadata=None):
        return query + 1.0


class _CustomPreprocessImpl(_DummyImpl):
    def preprocess_qkv(self, qkv, attn_metadata):
        return qkv * 2


def test_usp_attention_seq_lens_routes_to_pipelined_ulysses_and_falls_back():
    q = torch.randn(1, 5, 8, 16)
    k = torch.randn(1, 5, 8, 16)
    v = torch.randn(1, 5, 8, 16)
    seq_lens = [6, 5]
    sentinel = torch.zeros_like(q)
    with (
        patch.object(attention, "get_attn_backend") as select_backend,
        patch.object(attention, "get_sequence_parallel_world_size", return_value=2),
        patch.object(attention, "get_ring_parallel_world_size", return_value=1),
        patch.object(
            attention,
            "get_forward_context",
            return_value=SimpleNamespace(attn_metadata=None),
        ),
        patch.object(attention, "get_request_skip_softmax_params", return_value=None),
    ):
        backend = select_backend.return_value
        backend.get_impl_cls.return_value = _DummyImpl
        backend.get_enum.return_value = AttentionBackendEnum.FA
        layer = attention.USPAttention(num_heads=8, head_size=16)
        with patch.object(
            layer, "_pipelined_ulysses", return_value=sentinel
        ) as pipeline:
            assert layer(q, k, v, seq_lens=seq_lens) is sentinel
            pipeline.assert_called_once()
            options = pipeline.call_args.kwargs
            assert options["layout"] == "varlen-dense"
            assert options["seq_lens"] == seq_lens
            assert options["uses_dense_impl"] is True

            layer.attn_impl = _CustomPreprocessImpl()
            with (
                patch.object(
                    attention,
                    "_usp_input_all_to_all_varlen",
                    side_effect=lambda x, *args, **kwargs: x,
                ),
                patch.object(
                    attention,
                    "_usp_output_all_to_all_varlen",
                    side_effect=lambda x, *args, **kwargs: x,
                ),
            ):
                out = layer(q, k, v, seq_lens=seq_lens)
            pipeline.assert_called_once()
            assert torch.equal(out, q * 2 + 1)
