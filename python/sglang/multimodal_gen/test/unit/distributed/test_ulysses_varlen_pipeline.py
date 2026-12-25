# SPDX-License-Identifier: Apache-2.0
"""Unit tests for variable-length (seq_lens) pipelined Ulysses IPC attention."""

from __future__ import annotations

from unittest.mock import patch

import torch

from sglang.multimodal_gen.runtime.distributed.device_communicators.ipc_a2a_multi import (
    IpcA2AMultiState,
    _auto_pipeline_group_sizes,
    _PipelinePlan,
    _PipelineSlots,
)
from sglang.multimodal_gen.runtime.layers.attention.backends.attention_backend import (
    AttentionImpl,
)
from sglang.multimodal_gen.runtime.layers.attention.layer import USPAttention
from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum


def test_pipeline_plan_varlen_seq_lens_geometry_and_pool_invariance():
    """Uneven per-rank seq_lens produce identical plans and slot sizes on all ranks."""
    seq_lens = (28807, 28806, 28806, 28806)
    plans = []
    slots_list = []
    for rank, s_local in enumerate(seq_lens):
        state = IpcA2AMultiState()
        state.rank = rank
        state.world = 4
        state.plan_device_profile = (132, (9, 0))
        q = torch.empty((1, s_local, 24, 128), dtype=torch.bfloat16)
        k = torch.empty((1, s_local, 24, 128), dtype=torch.bfloat16)
        v = torch.empty((1, s_local, 24, 128), dtype=torch.bfloat16)
        with patch.object(state, "_prebuild_group_copies"):
            plan = state._plan(
                q,
                k,
                v,
                (None, None, None),
                True,
                -1,
                False,
                seq_lens,
            )
        assert plan is not None
        plans.append(plan)
        slots_list.append(_PipelineSlots(plan, torch.bfloat16))

    # Every rank agrees on the exact plan, group count (6), and IPC buffer sizes.
    assert len(set(plans)) == 1
    plan = plans[0]
    assert plan.groups == 6
    assert plan.group_sizes == (1, 1, 1, 1, 1, 1)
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


def test_pipeline_plan_equal_seq_lens_normalizes_and_rejects_invalid():
    state = IpcA2AMultiState()
    state.rank = 1
    state.world = 4
    state.plan_device_profile = (132, (9, 0))
    q = torch.empty((1, 28864, 24, 128), dtype=torch.bfloat16)
    k = torch.empty((1, 28864, 24, 128), dtype=torch.bfloat16)
    v = torch.empty((1, 28864, 24, 128), dtype=torch.bfloat16)

    with patch.object(state, "_prebuild_group_copies"):
        # Equal seq_lens collapses to uniform seq_lens=() plan.
        plan_eq = state._plan(
            q, k, v, (None, None, None), True, -1, False, (28864, 28864, 28864, 28864)
        )
        assert plan_eq is not None
        assert plan_eq.seq_lens == ()
        assert plan_eq.s_local == 28864
        assert plan_eq.groups == 6

        # Wrong length, non-positive length, or rank mismatch must return None.
        assert (
            state._plan(q, k, v, (None, None, None), True, -1, False, (28864, 28864))
            is None
        )
        assert (
            state._plan(
                q, k, v, (None, None, None), True, -1, False, (28864, 0, 28864, 28864)
            )
            is None
        )
        assert (
            state._plan(
                q,
                k,
                v,
                (None, None, None),
                True,
                -1,
                False,
                (28864, 28865, 28864, 28864),
            )
            is None
        )

        # Uneven seq_lens with filled or replicated rows must return None.
        rep = torch.empty((1, 8, 24, 128), dtype=torch.bfloat16)
        assert (
            state._plan(
                q, k, v, (rep, rep, rep), True, -1, False, (28865, 28864, 28864, 28864)
            )
            is None
        )
        assert (
            state._plan(
                q,
                k,
                v,
                (None, None, None),
                True,
                -1,
                True,
                (28865, 28864, 28864, 28864),
            )
            is None
        )


def test_auto_pipeline_group_sizes_selects_six_for_24_heads_ulysses4():
    plan = _PipelinePlan(
        batch=1,
        s_local=28807,
        heads=(24, 24, 24),
        head_dim=128,
        replicated=(0, 0, 0),
        replicated_first=True,
        world=4,
        groups=-1,
        seq_lens=(28807, 28806, 28806, 28806),
    )
    assert _auto_pipeline_group_sizes(plan, sm_count=132, capability=(9, 0)) == (
        1,
        1,
        1,
        1,
        1,
        1,
    )
    # 56-head MiniMax-H3 (14 local heads) still picks 7 uniform groups first.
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
    assert _auto_pipeline_group_sizes(plan_h3, sm_count=132, capability=(9, 0)) == (
        2,
        2,
        2,
        2,
        2,
        2,
        2,
    )


class _DummyImpl(AttentionImpl):
    def __init__(self):
        pass

    def forward(self, query, key, value, attn_metadata=None):
        return query + 1.0


class _CustomPreprocessImpl(_DummyImpl):
    def preprocess_qkv(self, qkv, attn_metadata):
        return qkv


def test_usp_attention_seq_lens_routes_to_pipelined_ulysses_and_falls_back():
    layer = object.__new__(USPAttention)
    torch.nn.Module.__init__(layer)
    layer.skip_sequence_parallel = False
    layer.enable_packed_qkv_input_a2a = False
    layer.backend = AttentionBackendEnum.FA
    layer.attn_impl = _DummyImpl()
    layer.is_cross_attention = False
    layer.causal = False
    layer.softmax_scale = 0.1

    q = torch.randn(1, 5, 8, 16)
    k = torch.randn(1, 5, 8, 16)
    v = torch.randn(1, 5, 8, 16)
    seq_lens = [6, 5]
    sentinel = torch.zeros_like(q)
    seen = []

    def fake_pipelined(q_, k_, v_, attend, sequential, **kwargs):
        seen.append(kwargs)
        return sentinel

    with (
        patch.object(layer, "_pipelined_ulysses", side_effect=fake_pipelined),
        patch(
            "sglang.multimodal_gen.runtime.layers.attention.layer.get_sequence_parallel_world_size",
            return_value=2,
        ),
        patch(
            "sglang.multimodal_gen.runtime.layers.attention.layer.get_ring_parallel_world_size",
            return_value=1,
        ),
        patch(
            "sglang.multimodal_gen.runtime.layers.attention.layer.get_forward_context",
            return_value=type("Ctx", (), {"attn_metadata": None})(),
        ),
        patch(
            "sglang.multimodal_gen.runtime.layers.attention.layer.get_request_skip_softmax_params",
            return_value=None,
        ),
    ):
        out = layer.forward(q, k, v, seq_lens=seq_lens)
        assert out is sentinel
        assert len(seen) == 1
        assert seen[0]["layout"] == "varlen-dense"
        assert seen[0]["seq_lens"] == seq_lens
        assert seen[0]["uses_dense_impl"] is True

        # Custom preprocess_qkv must bypass _pipelined_ulysses and run sequential.
        layer.attn_impl = _CustomPreprocessImpl()
        with (
            patch(
                "sglang.multimodal_gen.runtime.layers.attention.layer._usp_input_all_to_all_varlen",
                side_effect=lambda qkv, sl, head_dim: qkv,
            ),
            patch(
                "sglang.multimodal_gen.runtime.layers.attention.layer._usp_output_all_to_all_varlen",
                side_effect=lambda o, sl, head_dim: o,
            ),
        ):
            out_seq = layer.forward(q, k, v, seq_lens=seq_lens)
        assert len(seen) == 1
        assert torch.equal(out_seq, q + 1.0)
