# SPDX-License-Identifier: Apache-2.0

from unittest.mock import patch

import torch

from sglang.multimodal_gen.runtime.distributed.device_communicators.ipc_a2a_multi import (
    IpcA2AMultiState,
)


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
    assert len(set(plans)) == 1
    plan = plans[0]
    assert plan.group_sizes == (1,) * 6
    assert plan.s_local == max(seq_lens)
    assert plan.rows(0) == sum(seq_lens)
    assert [plan.out_rows_for(r) for r in range(4)] == list(seq_lens)
    assert [plan.shard_row(0, r) for r in range(4)] == [0, 28807, 57613, 86419]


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
