"""A verify extension may commit the accepted recurrent state itself - CPU only.

After a tree verify the hybrid backend scatters the accepted step's snapshots
into the state pool. An extension that keeps its own per-step records
(``LinearAttnVerifyExtension.commit_state``) replaces the recurrent-state
scatter only: the conv windows still come from the snapshots, and a commit
that also tracks prefix-cache states reads the snapshots as before.
"""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch

from sglang.srt.layers.attention import hybrid_linear_attn_backend as module
from sglang.srt.layers.attention.linear.verify_extension import (
    LinearAttnVerifyExtension,
)
from sglang.srt.layers.attention.mamba.mamba2_metadata import ForwardStateSlots
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


@pytest.mark.parametrize(
    "has_extension,has_parent,handled,tracking",
    [
        (False, True, False, False),
        (True, False, True, False),
        (True, True, False, False),
        (True, True, True, False),
        (True, True, True, True),
    ],
)
def test_state_commit_only_replaces_ssm_scatter(
    has_extension, has_parent, handled, tracking
):
    state = torch.zeros(2, 4, 3, 8, 8)
    slots = torch.tensor([3, 1], dtype=torch.int32)
    rows = torch.tensor([1, 0, 2], dtype=torch.int32)
    parents = torch.zeros(3, 8, dtype=torch.int32) if has_parent else None
    steps = torch.tensor([3, 5], dtype=torch.int32)
    extension = (
        SimpleNamespace(commit_state=Mock(return_value=handled))
        if has_extension
        else None
    )
    cache = SimpleNamespace(temporal=state, intermediate_ssm=object())
    linear = SimpleNamespace(
        forward_metadata=SimpleNamespace(retrieve_parent_token=parents),
        state_pool=SimpleNamespace(
            get_speculative_mamba2_params_all_layers=lambda: cache,
            replayssm_is_kda=False,
            replayssm_cache_base=None,
        ),
        verify_extension=extension,
        verify_intermediate_state_indices=rows,
        accept_lens_pool=None,
    )
    backend = module.HybridLinearAttnBackend.__new__(module.HybridLinearAttnBackend)
    backend.linear_attn_backend = linear
    backend._update_ple_state_after_mtp_verify = Mock()
    track = slots if tracking else None
    with (
        patch.object(module, "pp_spec_stable_rows_enabled", return_value=False),
        patch.object(module, "scatter_mamba_states_after_mtp_verify") as scatter,
    ):
        backend.update_mamba_state_after_mtp_verify(
            steps,
            track,
            steps if tracking else None,
            None,
            state_slots=ForwardStateSlots(working=slots, track=track),
        )
    called = has_extension and has_parent and not tracking
    if has_extension:
        assert extension.commit_state.call_count == int(called)
        if called:
            args = extension.commit_state.call_args.args
            assert args[0] is state
            # The requests' state slots, their rows of the per-step pool, the
            # accepted steps and this verify's tree links.
            expected = (slots, rows[:2], steps, parents[:2])
            for actual, wanted in zip(args[1:], expected):
                torch.testing.assert_close(actual, wanted)
    assert scatter.call_args.kwargs["skip_ssm"] is (called and handled)
    assert scatter.call_args.args[:1] == (cache,)
    backend._update_ple_state_after_mtp_verify.assert_called_once()


def test_backend_without_per_step_rows_keeps_snapshot_commits():
    """Only a backend that resolves per-step pool rows (GDN) offers the
    commit to its extension."""
    extension = SimpleNamespace(commit_state=Mock(return_value=True))
    cache = SimpleNamespace(temporal=torch.zeros(1), intermediate_ssm=object())
    linear = SimpleNamespace(
        forward_metadata=SimpleNamespace(
            retrieve_parent_token=torch.zeros(1, 4, dtype=torch.int32)
        ),
        state_pool=SimpleNamespace(
            get_speculative_mamba2_params_all_layers=lambda: cache,
            replayssm_is_kda=False,
            replayssm_cache_base=None,
        ),
        verify_extension=extension,
        accept_lens_pool=None,
    )
    backend = module.HybridLinearAttnBackend.__new__(module.HybridLinearAttnBackend)
    backend.linear_attn_backend = linear
    backend._update_ple_state_after_mtp_verify = Mock()
    steps = torch.tensor([1], dtype=torch.int32)
    with (
        patch.object(module, "pp_spec_stable_rows_enabled", return_value=False),
        patch.object(module, "scatter_mamba_states_after_mtp_verify") as scatter,
    ):
        backend.update_mamba_state_after_mtp_verify(
            steps,
            None,
            None,
            None,
            state_slots=ForwardStateSlots(working=torch.tensor([0])),
        )
    extension.commit_state.assert_not_called()
    assert scatter.call_args.kwargs["skip_ssm"] is False


def test_default_extension_keeps_snapshot_commits():
    assert (
        LinearAttnVerifyExtension().commit_state(None, None, None, None, None) is False
    )
