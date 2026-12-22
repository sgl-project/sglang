from unittest import mock

import torch
import triton

from sglang.test.ci.ci_register import register_cpu_ci

with mock.patch.object(
    triton, "autotune", lambda *args, **kwargs: lambda function: function
):
    from sglang.kernels.ops.mamba.triton_ops import ssd_combined

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def test_ssd_state_reshape_uses_storage_preserving_tensor_views():
    assert not hasattr(ssd_combined, "rearrange")

    batch, seqlen, nheads, headdim, dstate = 2, 4, 2, 3, 5
    chunk_size = 2
    chunk_states = torch.randn(batch, 2, nheads, headdim, dstate)
    initial_states = torch.randn(batch, nheads, headdim, dstate)
    seen = {}

    def fake_state_passing(states, dA_cumsum, **kwargs):
        del dA_cumsum
        seen["shape"] = states.shape
        seen["ptr"] = states.untyped_storage().data_ptr()
        seen["initial_shape"] = kwargs["initial_states"].shape
        seen["initial_ptr"] = kwargs["initial_states"].untyped_storage().data_ptr()
        return states, states[:, -1]

    with (
        mock.patch.object(
            ssd_combined,
            "_chunk_cumsum_fwd",
            return_value=(
                torch.empty(batch, nheads, 2, chunk_size),
                torch.empty(batch, nheads, 2, chunk_size),
            ),
        ),
        mock.patch.object(ssd_combined, "_chunk_state_fwd", return_value=chunk_states),
        mock.patch.object(
            ssd_combined, "_state_passing_fwd", side_effect=fake_state_passing
        ),
        mock.patch.object(ssd_combined, "_bmm_chunk_fwd", return_value=torch.empty(1)),
        mock.patch.object(
            ssd_combined,
            "_chunk_scan_fwd",
            side_effect=lambda cb, x, *args, **kwargs: x,
        ),
    ):
        result = ssd_combined._mamba_chunk_scan_combined_fwd(
            x=torch.randn(batch, seqlen, nheads, headdim),
            dt=torch.randn(batch, seqlen, nheads),
            A=torch.randn(nheads),
            B=torch.randn(batch, seqlen, 1, dstate),
            C=torch.randn(batch, seqlen, 1, dstate),
            chunk_size=chunk_size,
            initial_states=initial_states,
        )

    assert seen["shape"] == (batch, 2, nheads, headdim * dstate)
    assert seen["ptr"] == chunk_states.untyped_storage().data_ptr()
    assert seen["initial_shape"] == (batch, nheads, headdim * dstate)
    assert seen["initial_ptr"] == initial_states.untyped_storage().data_ptr()
    assert result[3].shape == chunk_states.shape
    assert result[4].shape == (batch, nheads, headdim, dstate)


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__]))
