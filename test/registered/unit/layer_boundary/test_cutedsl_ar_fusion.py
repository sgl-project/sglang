from functools import partial
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from sglang.srt.layers.flashinfer_mnnvl_cutedsl import (
    FlashInferMNNVLCuteDSLARFusion,
)
from sglang.srt.layers.layer_boundary import (
    NORM_QUANT_READOUT,
    PLAIN_ADD,
    StageKind,
    UnreducedOutput,
    complete_owed,
)
from sglang.srt.layers.layer_boundary.contracts import BatchVariant
from sglang.srt.layers.layer_boundary.fusions.allreduce import (
    attn_input_fusions,
)
from sglang.srt.layers.layer_boundary.fusions.cutedsl import (
    CuteDSLFusion,
)
from sglang.srt.layers.layer_boundary.fusions.moe_finalize import MoeDeferredFinalize
from sglang.srt.layers.layer_boundary.prepare import _run_entry, _update_read
from sglang.srt.layers.layer_boundary.residual.stream import ResidualStream
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_forward, reset_context
from sglang.test.boundary_fixtures import prepare_input, stub_plan, stub_stage
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.communicator_patch import patch_communicator

register_cpu_ci(est_time=12, suite="base-a-test-cpu")

_MODULE = "sglang.srt.layers.layer_boundary.fusions.cutedsl"
_DECODE = SimpleNamespace(forward_mode=ForwardMode.DECODE, input_ids=torch.zeros(8))


def _communicator():
    comm = stub_plan()
    comm.terminal = False
    comm.fusions = CuteDSLFusion()
    comm.norm = RMSNorm(8, eps=1e-6)
    comm._attn_input_fusions = attn_input_fusions(comm)
    # Only the ordinary batches' attention input half, with these entries.
    comm.paths[BatchVariant.SEQUENCE_PARALLEL] = comm.paths[
        BatchVariant.INPUT_SCATTERED
    ] = comm.paths[BatchVariant.CONTEXT_PARALLEL] = None
    comm.paths[BatchVariant.ORDINARY] = SimpleNamespace(
        entry=SimpleNamespace(
            prepare=partial(
                _run_entry,
                is_plain_add=True,
                step=partial(
                    _update_read,
                    pre_move=None,
                    enters_stack=False,
                    read=NORM_QUANT_READOUT,
                    update=PLAIN_ADD,
                ),
                carried_fusions=comm._attn_input_fusions,
            ),
            input_move=None,
            declared_sum=None,
            attn_input_adapter=None,
        )
    )
    return comm


@pytest.fixture
def eligible():
    """Every shared gate open, so a case varies only the predicate it names."""
    with (
        patch.object(CuteDSLFusion, "_eligible", return_value=True),
        patch(
            f"{_MODULE}.get_exec",
            return_value=SimpleNamespace(
                comm=SimpleNamespace(enable_quant_communications=False)
            ),
        ),
    ):
        yield


def test_last_layer_consumes_but_does_not_skip_the_pending_all_reduce(eligible):
    """The last layer must fuse the reduction its predecessor skipped, or the
    unreduced output reaches the final norm; it must not skip its own."""
    last = _communicator()
    last.fusions.install(
        SimpleNamespace(
            all_reduce_residual_rms_norm=lambda *, local_contribution, residual, gamma: (
                local_contribution + 1,
                residual + 1,
            )
        ),
        defers_finalize=False,
    )
    hidden_states = UnreducedOutput(torch.zeros(8, 8))

    with (
        patch_communicator(
            "complete_owed",
            lambda *a, **k: pytest.fail("fell through to the unfused path"),
        ),
    ):
        out_hidden, _ = prepare_input(
            stub_stage(last, StageKind.ATTENTION),
            hidden_states,
            torch.zeros(8, 8),
            _DECODE,
        )

    assert torch.equal(out_hidden, torch.ones(8, 8))
    assert not last.fusions.can_defer_finalize(last, _DECODE)


def test_wrapper_passes_no_routed_scaling_factor_to_the_kernel():
    """The routed output is already scaled; forwarding the factor would scale
    DeepSeek's routed contribution twice."""
    calls = []
    wrapper = object.__new__(FlashInferMNNVLCuteDSLARFusion)
    wrapper.hidden_size, wrapper.device = 8, torch.device("cpu")
    wrapper.rms_epsilon, wrapper.weight_bias = 1e-6, 0.0
    wrapper.workspace = object()
    wrapper.supports = lambda m: True
    wrapper._patterns = SimpleNamespace(
        kARResidualRMSNorm=1, kMoEFinalizeARResidualRMSNorm=7
    )
    wrapper._allreduce_fusion = lambda **kwargs: calls.append(kwargs)
    x = torch.empty(4, 8, dtype=torch.bfloat16)
    wrapper.moe_finalize_all_reduce_rms_norm(
        routed_output=torch.empty(8, 8, dtype=torch.bfloat16),
        expert_weights=torch.empty(4, 2, dtype=torch.bfloat16),
        permuted_indices=torch.empty(4, 2, dtype=torch.int32),
        gated_shared_output=x,
        residual=x,
        gamma=torch.empty(8, dtype=torch.bfloat16),
    )
    wrapper.all_reduce_residual_rms_norm(
        local_contribution=x, residual=x, gamma=torch.empty(8, dtype=torch.bfloat16)
    )

    assert [call["pattern"] for call in calls] == [7, 1]
    assert all("routed_scaling_factor" not in call for call in calls)


def test_the_handoff_views_the_producer_storage():
    """The handoff is consumed in place by the next layer's kernel; a copy would
    cost the [M*top_k, hidden] round trip the fusion exists to save."""
    m, top_k = 3, 10
    gemm2_out = torch.empty(m * top_k + 4, 16, dtype=torch.bfloat16)
    expert_weights = torch.empty(m + 1, top_k, dtype=torch.bfloat16)
    permuted_indices = torch.empty(m + 1, top_k, dtype=torch.int32)
    handoff = MoeDeferredFinalize.from_flashinfer(
        SimpleNamespace(
            gemm2_out=gemm2_out,
            expert_weights=expert_weights,
            expanded_idx_to_permuted_idx=permuted_indices,
            top_k=top_k,
        ),
        gated_shared_output=torch.empty(m, 16, dtype=torch.bfloat16),
        m=m,
        reduce=lambda h: h,
    )

    assert handoff.routed_output.data_ptr() == gemm2_out.data_ptr()
    assert handoff.permuted_indices.data_ptr() == permuted_indices.data_ptr()
    assert tuple(handoff.expert_weights.shape) == (m, top_k)


def _handoff(finish):
    rows = torch.zeros(2, 8)
    return MoeDeferredFinalize(
        routed_output=rows,
        expert_weights=rows,
        permuted_indices=rows,
        gated_shared_output=rows,
        m=2,
        finish=finish,
    )


def test_its_producer_completes_a_handoff_for_any_other_reader():
    """Only the fused kernel reads the handoff's parts; everything else gets
    the MoE's own unfused tail, run once."""
    finished = torch.full((2, 8), 3.0)
    finish = MagicMock(return_value=finished)
    assert complete_owed(_handoff(finish)) is finished
    finish.assert_called_once_with()


def test_a_handoff_the_kernel_does_not_take_is_completed_then_normed():
    """The consumer asks only whether its own kernel takes the batch; when it
    does not, the handoff is completed and the input read as usual."""

    class AddNorm(torch.nn.Module):
        def forward(self, x, residual=None, post_residual_addition=None):
            residual.add_(x)
            return residual * 2, residual

    comm = _communicator()
    comm.norm = AddNorm()
    comm.fusions.service = SimpleNamespace(
        finalize=lambda **kw: pytest.fail("the kernel does not take this batch")
    )
    finish = MagicMock(return_value=torch.ones(2, 8))
    with (
        # A norm the kernel could fold in, on a batch it does not take.
        patch(f"{_MODULE}.fused_norm_gamma", return_value=torch.ones(8)),
        patch.object(CuteDSLFusion, "_finalize_eligible", return_value=False),
        patch.object(CuteDSLFusion, "_eligible", return_value=False),
    ):
        hidden, residual = prepare_input(
            stub_stage(comm, StageKind.ATTENTION),
            _handoff(finish),
            torch.full((2, 8), 2.0),
            _DECODE,
        )
    finish.assert_called_once_with()
    torch.testing.assert_close(residual.residual, torch.full((2, 8), 3.0))
    torch.testing.assert_close(hidden, torch.full((2, 8), 6.0))


def test_the_layer_stack_hands_a_handoff_only_to_a_final_norm_that_takes_it():
    for takes, completed in ((True, 0), (False, 1)):
        finish = MagicMock(return_value=torch.ones(2, 8))
        handoff = _handoff(finish)
        stream = ResidualStream(torch.zeros(2, 8))
        owed = stream.record(handoff, PLAIN_ADD)
        hidden, _ = stream.export(owed, takes_handoff=takes)
        assert finish.call_count == completed
        assert (hidden is handoff) == takes


def test_dual_stream_op_pins_the_deferral_off_under_a_deferring_caller():
    """The op's Tensor schema cannot carry a handoff; the dispatcher would raise
    "Unable to cast ... to Tensor"."""
    from sglang.srt.models.deepseek_v2 import (  # noqa: F401  (registers the op)
        dsv2_flashinfer_moe_dual_stream_graph,
    )

    class _DeferRecordingMoE:
        def forward_normal_dual_stream(self, hidden_states):
            self.seen_defer = get_forward().defer_moe_finalize
            return object() if self.seen_defer else hidden_states + 1

    reset_context()
    fusion = _DeferRecordingMoE()
    op = torch.ops.sglang.dsv2_flashinfer_moe_dual_stream_graph.default
    # The CUDA key runs the real schema while the stub keeps tensors on CPU.
    cuda_key = torch._C.DispatchKeySet(torch._C.DispatchKey.CUDA)
    with (
        get_forward().scoped(defer_moe_finalize=True),
        patch(
            "sglang.srt.models.deepseek_v2.get_tc_piecewise_forward_context",
            return_value=SimpleNamespace(moe_fusions={0: fusion}),
        ),
    ):
        out = op.redispatch(cuda_key, torch.zeros(4, 8), 0, False)
        assert get_forward().defer_moe_finalize is True

    assert fusion.seen_defer is False
    assert torch.equal(out, torch.ones(4, 8))


# (hidden_size, top_k, tp_size, HT routable), from the checkpoint configs of
# Qwen3.8, DeepSeek-V3 and GLM-5.3. False: the vectors per reduction shard are
# not a warp multiple at that width, which the kernel rejects.


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
