"""Push-plane provider selection, fallback, and terminal residual ownership."""

import sys
from functools import partial
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from sglang.srt.layers.aux_hidden_states import AuxHiddenStateList
from sglang.srt.layers.layer_boundary import (
    NORM_QUANT_READOUT,
    PLAIN_ADD,
    Layout,
    UnreducedOutput,
)
from sglang.srt.layers.layer_boundary.fusions import custom_all_reduce_fusion as custom
from sglang.srt.layers.layer_boundary.fusions.moe_finalize import MoeDeferredFinalize
from sglang.srt.layers.layer_boundary.prepare import _run_entry, _update_read
from sglang.srt.layers.layer_boundary.residual import batch as residual_batch
from sglang.srt.layers.layer_boundary.residual.stream import ResidualStream
from sglang.srt.layers.layernorm import GemmaRMSNorm
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _norm(dtype=torch.bfloat16):
    return GemmaRMSNorm(8, eps=1e-6).to(dtype=dtype)


def _handoff(finish=None):
    return MoeDeferredFinalize(
        routed_output=torch.ones(4, 8, dtype=torch.bfloat16),
        expert_weights=torch.ones(2, 2),
        permuted_indices=torch.arange(4, dtype=torch.int32).view(2, 2),
        gated_shared_output=torch.ones(2, 8, dtype=torch.bfloat16),
        m=2,
        finish=finish or Mock(return_value=torch.ones(2, 8, dtype=torch.bfloat16)),
    )


@pytest.fixture
def provider(monkeypatch):
    """Real provider decisions with GPU kernels and process state replaced."""
    from sglang.srt import batch_invariant_ops

    group = SimpleNamespace(ranks=[0, 1, 2, 3])
    gates = SimpleNamespace(invariant=False, scattered=False, quant_comm=False)
    parallel = SimpleNamespace(tp_size=4, attn_tp_size=4, tp_group=group)
    monkeypatch.setattr(custom, "get_parallel", lambda: parallel)
    monkeypatch.setattr(
        custom,
        "get_exec",
        lambda: SimpleNamespace(
            comm=SimpleNamespace(enable_quant_communications=gates.quant_comm)
        ),
    )
    monkeypatch.setattr(
        custom,
        "get_attn_tp_context",
        lambda: SimpleNamespace(input_scattered=gates.scattered),
    )
    monkeypatch.setattr(custom, "is_in_breakable_cuda_graph", lambda: False)
    monkeypatch.setattr(
        batch_invariant_ops, "is_batch_invariant_mode_enabled", lambda: gates.invariant
    )
    monkeypatch.setattr(custom, "can_fuse_all_reduce", lambda m, h: True)
    plain = Mock(return_value=(torch.ones(2, 8), torch.full((2, 8), 2.0)))
    finalize = Mock(return_value=(torch.ones(2, 8), torch.full((2, 8), 3.0)))
    monkeypatch.setattr(custom.ar_fusion, "all_reduce_residual_norm", plain)
    monkeypatch.setattr(
        custom.ar_fusion, "moe_finalize_all_reduce_residual_norm", finalize
    )
    rows = Layout(frozenset())
    plan = SimpleNamespace(
        norm=_norm(),
        terminal=False,
        incoming_residual_rows=rows,
        fused_input_rows=lambda batch: rows,
    )
    batch = SimpleNamespace(
        forward_mode=ForwardMode.DECODE,
        can_run_tbo=False,
        input_ids=torch.zeros(2),
    )
    return SimpleNamespace(
        fusion=custom.CustomAllReduceFusion(hidden_size=8, defers_finalize=True),
        plan=plan,
        batch=batch,
        group=group,
        parallel=parallel,
        gates=gates,
        plain=plain,
        finalize=finalize,
    )


# Each gate is a batch the push-plane kernel would reduce wrongly or nondeterministically.


def test_attention_dp_declines_ffn_input_fusion(provider):
    """The FFN input sum stays inside one attention-TP group; under attention DP
    the TP plane spans groups whose rows hold different requests."""
    provider.parallel.attn_tp_size = 2
    assert provider.fusion.ffn_input_fusions(provider.plan) == ()


def test_declined_sum_completes_once_before_normal_read(provider):
    p = provider
    p.batch.forward_mode = ForwardMode.EXTEND
    finish = Mock(return_value=torch.ones(2, 8, dtype=torch.bfloat16))
    owed = UnreducedOutput(
        torch.zeros(2, 8, dtype=torch.bfloat16),
        group=SimpleNamespace(all_reduce=finish, ranks=p.group.ranks),
    )
    residual = torch.full((2, 8), 2.0, dtype=torch.bfloat16)

    def read(x, residual=None, post_residual_addition=None):
        updated = x + residual
        return updated * 2, updated

    # Keep the provider and entry path, replacing only the ordinary norm.
    p.plan.norm.forward = read
    result, updated = _run_entry(
        owed,
        residual,
        p.batch,
        p.plan.norm,
        is_plain_add=True,
        step=partial(
            _update_read,
            pre_move=None,
            enters_stack=False,
            read=NORM_QUANT_READOUT,
            update=PLAIN_ADD,
        ),
        carried_fusions=p.fusion.attn_input_fusions(p.plan),
    )
    assert finish.call_count == 1
    torch.testing.assert_close(result, torch.full_like(residual, 6))
    torch.testing.assert_close(updated, torch.full_like(residual, 3))
    p.plain.assert_not_called()
    p.finalize.assert_not_called()


def test_final_norm_capture_owns_the_updated_residual(provider):
    p = provider
    p.fusion.final_norm_eps = p.plan.norm.variance_epsilon
    finish = Mock()
    stream = ResidualStream(torch.zeros(2, 8, dtype=torch.bfloat16))
    output = stream.record(_handoff(finish), PLAIN_ADD)
    p.batch.residual_stream = stream
    captures = AuxHiddenStateList()
    result = residual_batch.final_norm(
        output,
        p.batch,
        p.plan.norm,
        finalize_norm=p.fusion,
        capture=captures.capture,
    )
    normed, updated = p.finalize.return_value
    assert result is normed
    assert p.batch.residual_stream is None
    finish.assert_not_called()
    assert len(captures) == 1
    torch.testing.assert_close(captures[0], updated)
    updated.zero_()
    torch.testing.assert_close(captures[0], torch.full_like(updated, 3))


# The early release moves only when the finalize kernel releases its PDL dependents. It is the model's promise
# about the attention's first launch, so it must not reach the final norm, whose dependents nobody vouched for.


@pytest.mark.parametrize("early_release", [False, True])
def test_early_release_reaches_only_the_attention_input_finalize(
    provider, early_release
):
    p = provider
    fusion = custom.CustomAllReduceFusion(
        hidden_size=8, defers_finalize=True, finalize_early_release=early_release
    )
    residual = torch.zeros(2, 8, dtype=torch.bfloat16)
    finalize_add_norm = fusion.attn_input_fusions(p.plan)[0]
    assert finalize_add_norm(_handoff(), residual, p.batch, None) is not None
    assert p.finalize.call_args.kwargs["early_release"] is early_release

    fusion.final_norm_eps = p.plan.norm.variance_epsilon
    fusion.finalize(_handoff(), residual, p.plan.norm.gemma_weight)
    assert p.finalize.call_args.kwargs["early_release"] is False


def test_early_release_defaults_off(provider):
    p = provider
    assert p.fusion.finalize_early_release is False
    residual = torch.zeros(2, 8, dtype=torch.bfloat16)
    p.fusion.attn_input_fusions(p.plan)[0](_handoff(), residual, p.batch, None)
    assert p.finalize.call_args.kwargs["early_release"] is False


@pytest.mark.parametrize("early_release", [None, False, True])
def test_early_release_selects_the_kernel_instance(monkeypatch, early_release):
    """The custom op takes the flag (default off) and the thin op compiles it into the kernel right after
    ``two_shot``, where the host entry's template expects it."""
    import inspect

    from sglang.kernels.ops.communication.fused_all_reduce import push
    from sglang.srt.layers.communication import ar_fusion

    # The op is registered for CUDA tensors only: check its schema and the fake's signature, then run its body.
    op = ar_fusion.moe_finalize_all_reduce_residual_norm.__wrapped__
    schema = str(
        torch.ops.sglang.push_moe_finalize_all_reduce_residual_norm.default._schema
    )
    assert "bool early_release=False" in schema, schema
    assert list(inspect.signature(ar_fusion._moe_residual_norm_fake).parameters) == (
        list(inspect.signature(op).parameters)
    )

    comm = SimpleNamespace(world_size=4)
    module = Mock()
    load = Mock(return_value=module)
    monkeypatch.setattr(push, "_module", load)
    monkeypatch.setattr(ar_fusion._COMMS, "get", lambda world_size: comm)
    rows, hidden, top_k = 2, 6144, 4
    residual = torch.zeros(rows, hidden, dtype=torch.bfloat16)
    weights = torch.ones(rows, top_k)
    kwargs = {} if early_release is None else {"early_release": early_release}
    out, residual_out = op(
        world_size=4,
        gemm2_out=torch.zeros(rows * top_k, hidden, dtype=torch.bfloat16),
        expanded_idx_to_permuted_idx=torch.arange(rows * top_k, dtype=torch.int32),
        expert_weights=weights,
        shared_output=None,
        residual=residual,
        norm_weight=torch.ones(hidden, dtype=torch.bfloat16),
        eps=1e-6,
        **kwargs,
    )
    assert out.shape == residual_out.shape == residual.shape
    assert load.call_args.args == (
        "residual_rms_norm",
        "moe_finalize_all_reduce_residual_norm",
        4,
        hidden,
        ar_fusion.get_cluster_size(hidden),
        False,  # two_shot: 2 rows
        bool(early_release),
        top_k,
        weights.dtype,
    )
    module.run.assert_called_once()


@pytest.mark.parametrize("early_release", [False, True])
def test_early_release_reaches_the_mxfp8_attention_input_finalize(
    provider, monkeypatch, early_release
):
    """With an MXFP8 attention input the same boundary runs the ``_mxfp8`` finalize; the flag follows it there."""
    p = provider
    quantized = torch.zeros(2, 8, dtype=torch.uint8)
    scales = torch.zeros(128 * 8 // 32, dtype=torch.uint8)
    residual_out = torch.full((2, 8), 3.0)
    mxfp8 = Mock(return_value=(quantized, scales, residual_out))
    monkeypatch.setattr(
        custom.ar_fusion, "moe_finalize_all_reduce_residual_norm_mxfp8", mxfp8
    )
    fusion = custom.CustomAllReduceFusion(
        hidden_size=8,
        defers_finalize=True,
        attn_input_mxfp8=True,
        finalize_early_release=early_release,
    )
    residual = torch.zeros(2, 8, dtype=torch.bfloat16)
    read, updated = fusion.attn_input_fusions(p.plan)[0](
        _handoff(), residual, p.batch, None
    )
    assert isinstance(read, custom.Mxfp8SwizzledInput)
    assert updated is residual_out
    assert mxfp8.call_args.kwargs["early_release"] is early_release
    p.finalize.assert_not_called()

    # the final norm stays bf16 and never releases early
    fusion.final_norm_eps = p.plan.norm.variance_epsilon
    fusion.finalize(_handoff(), residual, p.plan.norm.gemma_weight)
    assert p.finalize.call_args.kwargs["early_release"] is False
    assert mxfp8.call_count == 1


@pytest.mark.parametrize("early_release", [None, False, True])
def test_early_release_selects_the_mxfp8_kernel_instance(monkeypatch, early_release):
    """As ``test_early_release_selects_the_kernel_instance``, for the MXFP8 op and its host entry."""
    import inspect

    from sglang.kernels.ops.communication.fused_all_reduce import push
    from sglang.srt.layers.communication import ar_fusion

    op = ar_fusion.moe_finalize_all_reduce_residual_norm_mxfp8.__wrapped__
    schema = str(
        torch.ops.sglang.push_moe_finalize_all_reduce_residual_norm_mxfp8.default._schema
    )
    assert "bool early_release=False" in schema, schema
    assert list(
        inspect.signature(ar_fusion._moe_residual_norm_mxfp8_fake).parameters
    ) == list(inspect.signature(op).parameters)

    comm = SimpleNamespace(world_size=4)
    module = Mock()
    load = Mock(return_value=module)
    monkeypatch.setattr(push, "_module", load)
    monkeypatch.setattr(ar_fusion._COMMS, "get", lambda world_size: comm)
    rows, hidden, top_k = 2, 6144, 4
    residual = torch.zeros(rows, hidden, dtype=torch.bfloat16)
    weights = torch.ones(rows, top_k)
    kwargs = {} if early_release is None else {"early_release": early_release}
    quantized, scales, residual_out = op(
        world_size=4,
        gemm2_out=torch.zeros(rows * top_k, hidden, dtype=torch.bfloat16),
        expanded_idx_to_permuted_idx=torch.arange(rows * top_k, dtype=torch.int32),
        expert_weights=weights,
        shared_output=None,
        residual=residual,
        norm_weight=torch.ones(hidden, dtype=torch.bfloat16),
        eps=1e-6,
        **kwargs,
    )
    assert quantized.shape == residual_out.shape == residual.shape
    assert scales.shape == (128 * hidden // 32,)
    assert load.call_args.args == (
        "residual_rms_norm",
        "moe_finalize_all_reduce_residual_norm_mxfp8",
        4,
        hidden,
        ar_fusion.get_cluster_size(hidden),
        False,  # two_shot: 2 rows
        bool(early_release),
        top_k,
        weights.dtype,
    )
    module.run.assert_called_once()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
