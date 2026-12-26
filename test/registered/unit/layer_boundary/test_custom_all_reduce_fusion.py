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

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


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


def test_mxfp8_publish_and_oproj_push_scope_cleanup(monkeypatch):
    from sglang.srt.layers.quantization.mxfp8_input import take_mxfp8_input

    normed = torch.zeros(2, 8, dtype=torch.bfloat16)
    quant = torch.ones(2, 8, dtype=torch.float8_e4m3fn)
    scales = torch.ones(2, 1, dtype=torch.uint8)
    out, _ = custom._publish_mxfp8((normed, torch.zeros_like(normed), quant, scales))
    accepting = SimpleNamespace(
        quant_method=SimpleNamespace(
            use_mxfp8=True,
            use_marlin=False,
            mxfp8_dense_backend=SimpleNamespace(
                is_flashinfer_cutlass=lambda: True,
                is_flashinfer_cutedsl=lambda: False,
            ),
        )
    )
    taken = take_mxfp8_input(out, accepting)
    assert taken.data is quant and taken.scales is scales
    assert take_mxfp8_input(out, SimpleNamespace()) is out

    fusion = custom.CustomAllReduceFusion(hidden_size=8, defers_finalize=False)
    pushed = torch.ones(2, 8, dtype=torch.bfloat16)
    keep = (torch.zeros(2, 8),)
    monkeypatch.setattr(
        custom, "_oproj_push_with_keepalive", lambda o_proj, x: (pushed, keep)
    )
    monkeypatch.setattr(
        custom, "select_mxfp8_small_m_push_config", lambda m, n, k: (8, 8, 2, 1)
    )
    monkeypatch.setattr(custom, "get_parallel", lambda: SimpleNamespace(tp_size=8))
    fake_oproj = SimpleNamespace(weight=SimpleNamespace(shape=(6144, 2048)))
    attn = SimpleNamespace(o_proj_push=None)

    with pytest.raises(RuntimeError, match="no FFN-input boundary took"):
        with fusion.oproj_push_scope(attn, fake_oproj):
            attn.o_proj_push(torch.zeros(2, 8))
    assert attn.o_proj_push is None and fusion._oproj_pushed is None


def test_select_mxfp8_small_m_push_config_and_multinode_gates(provider, monkeypatch):
    from sglang.kernels.ops.gemm.mxfp8_small_m_gemm_push_sm100 import (
        select_mxfp8_small_m_push_config,
    )
    from sglang.srt.layers.linear import RowParallelLinear

    for m, expected in (
        (0, None),
        (8, (8, 8, 2, 1)),
        (16, (16, 8, 2, 1)),
        (32, (32, 8, 1, 1)),
        (64, (64, 6, 1, 1)),
        (65, None),
    ):
        assert select_mxfp8_small_m_push_config(m, 6144, 2048) == expected
    assert select_mxfp8_small_m_push_config(8, 4096, 2048) is None

    p = provider
    p.parallel.tp_size = 8
    p.parallel.attn_tp_size = 8
    p.fusion = custom.CustomAllReduceFusion(
        hidden_size=6144, defers_finalize=True, max_rows=28, multinode_max_rows=64
    )
    monkeypatch.setattr(custom.ar_fusion, "get_registered_comm", lambda tp: object())
    fake_oproj = Mock(
        spec=RowParallelLinear, weight=SimpleNamespace(shape=(6144, 2048))
    )

    for multinode, rows, use_mxfp8, expected in (
        (False, 28, True, True),
        (False, 29, True, False),
        (True, 64, True, True),
        (True, 65, True, False),
        (True, 16, False, False),
    ):
        p.batch.input_ids = torch.zeros(rows)
        monkeypatch.setattr(
            custom, "is_fused_all_reduce_multinode", lambda b=multinode: b
        )
        monkeypatch.setattr(
            custom, "_uses_small_m_mxfp8_oproj_push", lambda op, m, b=use_mxfp8: b
        )
        assert p.fusion.ffn_input_takes_push(p.plan, p.batch, fake_oproj) is expected


@pytest.mark.parametrize(
    "is_sm100,device_sm,tp_size,attn_cp_size,pp_size,dp_attn,a2a_none,expected",
    [
        (True, 103, 8, 1, 1, False, True, True),
        (True, 100, 8, 1, 1, False, True, True),
        (False, 90, 8, 1, 1, False, True, False),
        (True, 103, 1, 1, 1, False, True, False),
        (True, 103, 8, 8, 1, False, True, False),
        (True, 103, 8, 1, 2, False, True, False),
        (True, 103, 8, 1, 1, True, True, False),
        (True, 103, 8, 1, 1, False, False, False),
    ],
)
def test_glm5_uses_push_ar_fusion_default_gates(
    monkeypatch,
    is_sm100,
    device_sm,
    tp_size,
    attn_cp_size,
    pp_size,
    dp_attn,
    a2a_none,
    expected,
):
    from sglang.srt.models import glm5_next
    from sglang.srt.runtime_context import get_parallel, override_platform

    monkeypatch.setattr(custom, "is_cuda", lambda: True)
    monkeypatch.setattr(custom, "is_dp_attention_enabled", lambda: dp_attn)
    monkeypatch.setattr(custom, "is_dense_ffn_fully_dp", lambda: False)
    monkeypatch.setattr(
        custom, "get_moe_a2a_backend", lambda: SimpleNamespace(is_none=lambda: a2a_none)
    )
    monkeypatch.setattr(
        glm5_next,
        "get_context",
        lambda: SimpleNamespace(is_config_namespace_published=lambda n: n == "exec"),
    )
    monkeypatch.setattr(
        glm5_next,
        "get_exec",
        lambda: SimpleNamespace(
            comm=SimpleNamespace(
                disable_custom_all_reduce=False,
                enforce_disable_flashinfer_allreduce_fusion=False,
            )
        ),
    )
    with (
        override_platform(is_sm100=is_sm100, device_sm=device_sm),
        get_parallel().override(
            tp_size=tp_size,
            attn_tp_size=1 if dp_attn else tp_size,
            attn_cp_size=attn_cp_size,
            pp_size=pp_size,
        ),
    ):
        assert glm5_next._uses_push_ar_fusion() is expected


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
