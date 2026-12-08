"""Host-side decisions of ``SGLANG_MINIMAX_M3_LOW_BATCH_ATTN_AR``: the one-shot
Lamport kernel is tried first at the FFN input, and every batch it declines
reaches the push-plane kernel untouched."""

import logging
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from sglang.srt import runtime_context
from sglang.srt.environ import envs
from sglang.srt.layers import flashinfer_comm_fusion
from sglang.srt.layers.layer_boundary import Layout, SumGroup
from sglang.srt.layers.layer_boundary.fusions import custom_all_reduce_fusion as custom
from sglang.srt.layers.layernorm import GemmaRMSNorm
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models.minimax_common.nvidia import low_batch_attn_ar as ar
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

SWITCH = envs.SGLANG_MINIMAX_M3_LOW_BATCH_ATTN_AR
HIDDEN = 8


def _rows(rows=2, dtype=torch.bfloat16):
    return (
        torch.ones(rows, HIDDEN, dtype=dtype),
        torch.full((rows, HIDDEN), 2.0, dtype=dtype),
    )


@pytest.fixture(autouse=True)
def fresh_module(monkeypatch):
    monkeypatch.setattr(ar, "_manager", None)
    monkeypatch.setattr(ar, "_announced", False)


@pytest.fixture
def comm(monkeypatch):
    """A ready workspace and a recording FlashInfer comm module."""
    fake = SimpleNamespace(
        AllReduceFusionPattern=SimpleNamespace(kARResidualRMSNorm="ar_res_norm"),
        allreduce_fusion=Mock(),
    )
    monkeypatch.setattr(flashinfer_comm_fusion, "_flashinfer_comm", fake)
    manager = SimpleNamespace(initialized=True, backend="mnnvl", workspace=object())
    monkeypatch.setattr(ar, "_manager", manager)
    return SimpleNamespace(module=fake, manager=manager)


@pytest.fixture
def provider(monkeypatch):
    """Real provider decisions with GPU kernels and process state replaced."""
    from sglang.srt import batch_invariant_ops

    group = SimpleNamespace(ranks=[0, 1, 2, 3])
    parallel = SimpleNamespace(tp_size=4, attn_tp_size=4, tp_group=group)
    monkeypatch.setattr(custom, "get_parallel", lambda: parallel)
    monkeypatch.setattr(
        custom,
        "get_exec",
        lambda: SimpleNamespace(
            comm=SimpleNamespace(enable_quant_communications=False)
        ),
    )
    monkeypatch.setattr(
        custom, "get_attn_tp_context", lambda: SimpleNamespace(input_scattered=False)
    )
    monkeypatch.setattr(custom, "is_in_breakable_cuda_graph", lambda: False)
    monkeypatch.setattr(
        batch_invariant_ops, "is_batch_invariant_mode_enabled", lambda: False
    )
    monkeypatch.setattr(custom, "can_fuse_all_reduce", lambda m, h: True)
    push = Mock(return_value=("push_norm", "push_residual"))
    monkeypatch.setattr(custom.ar_fusion, "all_reduce_residual_norm", push)
    rows = Layout(frozenset())
    plan = SimpleNamespace(
        norm=GemmaRMSNorm(HIDDEN, eps=1e-6).to(dtype=torch.bfloat16),
        terminal=False,
        incoming_residual_rows=rows,
        fused_input_rows=lambda batch: rows,
    )
    batch = SimpleNamespace(
        forward_mode=ForwardMode.DECODE, can_run_tbo=False, input_ids=torch.zeros(2)
    )
    return SimpleNamespace(plan=plan, batch=batch, parallel=parallel, push=push)


def _first_taken(fusions, hidden_states, residual, batch):
    """What the boundary does with an ordered candidate list."""
    for fused in fusions:
        result = fused.run(hidden_states, residual, batch)
        if result is not None:
            return result
    return None


def test_switch_is_off_by_default():
    assert SWITCH.get() == ""
    assert not envs.SGLANG_MINIMAX_M3_LOW_BATCH_ATTN_AR_COMPARE.get()
    assert ar.backend() == ""
    fusion = ar.push_plane_fusion(hidden_size=HIDDEN, defers_finalize=True)
    assert type(fusion) is custom.CustomAllReduceFusion
    assert fusion.defers_finalize
    assert ar.prepare(HIDDEN) is False
    assert ar._manager is None


def test_unknown_backend_is_refused():
    with SWITCH.override("nccl"), pytest.raises(ValueError):
        ar.push_plane_fusion(hidden_size=HIDDEN, defers_finalize=False)


def test_lamport_is_tried_before_the_push_plane(provider, comm):
    with SWITCH.override("mnnvl"):
        fusion = ar.push_plane_fusion(hidden_size=HIDDEN, defers_finalize=False)
    assert isinstance(fusion, ar.LamportFfnInputFusion)
    assert isinstance(fusion, custom.CustomAllReduceFusion)
    fusions = fusion.ffn_input_fusions(provider.plan)
    assert [f.completes for f in fusions] == [SumGroup.ATTN_TP] * 2
    hidden_states, residual = _rows()
    norm_out, residual_out = _first_taken(
        fusions, hidden_states, residual, provider.batch
    )
    assert norm_out.shape == hidden_states.shape
    assert residual_out.shape == residual.shape
    provider.push.assert_not_called()
    kwargs = comm.module.allreduce_fusion.call_args.kwargs
    assert kwargs["input"] is hidden_states
    assert kwargs["residual_in"] is residual
    assert kwargs["workspace"] is comm.manager.workspace
    assert kwargs["pattern"] == "ar_res_norm"
    assert kwargs["use_oneshot"] is True and kwargs["launch_with_pdl"] is True
    assert kwargs["rms_eps"] == provider.plan.norm.variance_epsilon
    assert "fp32_acc" not in kwargs


def test_trtllm_accumulates_in_fp32(comm):
    comm.manager.backend = "trtllm"
    hidden_states, residual = _rows()
    assert ar.run(hidden_states, residual, torch.ones(HIDDEN).bfloat16(), 1e-6)
    assert comm.module.allreduce_fusion.call_args.kwargs["fp32_acc"] is True


def test_attention_dp_keeps_no_ffn_input_fusion(provider):
    provider.parallel.attn_tp_size = 2
    with SWITCH.override("mnnvl"):
        fusion = ar.push_plane_fusion(hidden_size=HIDDEN, defers_finalize=False)
    assert fusion.ffn_input_fusions(provider.plan) == ()


def test_declined_batches_reach_the_push_plane(provider, comm):
    with SWITCH.override("mnnvl"):
        fusion = ar.push_plane_fusion(hidden_size=HIDDEN, defers_finalize=False)
    fusions = fusion.ffn_input_fusions(provider.plan)
    declined = (
        _rows(ar.MAX_ROWS + 1),
        _rows(dtype=torch.float32),
        tuple(t.t().contiguous().t() for t in _rows()),
    )
    for hidden_states, residual in declined:
        provider.push.reset_mock()
        result = _first_taken(fusions, hidden_states, residual, provider.batch)
        if hidden_states.dtype == torch.bfloat16:
            assert result == ("push_norm", "push_residual")
            assert provider.push.call_args.kwargs["partial"] is hidden_states
        else:
            assert result is None  # the push plane takes BF16 only
    comm.module.allreduce_fusion.assert_not_called()


def test_prefill_batches_are_not_taken(provider, comm):
    provider.batch.forward_mode = ForwardMode.EXTEND
    with SWITCH.override("mnnvl"):
        fusion = ar.push_plane_fusion(hidden_size=HIDDEN, defers_finalize=False)
    hidden_states, residual = _rows()
    fusions = fusion.ffn_input_fusions(provider.plan)
    assert _first_taken(fusions, hidden_states, residual, provider.batch) is None
    comm.module.allreduce_fusion.assert_not_called()
    provider.push.assert_not_called()


def test_without_a_workspace_the_push_plane_keeps_the_boundary(provider):
    with SWITCH.override("mnnvl"):
        fusion = ar.push_plane_fusion(hidden_size=HIDDEN, defers_finalize=False)
    hidden_states, residual = _rows()
    fusions = fusion.ffn_input_fusions(provider.plan)
    result = _first_taken(fusions, hidden_states, residual, provider.batch)
    assert result == ("push_norm", "push_residual")


def test_first_run_is_logged_once(comm, caplog):
    hidden_states, residual = _rows()
    gamma = torch.ones(HIDDEN).bfloat16()
    with caplog.at_level(logging.INFO, logger=ar.logger.name):
        ar.run(hidden_states, residual, gamma, 1e-6)
        ar.run(hidden_states, residual, gamma, 1e-6)
    lines = [r.getMessage() for r in caplog.records]
    assert len(lines) == 1 and "one-shot mnnvl kernel" in lines[0]
    assert comm.module.allreduce_fusion.call_count == 2


def test_prepare_builds_its_own_one_shot_workspace(monkeypatch):
    built = []

    class Manager:
        initialized = False
        backend = None

        def initialize(self, **kwargs):
            built.append(kwargs)
            self.initialized, self.backend = True, kwargs["backend"]

    group = SimpleNamespace(
        world_size=4, rank_in_group=1, cpu_group="cpu", device_group="device"
    )
    monkeypatch.setattr(flashinfer_comm_fusion, "FlashInferWorkspaceManager", Manager)
    monkeypatch.setattr(
        runtime_context, "get_parallel", lambda: SimpleNamespace(tp_group=group)
    )
    with SWITCH.override("mnnvl"):
        assert ar.prepare(6144) is True
        assert ar.prepare(6144) is True  # kept
    (kwargs,) = built
    assert kwargs["world_size"] == 4 and kwargs["rank"] == 1
    assert kwargs["max_token_num"] == ar.MAX_ROWS and kwargs["hidden_dim"] == 6144
    assert kwargs["backend"] == "mnnvl" and kwargs["use_oneshot"] is True
    assert kwargs["device_group"] == "device" and kwargs["cpu_group"] == "cpu"

    monkeypatch.setattr(ar, "_manager", None)
    group.world_size = 1
    with SWITCH.override("mnnvl"):
        assert ar.prepare(6144) is False


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
