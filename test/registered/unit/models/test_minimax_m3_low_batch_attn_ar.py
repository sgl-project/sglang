"""Host-side decisions of ``SGLANG_MINIMAX_M3_LOW_BATCH_ATTN_AR``: the one-shot
Lamport kernel is tried first at the FFN input, and every batch it declines
reaches the push-plane kernel untouched."""

import logging
import multiprocessing
import os
import sys
import tempfile
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from sglang.srt.distributed import parallel_state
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
_REAL_RESOLVE_BACKEND = flashinfer_comm_fusion._resolve_backend


def _rows(rows=2, dtype=torch.bfloat16):
    return (
        torch.ones(rows, HIDDEN, dtype=dtype),
        torch.full((rows, HIDDEN), 2.0, dtype=dtype),
    )


def _exec(enforce_disable=False):
    return SimpleNamespace(
        comm=SimpleNamespace(
            enforce_disable_flashinfer_allreduce_fusion=enforce_disable
        )
    )


@pytest.fixture(autouse=True)
def fresh_module(monkeypatch):
    monkeypatch.setattr(ar, "_manager", None)
    monkeypatch.setattr(ar, "_backend", None)
    monkeypatch.setattr(ar, "_announced", False)
    monkeypatch.setattr(ar, "get_exec", lambda: _exec())
    monkeypatch.setattr(
        flashinfer_comm_fusion, "_flashinfer_allreduce_unavailable", False
    )


class _Manager:
    """FlashInferWorkspaceManager stand-in; ``fails`` builds no workspace and
    marks FlashInfer all-reduce unavailable, as the real one does."""

    fails = False

    def __init__(self):
        self.initialized, self.backend, self.workspace = False, None, None
        self.built, self.cleaned = [], False

    def initialize(self, **kwargs):
        self.built.append(kwargs)
        if self.fails:
            flashinfer_comm_fusion._flashinfer_allreduce_unavailable = True
            return
        self.initialized, self.backend = True, kwargs["backend"]
        self.workspace = object()

    def cleanup(self):
        self.cleaned = True
        self.initialized, self.workspace = False, None


@pytest.fixture
def tp4(monkeypatch):
    """A one-node TP4 group of which this process is rank 1; the backend and
    readiness votes return this rank's own answer, and every manager built is
    kept."""
    group = SimpleNamespace(
        world_size=4, rank_in_group=1, cpu_group="cpu", device_group="device"
    )
    managers = []

    def manager():
        managers.append(_Manager())
        return managers[-1]

    monkeypatch.setattr(ar, "get_parallel", lambda: SimpleNamespace(tp_group=group))
    monkeypatch.setattr(
        parallel_state, "in_the_same_node_as", lambda pg, source_rank=0: [True] * 4
    )
    monkeypatch.setattr(flashinfer_comm_fusion, "FlashInferWorkspaceManager", manager)
    monkeypatch.setattr(
        flashinfer_comm_fusion, "_resolve_backend", lambda name, is_multi_node: name
    )
    votes = []
    monkeypatch.setattr(
        torch.distributed,
        "all_reduce",
        lambda t, op=None, group=None: votes.append((t.tolist(), op, group)),
    )
    return SimpleNamespace(group=group, managers=managers, votes=votes)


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


def test_prepare_builds_its_own_one_shot_workspace(monkeypatch, tp4):
    with SWITCH.override("mnnvl"):
        assert ar.prepare(6144) is True
        assert ar.prepare(6144) is True  # kept
    (manager,) = tp4.managers
    assert ar._manager is manager
    (kwargs,) = manager.built
    assert kwargs["world_size"] == 4 and kwargs["rank"] == 1
    assert kwargs["max_token_num"] == ar.MAX_ROWS and kwargs["hidden_dim"] == 6144
    assert kwargs["backend"] == "mnnvl" and kwargs["use_oneshot"] is True
    assert kwargs["device_group"] == "device" and kwargs["cpu_group"] == "cpu"
    mnnvl = ar.BACKENDS.index("mnnvl")
    assert tp4.votes == [
        ([1, mnnvl, -mnnvl], torch.distributed.ReduceOp.MIN, "cpu"),
        ([1], torch.distributed.ReduceOp.MIN, "cpu"),
    ]

    monkeypatch.setattr(ar, "_manager", None)
    tp4.group.world_size = 1
    with SWITCH.override("mnnvl"):
        assert ar.prepare(6144) is False


def test_enforce_disable_turns_the_switch_off(tp4, monkeypatch):
    monkeypatch.setattr(ar, "get_exec", lambda: _exec(enforce_disable=True))
    with SWITCH.override("mnnvl"):
        assert ar.backend() == ""
        fusion = ar.push_plane_fusion(hidden_size=HIDDEN, defers_finalize=False)
        assert type(fusion) is custom.CustomAllReduceFusion
        assert ar.prepare(6144) is False
    assert tp4.managers == [] and tp4.votes == []


def test_backend_is_read_once(monkeypatch):
    reads = []
    monkeypatch.setattr(ar, "get_exec", lambda: reads.append(1) or _exec())
    with SWITCH.override("trtllm"):
        assert ar.backend() == "trtllm"
    with SWITCH.override("mnnvl"):
        assert ar.backend() == "trtllm"
    assert ar.backend() == "trtllm"
    assert len(reads) == 1


@pytest.mark.parametrize(
    "name, platform, same_node",
    [
        ("trtllm", dict(is_sm90=False, is_sm100=False), [True] * 4),
        ("mnnvl", dict(is_sm90=False, is_sm100=False), [True] * 4),
        # trtllm is single-node only.
        ("trtllm", dict(is_sm90=False, is_sm100=True), [True, True, False, False]),
    ],
)
def test_backend_and_topology_are_validated_before_the_workspace(
    tp4, monkeypatch, name, platform, same_node
):
    from sglang.srt.runtime_context import override_platform

    # The real checks of --flashinfer-allreduce-fusion-backend.
    monkeypatch.setattr(
        flashinfer_comm_fusion, "_resolve_backend", _REAL_RESOLVE_BACKEND
    )
    monkeypatch.setattr(
        flashinfer_comm_fusion, "is_confidential_compute", lambda: False
    )
    monkeypatch.setattr(
        parallel_state, "in_the_same_node_as", lambda pg, source_rank=0: same_node
    )
    with SWITCH.override(name), override_platform(**platform):
        assert ar.prepare(6144) is False
    # The refusal is still voted on, so every rank returns before initialize.
    assert tp4.managers == []
    assert tp4.votes == [([0, 0, 0], torch.distributed.ReduceOp.MIN, "cpu")]


def test_a_failed_workspace_stays_with_this_candidate(tp4):
    _Manager.fails = True
    try:
        with SWITCH.override("trtllm"):
            assert ar.prepare(6144) is False
    finally:
        _Manager.fails = False
    assert ar._manager is None
    (manager,) = tp4.managers
    assert manager.built and manager.cleaned
    assert flashinfer_comm_fusion._flashinfer_allreduce_unavailable is False
    assert tp4.votes[-1] == ([0], torch.distributed.ReduceOp.MIN, "cpu")


def test_a_rank_that_failed_turns_it_off_everywhere(tp4, monkeypatch):
    # This rank built its workspace; a peer did not (the readiness vote is
    # the one-element tensor).
    monkeypatch.setattr(
        torch.distributed,
        "all_reduce",
        lambda t, op=None, group=None: t.zero_() if t.numel() == 1 else t,
    )
    with SWITCH.override("mnnvl"):
        assert ar.prepare(6144) is False
    (manager,) = tp4.managers
    assert manager.cleaned and ar._manager is None


def _same_node(pg, source_rank=0):
    return [True] * torch.distributed.get_world_size(pg)


def _vote_worker(rank, world_size, init_file, results):
    """One rank of a gloo TP group; rank 1 fails to build its workspace."""
    torch.distributed.init_process_group(
        "gloo", init_method=f"file://{init_file}", rank=rank, world_size=world_size
    )
    try:
        cpu_group = torch.distributed.group.WORLD
        group = SimpleNamespace(
            world_size=world_size,
            rank_in_group=rank,
            cpu_group=cpu_group,
            device_group=cpu_group,
        )
        managers = []

        class Manager(_Manager):
            fails = rank == 1

            def __init__(self):
                super().__init__()
                managers.append(self)

        ar._manager, ar._backend = None, None
        ar.get_exec = lambda: _exec()
        ar.get_parallel = lambda: SimpleNamespace(tp_group=group)
        parallel_state.in_the_same_node_as = _same_node
        flashinfer_comm_fusion.FlashInferWorkspaceManager = Manager
        flashinfer_comm_fusion._resolve_backend = lambda name, is_multi_node: name
        os.environ[SWITCH.name] = "mnnvl"
        taken = ar.prepare(6144)
        results.put(
            (
                rank,
                taken,
                managers[0].cleaned,
                flashinfer_comm_fusion._flashinfer_allreduce_unavailable,
            )
        )
    finally:
        torch.distributed.destroy_process_group()


@pytest.mark.parametrize(
    "peer_backend, peer_raises",
    [("trtllm", False), (None, True)],
    ids=["peer_resolves_another_backend", "peer_check_raises"],
)
def test_a_rank_whose_backend_differs_turns_it_off_everywhere(
    tp4, monkeypatch, peer_backend, peer_raises
):
    # This rank resolved mnnvl; the vote carries a peer's different answer.
    def vote(t, op=None, group=None):
        if t.numel() == 3:
            peer = (
                [0, 0, 0]
                if peer_raises
                else [
                    1,
                    ar.BACKENDS.index(peer_backend),
                    -ar.BACKENDS.index(peer_backend),
                ]
            )
            t.copy_(torch.minimum(t, torch.tensor(peer, dtype=t.dtype)))

    monkeypatch.setattr(torch.distributed, "all_reduce", vote)
    with SWITCH.override("mnnvl"):
        assert ar.prepare(6144) is False
    assert tp4.managers == [] and ar._manager is None


def _backend_vote_worker(rank, world_size, init_file, results):
    """One rank of a gloo TP group; the backend check raises on rank 0 only."""
    torch.distributed.init_process_group(
        "gloo", init_method=f"file://{init_file}", rank=rank, world_size=world_size
    )
    try:
        cpu_group = torch.distributed.group.WORLD
        group = SimpleNamespace(
            world_size=world_size,
            rank_in_group=rank,
            cpu_group=cpu_group,
            device_group=cpu_group,
        )
        initialized = []

        class Manager(_Manager):
            def initialize(self, **kwargs):
                initialized.append(kwargs)
                super().initialize(**kwargs)

        def resolve(name, is_multi_node):
            if rank == 0:
                raise RuntimeError("NVML query failed")
            return name

        ar._manager, ar._backend = None, None
        ar.get_exec = lambda: _exec()
        ar.get_parallel = lambda: SimpleNamespace(tp_group=group)
        parallel_state.in_the_same_node_as = _same_node
        flashinfer_comm_fusion.FlashInferWorkspaceManager = Manager
        flashinfer_comm_fusion._resolve_backend = resolve
        os.environ[SWITCH.name] = "mnnvl"
        results.put((rank, ar.prepare(6144), len(initialized)))
    finally:
        torch.distributed.destroy_process_group()


def _run_gloo(worker):
    ctx = multiprocessing.get_context("fork")
    results = ctx.Queue()
    with tempfile.TemporaryDirectory() as tmp:
        init_file = os.path.join(tmp, "init")
        procs = [
            ctx.Process(target=worker, args=(rank, 2, init_file, results))
            for rank in range(2)
        ]
        for proc in procs:
            proc.start()
        got = sorted(results.get(timeout=120) for _ in procs)
        for proc in procs:
            proc.join(timeout=60)
            assert proc.exitcode == 0
    return got


def test_backend_vote_over_a_gloo_group():
    # Rank 1 alone would accept mnnvl; both ranks return before initialize.
    assert _run_gloo(_backend_vote_worker) == [(0, False, 0), (1, False, 0)]


def test_readiness_vote_over_a_gloo_group():
    got = _run_gloo(_vote_worker)
    # Both ranks keep the push plane; rank 0 frees the workspace it built,
    # and neither marks FlashInfer all-reduce unavailable process-wide.
    assert got == [(0, False, True, False), (1, False, True, False)]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
