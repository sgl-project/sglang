# SPDX-License-Identifier: Apache-2.0
"""Unit tests for lightweight StateGuard, built-in resets, REFRESH_BUDGET, and transactional FAST_UNDO."""

from __future__ import annotations

import logging
import sys
import types
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from sglang.srt.live_update.manager import (
    EngineState,
    LiveUpdateManager,
    RankStep,
    RankUpdater,
)
from sglang.srt.live_update.plan import FileChange, Level, Plan, plan
from sglang.srt.live_update.recorder import ProcessRole, Stage, StageRecord
from sglang.srt.live_update.source_tree import SourceTree
from sglang.srt.live_update.stages import ResetRegistry, WeightCorruptedError
from sglang.srt.live_update.state_guard import (
    ResourceReport,
    Snapshot,
    agree,
    changed_capacity_writes,
    coverage_gaps,
    register_builtin_resets,
    validate_snapshot,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _report(
    *,
    free_bytes: int = 16 << 30,
    reserve_bytes: int = 2 << 30,
    graph_bytes: int = 4 << 30,
    capture_min_bytes: int = 0,
    refresh_budget: bool = False,
    graph_tokens: int | None = 8192,
    graph_batch: int | None = 512,
    limits: tuple[int | None, ...] = (100000, 16384, 2048, 4096, 32768, 32760, 8192),
) -> ResourceReport:
    return ResourceReport(
        limits=limits,
        graph_tokens=graph_tokens,
        graph_batch=graph_batch,
        free_bytes=free_bytes,
        reserve_bytes=reserve_bytes,
        graph_bytes=graph_bytes,
        refresh_budget=refresh_budget,
        capture_min_bytes=capture_min_bytes,
    )


def test_changed_capacity_writes_narrowed_to_persistent_classes():
    # Direct write on Scheduler -> detected
    old_sched = (
        "class Scheduler:\n"
        "    def step(self):\n"
        "        self.chunked_prefill_size = 128\n"
    )
    new_sched = (
        "class Scheduler:\n"
        "    def step(self):\n"
        "        self.chunked_prefill_size = 256\n"
    )
    assert changed_capacity_writes("srt/managers/scheduler.py", old_sched, new_sched) == (
        "chunked_prefill_size",
    )

    # setattr(self, ...) on Pool -> detected
    old_pool = (
        "class ReqToTokenPool:\n"
        "    def reset(self):\n"
        "        setattr(self, 'page_size', 16)\n"
    )
    new_pool = (
        "class ReqToTokenPool:\n"
        "    def reset(self):\n"
        "        setattr(self, 'page_size', 64)\n"
    )
    assert changed_capacity_writes(
        "srt/mem_cache/memory_pool.py", old_pool, new_pool
    ) == ("page_size",)

    # Keyword argument passing, bare local variables, and temporary helpers -> NOT flagged!
    old_kw = (
        "class PrefillAdder:\n"
        "    def add(self, req):\n"
        "        self.page_size = 16\n"
        "        chunk_size = 128\n"
        "        return helper(page_size=self.page_size, chunk_size=chunk_size)\n"
    )
    new_kw = (
        "class PrefillAdder:\n"
        "    def add(self, req):\n"
        "        self.page_size = 32\n"
        "        chunk_size = 256\n"
        "        return helper(page_size=self.page_size, chunk_size=chunk_size)\n"
    )
    assert changed_capacity_writes("srt/managers/prefill_admission.py", old_kw, new_kw) == ()

    # Model forward files outside srt/managers and srt/mem_cache -> never flagged
    assert changed_capacity_writes("srt/layers/linear.py", old_sched, new_sched) == ()


def test_validate_snapshot_named_buffers_allows_add_blocks_live_mutation():
    r = _report()
    b0 = (("ws_a", 0x1000, 4096, "torch.uint8", "cuda:0", (4096,), (1,)),)
    b_add = (
        b0[0],
        ("ws_new", 0x2000, 1024, "torch.uint8", "cuda:0", (1024,), (1,)),
    )
    b_moved = (("ws_a", 0x9000, 4096, "torch.uint8", "cuda:0", (4096,), (1,)),)
    s0 = Snapshot(report=r, bindings=("b",), named_buffers=b0)
    # Adding a new named buffer is allowed even without graph rebuild
    validate_snapshot(
        s0, Snapshot(report=r, bindings=("b",), named_buffers=b_add), graph_changed=False
    )
    # Mutating an existing named buffer while graphs stay live is rejected
    with pytest.raises(RuntimeError, match="ws_a"):
        validate_snapshot(
            s0,
            Snapshot(report=r, bindings=("b",), named_buffers=b_moved),
            graph_changed=False,
        )
    # Reallocating during a full graph rebuild is allowed
    validate_snapshot(
        s0,
        Snapshot(report=r, bindings=("b",), named_buffers=b_moved),
        graph_changed=True,
    )
    # Restoring a prior stashed graph MUST reject moved named buffers!
    with pytest.raises(RuntimeError, match="ws_a"):
        validate_snapshot(
            s0,
            Snapshot(report=r, bindings=("b",), named_buffers=b_moved),
            graph_changed=True,
            restoring_prior_graph=True,
        )


def test_pool_signature_detects_nested_hybrid_kv_pool_and_scheduler_req_pool_drift():
    from sglang.srt.live_update.state_guard import local_bindings

    class FakeTensor:
        def __init__(self, ptr: int):
            self._ptr = ptr
            self.shape = (16, 4)
            self.dtype = "torch.bfloat16"

        def data_ptr(self) -> int:
            return self._ptr

        def stride(self):
            return (4, 1)

    req_pool = SimpleNamespace(size=64, page_size=1, row_width=128)
    full_kv = SimpleNamespace(size=1024, page_size=16, k_buffer=[FakeTensor(0x1000)])
    hybrid_kv = SimpleNamespace(size=1024, page_size=16, full_kv_pool=full_kv)
    alloc = object()
    runner = SimpleNamespace(
        req_to_token_pool=req_pool,
        token_to_kv_pool=hybrid_kv,
        token_to_kv_pool_allocator=alloc,
    )
    sched = SimpleNamespace(
        req_to_token_pool=req_pool,
        token_to_kv_pool_allocator=alloc,
        tp_worker=SimpleNamespace(model_runner=runner),
    )
    b0 = local_bindings(sched)
    # Moving nested full_kv_pool tensor pointer must change bindings
    full_kv.k_buffer = [FakeTensor(0x2000)]
    assert local_bindings(sched) != b0
    full_kv.k_buffer = [FakeTensor(0x1000)]
    assert local_bindings(sched) == b0
    # Replacing scheduler.req_to_token_pool independently of runner must change bindings
    sched.req_to_token_pool = SimpleNamespace(size=64, page_size=1, row_width=128)
    assert local_bindings(sched) != b0
    sched.req_to_token_pool = req_pool

    # Property-backed mamba_pool and mamba_cache.conv / temporal rebinding must change bindings
    mamba_cache = SimpleNamespace(conv=[FakeTensor(0x3000)], temporal=[FakeTensor(0x4000)])

    class _HybridReqPool:
        size = 64
        page_size = 1
        row_width = 128

        @property
        def mamba_pool(self):
            return SimpleNamespace(mamba_cache=mamba_cache)

    hreq = _HybridReqPool()
    runner.req_to_token_pool = hreq
    sched.req_to_token_pool = hreq
    hb0 = local_bindings(sched)
    mamba_cache.conv = [FakeTensor(0x3001)]
    assert local_bindings(sched) != hb0
    mamba_cache.conv = [FakeTensor(0x3000)]
    mamba_cache.temporal = [FakeTensor(0x4001)]
    assert local_bindings(sched) != hb0


def test_builtin_resets_clear_dsa_beam_and_dsv4_without_touching_core_files():
    dsa_mod = types.ModuleType("sglang.srt.layers.attention.dsa.dsa_indexer")

    class Indexer:
        _mqa_logits_budget_bytes = {0: 123456}

    dsa_mod.Indexer = Indexer
    sys.modules["sglang.srt.layers.attention.dsa.dsa_indexer"] = dsa_mod

    beam_cache = SimpleNamespace(graphs={(1, 2): "graph_obj"})
    tail_runner = SimpleNamespace(
        _graphs={8: "g"}, _static={8: "s"}, _outputs={8: "o"}, _warm=True
    )
    sched = SimpleNamespace(
        beam_coordinator=SimpleNamespace(_trie_selection_graph_cache=beam_cache),
        tp_worker=SimpleNamespace(
            model_runner=SimpleNamespace(
                model=SimpleNamespace(
                    model=SimpleNamespace(
                        decoder_replay_tail=SimpleNamespace(runner=tail_runner)
                    )
                )
            )
        ),
    )
    try:
        reg = ResetRegistry()
        register_builtin_resets(reg, sched)
        reg.run_resets()
        assert Indexer._mqa_logits_budget_bytes == {}
        assert beam_cache.graphs == {}
        assert tail_runner._graphs == {}
        assert tail_runner._static == {}
        assert tail_runner._outputs == {}
        assert tail_runner._warm is False
    finally:
        sys.modules.pop("sglang.srt.layers.attention.dsa.dsa_indexer", None)


class _FakeStateGuard:
    def __init__(
        self,
        *,
        f0: int,
        fs: int,
        f1: int,
        f_restore: int | None = None,
        reserve: int = 2 << 30,
        capture_min: int = 0,
        graph_bytes: int = 4 << 30,
        refresh_budget: bool = False,
        fail_refresh: bool = False,
        bindings_after: tuple = ("pool_ok",),
    ):
        self.f0 = f0
        self.fs = fs
        self.f1 = f1
        self.f_restore = f0 if f_restore is None else f_restore
        self.reserve = reserve
        self.capture_min = capture_min
        self.graph_bytes = graph_bytes
        self.refresh_budget = refresh_budget
        self.fail_refresh = fail_refresh
        self.bindings_after = bindings_after
        self.refreshed_budgets: list[int] = []
        self._after_calls = 0

    def snapshot(self) -> Snapshot:
        r = _report(
            free_bytes=self.f0,
            reserve_bytes=self.reserve,
            graph_bytes=self.graph_bytes,
            capture_min_bytes=self.capture_min,
            refresh_budget=self.refresh_budget,
        )
        return Snapshot(report=r, bindings=("pool_ok",))

    def available_bytes(self) -> int:
        return self.fs

    def after_rebuild(
        self,
        before: Snapshot,
        *,
        graph_changed: bool,
        restoring_prior_graph: bool = False,
    ) -> ResourceReport:
        self._after_calls += 1
        # Second call inside the same tx is FAST_UNDO restoring the old graph.
        if self._after_calls == 1:
            free_v = self.f1
            binds = self.bindings_after
        else:
            free_v = self.f_restore
            binds = ("pool_ok",)
        after = Snapshot(
            report=_report(
                free_bytes=free_v,
                reserve_bytes=self.reserve,
                graph_bytes=self.graph_bytes,
                capture_min_bytes=self.capture_min,
                refresh_budget=self.refresh_budget,
            ),
            bindings=binds,
        )
        validate_snapshot(
            before,
            after,
            graph_changed=graph_changed,
            restoring_prior_graph=restoring_prior_graph,
        )
        return after.report

    def refresh(self, available_bytes: int) -> None:
        if self.fail_refresh:
            raise RuntimeError("injected refresh_budget failure")
        self.refreshed_budgets.append(available_bytes)


class _FakeGraphScheduler:
    def __init__(self, *, can_stash: bool = True, fail_rebuild: Exception | None = None):
        self.closed = False
        self.can_stash = can_stash
        self.fail_rebuild = fail_rebuild
        self.current_graph_epoch = "boot"
        self._stashed: tuple[str, bytes] | None = None
        self.events: list[str] = []

    @property
    def stashed_graph_epoch(self) -> str:
        return self._stashed[0] if self._stashed is not None else ""

    def is_fully_idle(self) -> bool:
        return True

    def set_live_update_gate(self, closed: bool) -> None:
        self.closed = closed

    def capture_model_signature(self) -> bytes:
        return b"sig_v0"

    def verify_model_signature(self, sig: bytes) -> None:
        if sig != b"sig_v0":
            raise WeightCorruptedError("signature drift")

    def invalidate_cuda_graph_archive(self) -> None:
        pass

    def can_stash_cuda_graphs(self) -> bool:
        return self.can_stash

    def stash_cuda_graphs(self, epoch: str, baseline_sig: bytes) -> None:
        self._stashed = (epoch, baseline_sig)
        self.events.append(f"stash:{epoch}")

    def restore_stashed_cuda_graphs(self, expected_epoch: str) -> bytes:
        assert self._stashed is not None and self._stashed[0] == expected_epoch
        sig = self._stashed[1]
        self.current_graph_epoch = expected_epoch
        self._stashed = None
        self.events.append(f"restore:{expected_epoch}")
        return sig

    def evict_stashed_cuda_graphs(self) -> None:
        if self._stashed is not None:
            self.events.append(f"evict:{self._stashed[0]}")
            self._stashed = None

    def release_cuda_graphs(self, *, evict_stash: bool = True) -> None:
        self.events.append(f"release:evict={evict_stash}")
        if evict_stash:
            self.evict_stashed_cuda_graphs()

    def flush_cache(self) -> bool:
        return True

    def init_all_attention_backends(self) -> None:
        self.events.append("init_backends")

    def init_all_cuda_graphs(self) -> None:
        self.events.append("init_graphs")
        if self.fail_rebuild is not None:
            raise self.fail_rebuild


def _build_8rank_env(
    tmp_path,
    guards: list[_FakeStateGuard],
    scheds: list[_FakeGraphScheduler],
):
    rel = "srt/layers/demo_fwd.py"
    src_v0 = "def compute(x):\n    return x + 1\n"
    tree = SourceTree(str(tmp_path))
    tree.write({rel: src_v0})

    mods = []
    updaters = []
    recs = []
    for rk in range(len(guards)):
        mod = types.ModuleType(f"sglang.srt.layers.demo_fwd_r{rk}")
        mod.__file__ = str(tmp_path / rel)
        exec(compile(src_v0, mod.__file__, "exec", dont_inherit=True), mod.__dict__)
        mods.append(mod)
        rec = StageRecord(
            pid=1000 + rk,
            role=ProcessRole.RANK,
            rank=rk,
            generation=0,
            coverage_complete=True,
            functions={f"{rel}::compute": {Stage.FWD: ()}},
            loaded_files=(rel,),
        )
        recs.append(rec)
        updaters.append(
            RankUpdater(
                rank=rk,
                pid=1000 + rk,
                generation=0,
                scheduler=scheds[rk],
                snapshot_fn=lambda r=rec: r,
                module_lookup_fn=lambda _n, m=mod: m,
                state_guard=guards[rk],
            )
        )

    warm_restarts: list[dict] = []

    class FakeSupervisor:
        def expected_processes(self):
            return [(ProcessRole.RANK, rk, 1000 + rk, 0) for rk in range(len(guards))]

        def collect_records(self, *, deadline_s: float = 30.0):
            return list(recs)

        def run_rank_step(
            self,
            *,
            tx_id,
            step,
            old_files=None,
            files=None,
            plan=None,
            kernel_builds=(),
            deadline_s=120.0,
        ):
            return [
                u.handle_step(
                    tx_id=tx_id,
                    step=step,
                    old_files=old_files,
                    files=files,
                    plan=plan,
                    kernel_builds=kernel_builds,
                )
                for u in updaters
            ]

        def warm_restart(self, **kwargs):
            warm_restarts.append(kwargs)

    mgr = LiveUpdateManager(
        source_tree=tree,
        supervisor=FakeSupervisor(),
        backend_certified=True,
        allow_live_runtime=True,
        require_state_guard=True,
    )
    return mgr, tree, rel, mods, warm_restarts


def test_no_premature_f0_reject_and_parent_min_refresh_budget_and_dedup_warning(
    tmp_path, caplog
):
    """F0 < capture_min must NOT reject before graph release when post-stash Fs is sufficient."""
    # F0 = 2 GiB < capture_min = 3 GiB, but Fs = 5 GiB >= 3 GiB -> succeeds!
    guards = [
        _FakeStateGuard(
            f0=2 << 30,
            fs=5 << 30,
            f1=(10 + rk) << 30,
            reserve=1 << 30,
            capture_min=3 << 30,
            refresh_budget=True,
        )
        for rk in range(8)
    ]
    scheds = [_FakeGraphScheduler() for _ in range(8)]
    mgr, tree, rel, mods, warm_restarts = _build_8rank_env(tmp_path, guards, scheds)
    base = tree.digest()

    with caplog.at_level(logging.WARNING, logger="sglang.srt.live_update.manager"):
        r1 = mgr.commit(
            base_digest=base, files={rel: "def compute(x):\n    return x + 2\n"}
        )
    assert r1.success, r1.message
    assert not warm_restarts
    assert [m.compute(10) for m in mods] == [12] * 8
    # All 8 ranks received the exact global min free_bytes (10 GiB from rank 0)
    assert all(g.refreshed_budgets == [10 << 30] for g in guards)
    eager_warns = [rec for rec in caplog.records if "may run eagerly" in rec.message]
    assert len(eager_warns) == 1

    # Second commit with same coverage gap must NOT repeat the warning
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="sglang.srt.live_update.manager"):
        r2 = mgr.commit(
            base_digest=r1.tree_digest,
            files={rel: "def compute(x):\n    return x + 3\n"},
        )
    assert r2.success, r2.message
    assert not [rec for rec in caplog.records if "may run eagerly" in rec.message]


def test_single_rank_post_capture_shortfall_triggers_unanimous_fast_undo_zero_restart(
    tmp_path,
):
    """When rank 7 falls below reserve after recapture, all 8 ranks FAST_UNDO to old version without warm restart."""
    guards = [
        _FakeStateGuard(
            f0=12 << 30,
            fs=14 << 30,
            f1=(1 << 30) if rk == 7 else (10 << 30),  # rank 7 < reserve (2 GiB)!
            f_restore=(11 + rk) << 30,
            reserve=2 << 30,
            refresh_budget=True,
        )
        for rk in range(8)
    ]
    scheds = [_FakeGraphScheduler() for _ in range(8)]
    mgr, tree, rel, mods, warm_restarts = _build_8rank_env(tmp_path, guards, scheds)
    base = tree.digest()

    reply = mgr.commit(
        base_digest=base, files={rel: "def compute(x):\n    return x + 99\n"}
    )
    assert not reply.success
    assert "fast-restored previous version" in reply.message
    # ZERO warm restarts! Engine stays SERVING on original version!
    assert not warm_restarts
    assert mgr.status().state == EngineState.SERVING
    assert mgr.status().tree_digest == base
    assert mgr.status().rollback_depth == 0
    assert tree.digest() == base
    # All 8 ranks restored old code, old graph epoch, open gate, and refreshed DeepGEMM budget!
    assert [m.compute(10) for m in mods] == [11] * 8
    assert all(s.current_graph_epoch == "boot" and not s.closed for s in scheds)
    assert all("restore:boot" in s.events for s in scheds)
    assert all(g.refreshed_budgets == [11 << 30] for g in guards)


def test_post_swap_fs_shortfall_triggers_fast_undo_before_any_recapture(tmp_path):
    """If Fs < capture_min on rank 7 after stash, all 8 ranks FAST_UNDO without running recapture."""
    guards = [
        _FakeStateGuard(
            f0=10 << 30,
            fs=(1 << 30) if rk == 7 else (12 << 30),
            f1=10 << 30,
            reserve=2 << 30,
            capture_min=4 << 30,
        )
        for rk in range(8)
    ]
    scheds = [_FakeGraphScheduler() for _ in range(8)]
    mgr, tree, rel, mods, warm_restarts = _build_8rank_env(tmp_path, guards, scheds)
    base = tree.digest()

    reply = mgr.commit(
        base_digest=base, files={rel: "def compute(x):\n    return x + 5\n"}
    )
    assert not reply.success
    assert "fast-restored previous version" in reply.message
    assert not warm_restarts
    assert mgr.status().state == EngineState.SERVING
    assert [m.compute(1) for m in mods] == [2] * 8
    # No rank ever entered init_all_cuda_graphs!
    assert all("init_graphs" not in s.events for s in scheds)
    assert all("restore:boot" in s.events for s in scheds)


def test_unrecoverable_weight_corruption_skips_fast_undo_and_warm_restarts(tmp_path):
    """WeightCorruptedError must NOT use FAST_UNDO; it must trigger warm_restart with reload_weights=True."""
    guards = [_FakeStateGuard(f0=12 << 30, fs=14 << 30, f1=12 << 30) for _ in range(2)]
    scheds = [
        _FakeGraphScheduler(),
        _FakeGraphScheduler(fail_rebuild=WeightCorruptedError("pointer corrupted")),
    ]
    mgr, tree, rel, _mods, warm_restarts = _build_8rank_env(tmp_path, guards, scheds)
    base = tree.digest()

    reply = mgr.commit(
        base_digest=base, files={rel: "def compute(x):\n    return x + 5\n"}
    )
    assert not reply.success
    assert len(warm_restarts) == 1
    assert warm_restarts[0]["reload_weights"] is True
    assert all("restore:boot" not in s.events for s in scheds)


def test_refresh_budget_failure_triggers_unanimous_fast_undo(tmp_path):
    """If REFRESH_BUDGET fails on one rank while stash is intact, all ranks FAST_UNDO cleanly."""
    guards = [
        _FakeStateGuard(
            f0=12 << 30,
            fs=14 << 30,
            f1=10 << 30,
            reserve=2 << 30,
            refresh_budget=True,
            fail_refresh=(rk == 1),
        )
        for rk in range(2)
    ]
    scheds = [_FakeGraphScheduler() for _ in range(2)]
    mgr, tree, rel, mods, warm_restarts = _build_8rank_env(tmp_path, guards, scheds)
    base = tree.digest()

    # After first refresh fails on rank 1, allow restored-version refresh to succeed
    orig_refresh = guards[1].refresh
    attempts = [0]

    def fail_once(avail: int) -> None:
        attempts[0] += 1
        if attempts[0] == 1:
            raise RuntimeError("transient refresh error")
        guards[1].refreshed_budgets.append(avail)

    guards[1].refresh = fail_once
    reply = mgr.commit(
        base_digest=base, files={rel: "def compute(x):\n    return x + 8\n"}
    )
    assert not reply.success
    assert "fast-restored previous version" in reply.message
    assert not warm_restarts
    assert [m.compute(10) for m in mods] == [11, 11]
    assert all("restore:boot" in s.events for s in scheds)


def test_stashed_graph_bundle_carries_attention_backend_strings():
    """B1: _StashedGraphBundle must carry prefill and decode attention backend strings."""
    from sglang.srt.live_update.worker import _StashedGraphBundle

    bundle = _StashedGraphBundle(
        epoch="boot",
        baseline_sig=b"sig",
        attn_backend="backend_a",
        decode_runner=None,
        prefill_runner=None,
        eager_runner=None,
        graph_shared_output=None,
        decode_captured=True,
        decode_capture_bs=[1, 2],
        graph_memory_usage={},
        graph_time_usage={},
        graph_memory_pool=None,
        capture_stream=None,
        pinned_triton_kernels=[],
        pinned_lru_tensors=[],
        prefill_attention_backend_str="flashinfer",
        decode_attention_backend_str="trtllm_mla",
    )
    assert bundle.prefill_attention_backend_str == "flashinfer"
    assert bundle.decode_attention_backend_str == "trtllm_mla"


def test_mode2_readiness_fallback_preserves_fast_undo_on_fs_shortfall(tmp_path):
    """If Mode 2 post-pause readiness returns False AND Fs < capture_min, intact stash still uses FAST_UNDO."""
    guards = [
        _FakeStateGuard(
            f0=10 << 30,
            fs=7 << 30,
            f1=10 << 30,
            reserve=1 << 30,
            capture_min=8 << 30,
        )
        for _ in range(2)
    ]

    class _ReadinessFalseSched(_FakeGraphScheduler):
        def check_graph_stash_ready(self, stash_op: str) -> bool:
            return False

    scheds = [_ReadinessFalseSched() for _ in range(2)]
    mgr, tree, rel, mods, warm_restarts = _build_8rank_env(tmp_path, guards, scheds)
    base = tree.digest()

    reply = mgr.commit(
        base_digest=base, files={rel: "def compute(x):\n    return x + 15\n"}
    )
    assert not reply.success
    assert "fast-restored previous version" in reply.message
    assert not warm_restarts
    assert [m.compute(10) for m in mods] == [11, 11]
    assert all("restore:boot" in s.events for s in scheds)


def test_validate_chunked_prefill_size_allows_bounded_downward_tuning():
    """#55043-style downward chunked_prefill_size tuning passes when aligned and within launch ceiling."""
    from sglang.srt.live_update.state_guard import validate_chunked_prefill_size

    # Valid downward page-aligned tuning
    validate_chunked_prefill_size(
        8192, 4096, page_size=16, truncation_align_size=256, min_encoder_replay_chunk=144
    )
    # Disabled at launch must stay disabled
    validate_chunked_prefill_size(None, None, page_size=16)
    with pytest.raises(RuntimeError, match="enabled after launch"):
        validate_chunked_prefill_size(None, 4096, page_size=16)
    # Upward increase beyond launch ceiling rejected
    with pytest.raises(RuntimeError, match="outside launch envelope"):
        validate_chunked_prefill_size(8192, 16384, page_size=16)
    # Bool must not sneak past int check
    with pytest.raises(RuntimeError, match="outside launch envelope"):
        validate_chunked_prefill_size(8192, True, page_size=1)
    # Page-unaligned rejected
    with pytest.raises(RuntimeError, match="not aligned to page_size"):
        validate_chunked_prefill_size(8192, 4090, page_size=16)
    # Below truncation alignment rejected
    with pytest.raises(RuntimeError, match="truncation_align_size"):
        validate_chunked_prefill_size(8192, 128, page_size=16, truncation_align_size=256)
    # Below DSV4 encoder replay minimum rejected
    with pytest.raises(RuntimeError, match="encoder replay minimum"):
        validate_chunked_prefill_size(8192, 128, page_size=16, min_encoder_replay_chunk=144)


def test_custom_all_reduce_v2_two_slot_lifecycle_prevents_overflow_and_leaks():
    """Repeated stash/capture/restore/evict cycles bound IPC/VMM handles and never hit 131,072 overflow."""
    import ast
    from pathlib import Path

    car_path = (
        Path(__file__).resolve().parents[4]
        / "python/sglang/srt/distributed/device_communicators/custom_all_reduce_v2.py"
    )
    src = car_path.read_text(encoding="utf-8")
    tree = ast.parse(src)
    cls_node = next(
        n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "CustomAllReduceV2"
    )
    methods = {
        item.name: item
        for item in cls_node.body
        if isinstance(item, ast.FunctionDef)
        and item.name
        in (
            "_allocate_graph_row",
            "_close_slot_managers",
            "can_stash_graph_inputs",
            "reset_graph_inputs",
            "evict_stashed_graph_inputs",
            "stash_graph_inputs",
            "restore_stashed_graph_inputs",
        )
    }
    assert len(methods) == 7

    # Execute the exact extracted methods on a lightweight CPU double to verify 20-round ping-pong!
    live_ipc = [0]
    live_vmm = [0]

    class FakeIPC:
        def __init__(self):
            self.alive = True
            live_ipc[0] += 1

        def destroy(self):
            if self.alive:
                self.alive = False
                live_ipc[0] -= 1

    class FakeVMM:
        def __init__(self, **kw):
            self.alive = True
            live_vmm[0] += 1

        def close(self):
            if self.alive:
                self.alive = False
                live_vmm[0] -= 1

    ns: dict = {
        "_MAX_GRAPH_INPUTS": 131072,
        "IPCManager": FakeIPC,
        "VmmGraphInputManager": FakeVMM,
        "Optional": object,
        "torch": SimpleNamespace(Tensor=object),
    }
    class_code = "class _Harness:\n" + "\n".join(
        "    " + ln
        for m in methods.values()
        for ln in ast.unparse(m).splitlines()
    )
    exec(compile(class_code, "<carv2_harness>", "exec"), ns)
    Harness = ns["_Harness"]

    h = Harness()
    h.disabled = False
    h._supports_graph_inputs = True
    h.group = None
    h.rank = 0
    h.world_size = 8
    h._peer_ptr_table = list(range(131072))
    h._ipc_manager = FakeIPC()
    h._vmm_graph_input_manager = FakeVMM()
    h._pending_graph_inputs = []
    h._num_registered_rows = 0
    h._graph_slot = 0
    h._row_base = 0
    h._row_limit = 131072
    h._stashed_graph_slot = None

    class FakeTensor:
        def data_ptr(self):
            return 0x1000

    # Initial startup capture of A (20,240 rows)
    assert h._allocate_graph_row(FakeTensor(), 1024) == 0
    h._num_registered_rows = 20240
    h._pending_graph_inputs.clear()

    # Simulate 20 full GLM-5.2-sized live updates (404,800 total rows >> 131,072!)
    for r in range(20):
        assert h.can_stash_graph_inputs()
        # Stash active -> switches to alternate half, evicts any older stash
        h.stash_graph_inputs()
        assert live_ipc[0] == 2 and live_vmm[0] == 2
        assert h._row_base in (0, 65536)
        # Capture 20,240 rows for new candidate into the fresh alternate half
        row0 = h._allocate_graph_row(FakeTensor(), 1024)
        assert row0 == h._row_base
        h._num_registered_rows = 20240
        h._pending_graph_inputs.clear()
        # Every 3rd round simulate rollback / FAST_UNDO (reset candidate + restore stashed)
        if r % 3 == 2:
            h.reset_graph_inputs()
            h.restore_stashed_graph_inputs()
            assert live_ipc[0] == 1 and live_vmm[0] == 1
            assert h._num_registered_rows == 20240

    # Final eviction + reset leaves exactly 1 live pair (active slot) and 0 leaked handles
    h.evict_stashed_graph_inputs()
    h.reset_graph_inputs()
    assert live_ipc[0] == 1 and live_vmm[0] == 1
    assert h._row_base == 0 and h._row_limit == 131072


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
