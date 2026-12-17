# SPDX-License-Identifier: Apache-2.0
"""Unit tests for 1-slot GPU-resident CUDA Graph instant rollback."""

from __future__ import annotations

import tempfile
import types
import unittest
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import msgspec

from sglang.srt.live_update.kernels import KernelBuild
from sglang.srt.live_update.manager import (
    LiveUpdateManager,
    RankStep,
    RankStepReply,
    RankUpdater,
    decode_rank_step_replies,
    handle_scheduler_live_update_step,
)
from sglang.srt.live_update.plan import FileChange, Level, Plan
from sglang.srt.live_update.recorder import ProcessRole, Stage, StageRecord
from sglang.srt.live_update.source_tree import SourceTree
from sglang.srt.managers.io_struct import LiveUpdateWorkerReqInput
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _StashableFakeScheduler:
    def __init__(self, *, allow_stash: bool = True) -> None:
        self.allow_stash = allow_stash
        self.current_graph_epoch = "boot"
        self.stashed: Optional[tuple[str, bytes]] = None
        self.sig = b"sig-v1"
        self.events: list[str] = []
        self.fail_next_graph_capture = False
        self.stash_ready = True
        self.restore_ready = True

    @property
    def stashed_graph_epoch(self) -> str:
        if self.stashed is None:
            return ""
        ep, sig = self.stashed
        if self.sig != sig:
            self.evict_stashed_cuda_graphs()
            return ""
        return ep

    def can_stash_cuda_graphs(self) -> bool:
        return self.allow_stash

    def check_graph_stash_ready(self, stash_op: str) -> bool:
        if stash_op.startswith("stash|"):
            return self.stash_ready
        if stash_op.startswith("restore|"):
            return self.restore_ready
        return True

    def evict_stashed_cuda_graphs(self) -> None:
        if self.stashed is not None:
            self.events.append(f"evict:{self.stashed[0]}")
            self.stashed = None

    def stash_cuda_graphs(self, epoch: str, baseline_sig: bytes) -> None:
        self.evict_stashed_cuda_graphs()
        self.stashed = (epoch, baseline_sig)
        self.events.append(f"stash:{epoch}")

    def restore_stashed_cuda_graphs(self, expected_epoch: str) -> bytes:
        if self.stashed is None or self.stashed[0] != expected_epoch:
            raise RuntimeError(f"epoch mismatch: expected {expected_epoch}")
        ep, sig = self.stashed
        self.stashed = None
        self.current_graph_epoch = ep
        self.events.append(f"restore:{ep}")
        return sig

    def release_cuda_graphs(self, *, evict_stash: bool = True) -> None:
        self.events.append(f"release:evict={evict_stash}")
        if evict_stash:
            self.evict_stashed_cuda_graphs()

    def is_fully_idle(self) -> bool:
        return True

    def set_live_update_gate(self, closed: bool) -> None:
        self.events.append(f"gate:{closed}")

    def flush_cache(self) -> bool:
        self.events.append("flush")
        return True

    def init_all_attention_backends(self) -> None:
        self.events.append("init_backends")

    def init_all_cuda_graphs(self) -> None:
        if self.fail_next_graph_capture:
            self.fail_next_graph_capture = False
            raise RuntimeError("simulated CUDA graph capture OOM")
        self.events.append("init_graphs")

    def invalidate_cuda_graph_archive(self) -> None:
        self.events.append("invalidate_archive")

    def capture_model_signature(self) -> bytes:
        return self.sig

    def verify_model_signature(self, baseline: bytes) -> None:
        if baseline != self.sig:
            raise RuntimeError("signature mismatch")
        self.events.append("verify_sig")


class _TP2Supervisor:
    def __init__(self, updaters: Sequence[RankUpdater]) -> None:
        self.updaters = list(updaters)
        self.restarts: list[str] = []
        self.http_rec = StageRecord(
            role=ProcessRole.HTTP, rank=0, pid=10, generation=1, coverage_complete=True
        )
        self.detok_rec = StageRecord(
            role=ProcessRole.DETOKENIZER,
            rank=0,
            pid=11,
            generation=1,
            coverage_complete=True,
        )

    def expected_processes(self) -> Sequence[tuple[ProcessRole, int, int, int]]:
        return [
            (ProcessRole.HTTP, 0, 10, 1),
            (ProcessRole.DETOKENIZER, 0, 11, 1),
            *((ProcessRole.RANK, u._rank, u._pid, u._generation) for u in self.updaters),
        ]

    def collect_records(self, *, deadline_s: float = 30.0) -> list[StageRecord]:
        return [
            self.http_rec,
            self.detok_rec,
            *(u._snapshot_fn() for u in self.updaters),
        ]

    def run_rank_step(
        self,
        *,
        tx_id: str,
        step: RankStep,
        old_files: Optional[Mapping[str, Optional[str]]] = None,
        files: Optional[Mapping[str, Optional[str]]] = None,
        plan: Optional[Plan] = None,
        kernel_builds: Sequence[KernelBuild] = (),
        deadline_s: float = 120.0,
    ) -> list[RankStepReply]:
        wire_req = LiveUpdateWorkerReqInput(
            tx_id=tx_id,
            step=step.value,
            old_files=dict(old_files or {}),
            files=dict(files or {}),
            plan_payload=msgspec.to_builtins(plan) if plan is not None else None,
            kernel_builds_payload=[msgspec.to_builtins(b) for b in kernel_builds],
        )
        peers = [
            p
            for u in self.updaters[1:]
            for p in handle_scheduler_live_update_step(u, wire_req, tp_rank=u._rank).replies
        ]
        tp0 = handle_scheduler_live_update_step(
            self.updaters[0],
            wire_req,
            tp_rank=0,
            all_gather=lambda loc: [loc, *peers],
        )
        return decode_rank_step_replies([tp0])

    def warm_restart(self, *, tree_digest: str, **kwargs: Any) -> None:
        self.restarts.append(tree_digest)


def _model_forward_planner(*, changes: Sequence[FileChange], **kwargs: Any) -> Plan:
    if not changes:
        return Plan(level=Level.SWAP_ONLY)
    return Plan(
        level=Level.MODEL_FORWARD,
        rerun=(Stage.GRAPHS,),
        invalidate_graph_archive=True,
    )


class TestCudaGraphInstantRollback(CustomTestCase):
    def _build_env(
        self, tmp: str, *, allow_r0: bool = True, allow_r1: bool = True
    ) -> tuple[
        LiveUpdateManager,
        SourceTree,
        _StashableFakeScheduler,
        _StashableFakeScheduler,
        types.ModuleType,
        types.ModuleType,
    ]:
        root = Path(tmp) / "pkg"
        pkg = root / "srt" / "layers"
        pkg.mkdir(parents=True)
        (root / "__init__.py").write_text("")
        (root / "srt" / "__init__.py").write_text("")
        (pkg / "__init__.py").write_text("")
        src_v0 = "def score(x):\n    return x + 1\n"
        demo_file = pkg / "demo_op.py"
        demo_file.write_text(src_v0)

        tree = SourceTree(str(root))
        mod0 = types.ModuleType("sglang.srt.layers.demo_op")
        mod0.__file__ = str(demo_file)
        exec(compile(src_v0, str(demo_file), "exec"), mod0.__dict__)
        mod1 = types.ModuleType("sglang.srt.layers.demo_op")
        mod1.__file__ = str(demo_file)
        exec(compile(src_v0, str(demo_file), "exec"), mod1.__dict__)

        s0 = _StashableFakeScheduler(allow_stash=allow_r0)
        s1 = _StashableFakeScheduler(allow_stash=allow_r1)
        u0 = RankUpdater(
            rank=0,
            generation=1,
            scheduler=s0,
            pid=100,
            module_lookup_fn=lambda n: (
                mod0 if n == "sglang.srt.layers.demo_op" else None
            ),
            snapshot_fn=lambda: StageRecord(
                role=ProcessRole.RANK,
                rank=0,
                pid=100,
                generation=1,
                coverage_complete=True,
            ),
        )
        u1 = RankUpdater(
            rank=1,
            generation=1,
            scheduler=s1,
            pid=101,
            module_lookup_fn=lambda n: (
                mod1 if n == "sglang.srt.layers.demo_op" else None
            ),
            snapshot_fn=lambda: StageRecord(
                role=ProcessRole.RANK,
                rank=1,
                pid=101,
                generation=1,
                coverage_complete=True,
            ),
        )
        sup = _TP2Supervisor([u0, u1])
        mgr = LiveUpdateManager(
            source_tree=tree,
            supervisor=sup,
            plan_fn=_model_forward_planner,
            backend_certified=True,
        )
        return mgr, tree, s0, s1, mod0, mod1

    def test_tp2_unanimous_stash_and_instant_rollback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mgr, tree, s0, s1, mod0, mod1 = self._build_env(tmp)
            base = tree.digest()
            v1 = "def score(x):\n    return x + 10\n"
            com = mgr.commit(
                base_digest=base,
                files={"srt/layers/demo_op.py": v1},
            )
            self.assertTrue(com.success, com.message)
            self.assertEqual(mod0.score(5), 15)
            self.assertEqual(mod1.score(5), 15)
            self.assertEqual(s0.stashed_graph_epoch, "boot")
            self.assertEqual(s1.stashed_graph_epoch, "boot")
            self.assertEqual(s0.events.count("init_graphs"), 1)

            s0.events.clear()
            s1.events.clear()
            rb = mgr.rollback(base_digest=com.tree_digest)
            self.assertTrue(rb.success, rb.message)
            self.assertEqual(mod0.score(5), 6)
            self.assertEqual(mod1.score(5), 6)
            self.assertIn("release:evict=False", s0.events)
            self.assertIn("restore:boot", s0.events)
            self.assertNotIn("init_graphs", s0.events)
            self.assertIn("restore:boot", s1.events)
            self.assertNotIn("init_graphs", s1.events)

    def test_heterogeneous_tp_headroom_falls_back_cleanly(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mgr, tree, s0, s1, _, _ = self._build_env(
                tmp, allow_r0=True, allow_r1=False
            )
            base = tree.digest()
            com = mgr.commit(
                base_digest=base,
                files={"srt/layers/demo_op.py": "def score(x):\n    return x + 2\n"},
            )
            self.assertTrue(com.success, com.message)
            self.assertEqual(s0.stashed_graph_epoch, "")
            self.assertEqual(s1.stashed_graph_epoch, "")

            s0.events.clear()
            rb = mgr.rollback(base_digest=com.tree_digest)
            self.assertTrue(rb.success, rb.message)
            self.assertIn("init_graphs", s0.events)

    def test_two_step_commit_evicts_old_stash_and_cascades_rollback(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mgr, tree, s0, _, mod0, mod1 = self._build_env(tmp)
            base = tree.digest()
            com_b = mgr.commit(
                base_digest=base,
                files={"srt/layers/demo_op.py": "def score(x):\n    return x + 20\n"},
            )
            self.assertTrue(com_b.success, com_b.message)
            ep_b = s0.current_graph_epoch

            com_c = mgr.commit(
                base_digest=com_b.tree_digest,
                files={"srt/layers/demo_op.py": "def score(x):\n    return x + 30\n"},
            )
            self.assertTrue(com_c.success, com_c.message)
            self.assertIn("evict:boot", s0.events)
            self.assertEqual(s0.stashed_graph_epoch, ep_b)

            # Rollback 1 (C -> B): instant restore!
            s0.events.clear()
            rb1 = mgr.rollback(base_digest=com_c.tree_digest)
            self.assertTrue(rb1.success, rb1.message)
            self.assertEqual(mod0.score(5), 25)
            self.assertEqual(mod1.score(5), 25)
            self.assertIn(f"restore:{ep_b}", s0.events)
            self.assertNotIn("init_graphs", s0.events)

            # Rollback 2 (B -> A): stash now empty -> clean recapture fallback!
            s0.events.clear()
            rb2 = mgr.rollback(base_digest=rb1.tree_digest)
            self.assertTrue(rb2.success, rb2.message)
            self.assertEqual(mod0.score(5), 6)
            self.assertEqual(mod1.score(5), 6)
            self.assertIn("init_graphs", s0.events)

    def test_failed_rebuild_evicts_stash_on_undo(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mgr, tree, s0, _, mod0, mod1 = self._build_env(tmp)
            s0.fail_next_graph_capture = True
            com = mgr.commit(
                base_digest=tree.digest(),
                files={"srt/layers/demo_op.py": "def score(x):\n    return x + 99\n"},
            )
            self.assertFalse(com.success)
            self.assertEqual(s0.stashed_graph_epoch, "")
            self.assertEqual(mod0.score(5), 6)
            self.assertEqual(mod1.score(5), 6)

    def test_buffer_pointer_drift_evicts_stash_and_recaptures(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mgr, tree, s0, _, _, _ = self._build_env(tmp)
            com = mgr.commit(
                base_digest=tree.digest(),
                files={"srt/layers/demo_op.py": "def score(x):\n    return x + 7\n"},
            )
            self.assertTrue(com.success, com.message)
            s0.sig = b"sig-drifted"
            s0.events.clear()
            rb = mgr.rollback(base_digest=com.tree_digest)
            self.assertTrue(rb.success, rb.message)
            self.assertIn("evict:boot", s0.events)
            self.assertIn("init_graphs", s0.events)

    def test_tp2_post_swap_readiness_fallback_on_stash_and_restore(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            mgr, tree, s0, s1, mod0, mod1 = self._build_env(tmp)
            base = tree.digest()
            # 1) Rank 1 fails post-pause HBM check during stash| -> both ranks evict and recapture
            s1.stash_ready = False
            com1 = mgr.commit(
                base_digest=base,
                files={"srt/layers/demo_op.py": "def score(x):\n    return x + 11\n"},
            )
            self.assertTrue(com1.success, com1.message)
            self.assertIn("evict:boot", s0.events)
            self.assertIn("evict:boot", s1.events)
            self.assertEqual(s0.stashed_graph_epoch, "")
            self.assertEqual(s1.stashed_graph_epoch, "")

            # 2) Both ranks stash cleanly on next commit, then Rank 1 fails pre-resume HBM check on rollback
            s1.stash_ready = True
            ep_before_c2 = s0.current_graph_epoch
            com2 = mgr.commit(
                base_digest=com1.tree_digest,
                files={"srt/layers/demo_op.py": "def score(x):\n    return x + 22\n"},
            )
            self.assertTrue(com2.success, com2.message)
            self.assertEqual(s0.stashed_graph_epoch, ep_before_c2)
            self.assertEqual(s1.stashed_graph_epoch, ep_before_c2)

            s0.events.clear()
            s1.events.clear()
            s1.restore_ready = False
            rb = mgr.rollback(base_digest=com2.tree_digest)
            self.assertTrue(rb.success, rb.message)
            self.assertEqual(mod0.score(5), 16)
            self.assertEqual(mod1.score(5), 16)
            self.assertIn(f"evict:{ep_before_c2}", s0.events)
            self.assertIn(f"evict:{ep_before_c2}", s1.events)
            self.assertIn("init_backends", s0.events)
            self.assertIn("init_graphs", s0.events)
            self.assertIn("init_backends", s1.events)
            self.assertIn("init_graphs", s1.events)
            self.assertNotIn(f"restore:{ep_before_c2}", s0.events)
            self.assertNotIn(f"restore:{ep_before_c2}", s1.events)

    def test_mode2_vmm_pause_resume_direct_eviction_and_offload_guard(self) -> None:
        from unittest.mock import patch

        from sglang.srt.constants import GPU_MEMORY_TYPE_CUDA_GRAPH
        from sglang.srt.live_update.worker import SchedulerAdapter
        from sglang.srt.managers.io_struct import (
            ReleaseMemoryOccupationReqInput,
            ResumeMemoryOccupationReqInput,
        )
        from sglang.srt.managers.scheduler_components.weight_updater import (
            SchedulerWeightUpdaterManager,
        )
        from sglang.srt.model_executor.runner_utils.pool import (
            _CAPTURE_STREAM_NAME,
            get_graph_memory_saver_tag,
            set_global_graph_memory_pool,
        )
        from sglang.srt.runtime_context import get_context, get_resources, set_stream

        class _FakeStream:
            _next_id = 100

            def __init__(self, device: Any = "cuda:0") -> None:
                self.device = device
                _FakeStream._next_id += 1
                self.cuda_stream = _FakeStream._next_id

        class _FakeGraphRunner:
            def __init__(self, label: str, log: list[str]) -> None:
                self.label = label
                self.backend = types.SimpleNamespace(
                    cleanup=lambda: log.append(f"cleanup:{label}")
                )

        class _FakeTMS:
            def __init__(self, log: list[str], hbm_box: list[int]) -> None:
                self.enabled = True
                self.log = log
                self.hbm_box = hbm_box

            def pause(self, tag: str) -> None:
                self.log.append(f"pause:{tag}")
                if tag.startswith("cuda_graph_slot_"):
                    self.hbm_box[0] += 4 << 30

            def resume(self, tag: str) -> None:
                self.log.append(f"resume:{tag}")
                if tag.startswith("cuda_graph_slot_"):
                    self.hbm_box[0] -= 4 << 30

        log: list[str] = []
        hbm_box = [5 << 30]  # 5 GiB free initially
        tms = _FakeTMS(log, hbm_box)
        fake_model = types.SimpleNamespace(
            named_parameters=lambda: [("w", types.SimpleNamespace(data_ptr=lambda: 1000, shape=(4,), dtype="fp16"))],
            named_buffers=lambda: [],
        )
        eager = object()
        runner = types.SimpleNamespace(
            model=fake_model,
            attn_backend="attn_A",
            decode_cuda_graph_runner=_FakeGraphRunner("decode_A", log),
            prefill_cuda_graph_runner=_FakeGraphRunner("prefill_A", log),
            eager_runner=eager,
            graph_shared_output="out_A",
            decode_cuda_graph_captured=True,
            decode_cuda_graph_capture_bs=[1, 2],
            graph_memory_usage={"decode": 2.0, "prefill": 2.0},
            graph_time_usage={"decode": 1.0},
            lora_manager=None,
        )
        wu = types.SimpleNamespace(offload_tags=set())
        sched = types.SimpleNamespace(
            tp_worker=types.SimpleNamespace(model_runner=runner, model_runner_list=[runner]),
            draft_worker=None,
            uocr_runtime=None,
            memory_saver_adapter=tms,
            weight_updater=wu,
            tp_size=1,
            server_args=types.SimpleNamespace(nnodes=1),
            is_fully_idle=lambda: True,
        )
        adapter = SchedulerAdapter(sched)
        with (
            get_context().override_server_args(),
            get_resources().override(
                graph_tms_slot=0,
                graph_memory_pool=None,
                graph_pool_borrow=None,
                streams={},
            ),
        ):
            set_global_graph_memory_pool(("pool", 0))
            set_stream(_CAPTURE_STREAM_NAME, _FakeStream())
            self.assertEqual(get_graph_memory_saver_tag(), "cuda_graph_slot_0")

            # External offload_tags must block live-update idle quiescence
            self.assertTrue(adapter.is_fully_idle())
            wu.offload_tags.add(GPU_MEMORY_TYPE_CUDA_GRAPH)
            self.assertFalse(adapter.is_fully_idle())
            wu.offload_tags.clear()
            self.assertTrue(adapter.is_fully_idle())

            with (
                patch("torch.cuda.synchronize"),
                patch("torch.cuda.empty_cache"),
                patch("torch.cuda.Stream", side_effect=_FakeStream),
                patch(
                    "torch.cuda.mem_get_info",
                    side_effect=lambda *a, **kw: (hbm_box[0], 80 << 30),
                ),
                patch(
                    "torch.cuda.memory_snapshot",
                    return_value=[{"total_size": 4 << 30, "blocks": []}],
                ),
                patch(
                    "sglang.srt.mem_cache.host_memory.host_memory_headroom_bytes",
                    return_value=32 << 30,
                ),
            ):
                # Mode 2 can_stash credits active pool_bytes (5 GiB free + 4 GiB pool >= 8 GiB budget)
                self.assertTrue(adapter.can_stash_cuda_graphs())

                # Commit B: stash A (slot 0) -> pause(cuda_graph_slot_0), flip slot to 1
                sig_a = adapter.capture_model_signature()
                adapter.stash_cuda_graphs("boot", sig_a)
                self.assertEqual(log, ["pause:cuda_graph_slot_0"])
                self.assertEqual(get_resources().graph_tms_slot, 1)
                self.assertEqual(get_graph_memory_saver_tag(), "cuda_graph_slot_1")
                self.assertTrue(adapter._stashed_graph.tms_paused)
                self.assertEqual(adapter._stashed_graph.released_hbm_bytes, 4 << 30)
                self.assertTrue(adapter.check_graph_stash_ready("stash|boot|tx_b"))

                # Simulate B captured in slot 1
                set_global_graph_memory_pool(("pool", 1))
                runner.attn_backend = "attn_B"
                runner.decode_cuda_graph_runner = _FakeGraphRunner("decode_B", log)
                runner.prefill_cuda_graph_runner = _FakeGraphRunner("prefill_B", log)
                hbm_box[0] -= 4 << 30

                # External release_memory_occupation(["cuda_graph"]) while A is paused in slot 0:
                # must pause active slot 1 + legacy "cuda_graph" and NEVER touch slot 0!
                log.clear()
                with (
                    patch(
                        "sglang.srt.managers.scheduler_components.weight_updater.get_parallel",
                        return_value=types.SimpleNamespace(
                            tp_group=types.SimpleNamespace(cpu_group=None)
                        ),
                    ),
                    patch(
                        "sglang.srt.managers.scheduler_components.weight_updater.control_request_all_gather_object",
                        side_effect=lambda x: [x],
                    ),
                    patch(
                        "sglang.srt.managers.scheduler_components.weight_updater.control_request_barrier"
                    ),
                    patch("torch.get_device_module"),
                ):
                    wum = SchedulerWeightUpdaterManager(
                        tp_worker=sched.tp_worker,
                        draft_worker=None,
                        memory_saver_adapter=tms,
                        flush_cache=lambda: True,
                        is_fully_idle=lambda **kw: True,
                        scheduler= None,
                    )
                    wum.release_memory_occupation(
                        ReleaseMemoryOccupationReqInput(tags=[GPU_MEMORY_TYPE_CUDA_GRAPH])
                    )
                    self.assertEqual(
                        log, ["pause:cuda_graph_slot_1", "pause:cuda_graph"]
                    )
                    log.clear()
                    wum.resume_memory_occupation(
                        ResumeMemoryOccupationReqInput(tags=[GPU_MEMORY_TYPE_CUDA_GRAPH])
                    )
                    self.assertEqual(
                        log, ["resume:cuda_graph", "resume:cuda_graph_slot_1"]
                    )

                # Rollback B -> A: release B (evict_stash=False), then restore A (resume slot 0)
                log.clear()
                adapter.release_cuda_graphs(evict_stash=False)
                hbm_box[0] += 4 << 30
                self.assertEqual(log, ["cleanup:decode_B", "cleanup:prefill_B"])
                self.assertTrue(adapter.check_graph_stash_ready("restore|boot"))
                adapter.restore_stashed_cuda_graphs("boot")
                self.assertEqual(
                    log,
                    ["cleanup:decode_B", "cleanup:prefill_B", "resume:cuda_graph_slot_0"],
                )
                self.assertEqual(get_resources().graph_tms_slot, 0)
                self.assertIsNone(adapter._stashed_graph)
                self.assertEqual(runner.attn_backend, "attn_A")

                # Now test A -> B -> C direct paused eviction without calling resume(A)!
                log.clear()
                adapter.stash_cuda_graphs("boot", sig_a)
                self.assertEqual(log, ["pause:cuda_graph_slot_0"])
                set_global_graph_memory_pool(("pool", 1))
                runner.decode_cuda_graph_runner = _FakeGraphRunner("decode_B2", log)
                runner.prefill_cuda_graph_runner = _FakeGraphRunner("prefill_B2", log)
                hbm_box[0] -= 4 << 30

                log.clear()
                adapter.stash_cuda_graphs("tx_b2", sig_a)
                # Must clean up paused A directly and pause B2 (slot 1) without ANY resume:cuda_graph_slot_0!
                self.assertEqual(
                    log,
                    [
                        "cleanup:decode_A",
                        "cleanup:prefill_A",
                        "pause:cuda_graph_slot_1",
                    ],
                )
                self.assertEqual(get_resources().graph_tms_slot, 0)


if __name__ == "__main__":
    unittest.main()
