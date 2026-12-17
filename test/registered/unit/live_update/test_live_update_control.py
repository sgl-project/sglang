# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Part 1.2 SourceTree and Part 1.6 LiveUpdateManager / RankUpdater."""

from __future__ import annotations

import asyncio
import os
import sys
import tempfile
import types
import unittest
from http import HTTPStatus
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence
from unittest.mock import MagicMock, patch

import msgspec

from sglang.srt.environ import envs
from sglang.srt.live_update.__main__ import _build_client_payload
from sglang.srt.live_update.__main__ import main as cli_main
from sglang.srt.live_update.kernels import KernelAdapter, KernelBuild
from sglang.srt.live_update.manager import (
    EngineState,
    LiveUpdateManager,
    RankStep,
    RankStepReply,
    RankUpdater,
    decode_rank_step_replies,
    handle_scheduler_live_update_step,
)
from sglang.srt.live_update.plan import FileChange, FunctionPlan, Level, Plan
from sglang.srt.live_update.recorder import ProcessRole, Stage, StageRecord
from sglang.srt.live_update.scheduler import LiveUpdateLoopReentry
from sglang.srt.live_update.source_tree import (
    InvalidSourcePathError,
    SourceTree,
    StaleTreeError,
)
from sglang.srt.live_update.stages import ResetRegistry, WeightCorruptedError
from sglang.srt.live_update.swap import FunctionUndo, SwapReport
from sglang.srt.managers.io_struct import LiveUpdateReqInput, LiveUpdateWorkerReqInput
from sglang.srt.runtime_context import override_platform, publish, reset_context
from sglang.srt.server_args import prepare_server_args
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=15, suite="base-a-test-cpu")


class _FakeRankScheduler:
    def __init__(self) -> None:
        self.idle = True
        self.gated = False
        self.events: list[str] = []
        self.corrupt_weights = False
        self.raise_loop_reentry = False
        self.on_rebuild_hook: Optional[Any] = None

    def is_fully_idle(self) -> bool:
        if self.raise_loop_reentry:
            raise LiveUpdateLoopReentry("bounce loop")
        if not self.idle:
            self.idle = True
            return False
        return True

    def set_live_update_gate(self, closed: bool) -> None:
        self.gated = closed
        self.events.append(f"gate:{'closed' if closed else 'open'}")

    def flush_cache(self) -> bool:
        self.events.append("flush_cache")
        return True

    def init_all_attention_backends(self) -> None:
        self.events.append("init_backends")

    def init_all_cuda_graphs(self) -> None:
        if self.on_rebuild_hook is not None:
            self.on_rebuild_hook()
        self.events.append("init_graphs")

    def invalidate_cuda_graph_archive(self) -> None:
        self.events.append("invalidate_archive")

    def release_cuda_graphs(self) -> None:
        self.events.append("release_graphs")

    def capture_model_signature(self) -> bytes:
        return b"model-sig-v1"

    def verify_model_signature(self, baseline: bytes) -> None:
        if self.corrupt_weights:
            raise WeightCorruptedError("weight pointer moved")
        if baseline != b"model-sig-v1":
            raise RuntimeError("model signature mismatch")
        self.events.append("verify_sig")

    def request_event_loop_reentry(self) -> None:
        self.events.append("loop_reentry")


def _real_module_swap_apply(
    *, module: types.ModuleType, old_src: str, new_src: str
) -> SwapReport:
    old_ns: dict[str, Any] = {}
    new_ns: dict[str, Any] = {}
    exec(compile(old_src, module.__name__, "exec"), old_ns)
    exec(compile(new_src, module.__name__, "exec"), new_ns)
    undos: list[FunctionUndo] = []
    changed: list[str] = []
    for name, new_obj in new_ns.items():
        if isinstance(new_obj, types.FunctionType) and isinstance(
            getattr(module, name, None), types.FunctionType
        ):
            live_fn = getattr(module, name)
            if live_fn.__code__.co_code != new_obj.__code__.co_code or (
                live_fn.__code__.co_consts != new_obj.__code__.co_consts
            ):
                undos.append(
                    FunctionUndo(
                        func=live_fn,
                        code=live_fn.__code__,
                        defaults=live_fn.__defaults__,
                        kwdefaults=live_fn.__kwdefaults__,
                    )
                )
                live_fn.__code__ = new_obj.__code__
                live_fn.__defaults__ = new_obj.__defaults__
                live_fn.__kwdefaults__ = new_obj.__kwdefaults__
                changed.append(name)
    return SwapReport(functions=tuple(changed), undo=tuple(undos))


def _real_module_swap_verify(*, module: types.ModuleType, expected_src: str) -> None:
    exp_ns: dict[str, Any] = {}
    exec(compile(expected_src, module.__name__, "exec"), exp_ns)
    for name, exp_obj in exp_ns.items():
        if isinstance(exp_obj, types.FunctionType):
            live_fn = getattr(module, name)
            if live_fn.__code__.co_consts != exp_obj.__code__.co_consts:
                raise RuntimeError(f"Code const mismatch on {name}")


def _real_module_swap_rollback(report: SwapReport) -> None:
    for item in report.undo:
        item.func.__code__ = item.code
        item.func.__defaults__ = item.defaults
        item.func.__kwdefaults__ = item.kwdefaults


def _fake_teardown(
    *,
    scheduler: _FakeRankScheduler,
    invalidate_archive: bool = False,
    release_graphs: bool = True,
) -> bytes:
    sig = scheduler.capture_model_signature()
    if invalidate_archive:
        scheduler.invalidate_cuda_graph_archive()
    if release_graphs:
        scheduler.release_cuda_graphs()
    return sig


def _fake_rebuild(
    *,
    scheduler: _FakeRankScheduler,
    rerun: Sequence[Stage],
    baseline_signature: bytes,
    resets: Optional[ResetRegistry] = None,
) -> None:
    for st in rerun:
        if st == Stage.BACKENDS:
            scheduler.init_all_attention_backends()
        elif st == Stage.GRAPHS:
            scheduler.init_all_cuda_graphs()
    scheduler.verify_model_signature(baseline_signature)


class _FakeJitAdapter(KernelAdapter):
    family = "jit"

    def __init__(self) -> None:
        self.events: list[str] = []
        self.bound: dict[str, str] = {"argmax_fp16": "sha-baseline-v1"}
        self.return_empty = False

    def owns(self, path: str) -> bool:
        return path.startswith("kernels/") and path.endswith(".cuh")

    def prepare(
        self,
        *,
        staged_tree: SourceTree,
        changed_paths: Sequence[str],
        active_kernels: Sequence[str],
    ) -> list[KernelBuild]:
        self.events.append("prepare")
        if self.return_empty:
            return []
        src_text = staged_tree.read(changed_paths[0]) or ""
        return [
            KernelBuild(
                name=k,
                path=f"/tmp/{k}.so",
                digest="sha-built-" + str(len(src_text)),
                family="jit",
            )
            for k in (active_kernels or ["argmax_fp16"])
        ]

    def activate(self, builds: Sequence[KernelBuild]) -> list[KernelBuild]:
        self.events.append("activate")
        replaced: list[KernelBuild] = []
        for b in builds:
            prev_dig = self.bound.get(b.name, "sha-baseline-v1")
            replaced.append(
                KernelBuild(
                    name=b.name,
                    path=(
                        "" if prev_dig == "sha-baseline-v1" else f"/tmp/{b.name}_old.so"
                    ),
                    digest=prev_dig,
                    family="jit",
                    is_baseline=(prev_dig == "sha-baseline-v1"),
                )
            )
            self.bound[b.name] = b.digest
        return replaced

    def verify(self, builds: Sequence[KernelBuild]) -> None:
        self.events.append("verify")
        for b in builds:
            if self.bound.get(b.name) != b.digest:
                raise RuntimeError(f"Kernel {b.name} not bound to {b.digest}")


class _FakeSupervisor:
    """Simulates SGLang TP=2 DP=1 where TP rank 0 all-gathers worker replies."""

    def __init__(
        self,
        http_rec: StageRecord,
        detok_rec: StageRecord,
        updaters: Sequence[RankUpdater],
    ) -> None:
        self.http_rec = http_rec
        self.detok_rec = detok_rec
        self.updaters = list(updaters)
        self.restarts: list[tuple[str, bool, bool, tuple[KernelBuild, ...]]] = []
        self.return_empty_on: set[RankStep] = set()
        self.drop_rank1_on: set[RankStep] = set()
        self.fail_restart = False

    def expected_processes(self) -> Sequence[tuple[ProcessRole, int, int, int]]:
        return [
            (self.http_rec.role, 0, self.http_rec.pid, self.http_rec.generation),
            (self.detok_rec.role, 0, self.detok_rec.pid, self.detok_rec.generation),
            *(
                (ProcessRole.RANK, u._rank, u._pid, u._generation)
                for u in self.updaters
            ),
        ]

    def collect_records(self, *, deadline_s: float = 30.0) -> list[StageRecord]:
        out = [self.http_rec, self.detok_rec]
        for u in self.updaters:
            rec = u._snapshot_fn()
            if rec is not None:
                out.append(rec)
        return out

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
        if step in self.return_empty_on:
            return []
        wire_req = LiveUpdateWorkerReqInput(
            tx_id=tx_id,
            step=step.value,
            old_files=dict(old_files or {}),
            files=dict(files or {}),
            plan_payload=msgspec.to_builtins(plan) if plan is not None else None,
            kernel_builds_payload=[msgspec.to_builtins(b) for b in kernel_builds],
        )
        # Simulate TP all_gather onto TP rank 0: each rank runs handle_scheduler_live_update_step ONCE!
        peer_payloads: list[dict[str, Any]] = []
        for u in self.updaters[1:]:
            if step in self.drop_rank1_on and u._rank == 1:
                continue
            w = handle_scheduler_live_update_step(u, wire_req, tp_rank=u._rank)
            peer_payloads.extend(w.replies)
        tp0_wire = handle_scheduler_live_update_step(
            self.updaters[0],
            wire_req,
            tp_rank=0,
            all_gather=lambda local_p: [local_p, *peer_payloads],
        )
        return decode_rank_step_replies([tp0_wire])

    def warm_restart(
        self,
        *,
        tree_digest: str,
        weight_digest: str,
        forward_digest: str,
        reload_weights: bool,
        invalidate_graph_archive: bool,
        active_kernels: Sequence[KernelBuild] = (),
        deadline_s: float = 120.0,
    ) -> None:
        if self.fail_restart:
            raise RuntimeError("warm_restart failed")
        self.restarts.append(
            (
                tree_digest,
                reload_weights,
                invalidate_graph_archive,
                tuple(active_kernels),
            )
        )


def _standin_planner(
    *,
    changes: Sequence[FileChange],
    records: Sequence[StageRecord],
    source_tree: Optional[SourceTree] = None,
    kernels: Sequence[KernelAdapter] = (),
    expected_processes: Sequence[Any] = (),
    weight_changed: bool = False,
    forward_changed: bool = False,
    backend_certified: bool = False,
    allow_live_runtime: bool = False,
) -> Plan:
    if not changes:
        return Plan(level=Level.SWAP_ONLY)

    for ch in changes:
        if ch.old is None or ch.new is None:
            return Plan(
                level=Level.WEIGHT if weight_changed else Level.WARM_RESTART,
                reload_weights=weight_changed,
                invalidate_graph_archive=forward_changed or weight_changed,
                refused=(f"{ch.path}: file added or deleted",),
            )
        old_scales = [
            ln for ln in ch.old.splitlines() if ln.lstrip().startswith("SCALE =")
        ]
        new_scales = [
            ln for ln in ch.new.splitlines() if ln.lstrip().startswith("SCALE =")
        ]
        if old_scales != new_scales:
            return Plan(
                level=Level.WEIGHT if weight_changed else Level.WARM_RESTART,
                reload_weights=weight_changed,
                invalidate_graph_archive=True,
                refused=(f"{ch.path}: module constant changed",),
            )
        for rec in records:
            if rec.role == ProcessRole.HTTP and any(
                k.startswith(f"{ch.path}::") for k in rec.functions
            ):
                return Plan(
                    level=Level.FULL_RESTART,
                    reload_weights=weight_changed,
                    invalidate_graph_archive=True,
                )
            if rec.is_rank and any(
                k.startswith(f"{ch.path}::") and Stage.WEIGHTS in st_map
                for k, st_map in rec.functions.items()
            ):
                return Plan(
                    level=Level.WEIGHT,
                    reload_weights=True,
                    invalidate_graph_archive=True,
                )

    k_paths = tuple(
        ch.path for ch in changes if any(adapter.owns(ch.path) for adapter in kernels)
    )
    if k_paths:
        lvl = Level.MODEL_FORWARD if backend_certified else Level.WARM_RESTART
        return Plan(
            level=lvl,
            rerun=(Stage.GRAPHS,) if lvl == Level.MODEL_FORWARD else (),
            kernel_paths=k_paths,
            invalidate_graph_archive=True,
        )

    if not forward_changed:
        return Plan(level=Level.SWAP_ONLY)

    lvl = Level.MODEL_FORWARD if backend_certified else Level.WARM_RESTART
    return Plan(
        level=lvl,
        rerun=(Stage.GRAPHS,) if lvl == Level.MODEL_FORWARD else (),
        functions=(
            FunctionPlan(
                function=f"{changes[0].path}::forward",
                level=lvl,
                stages={Stage.GRAPHS: ("capture",)},
            ),
        ),
        invalidate_graph_archive=True,
    )


class TestSourceTree(CustomTestCase):
    def test_file_signatures_expire_on_replacement_and_deletion(self):
        with tempfile.TemporaryDirectory() as tmp:
            tree = SourceTree(tmp)
            for n in range(32):
                tree.write({"a.py": f"version = {n}\n"})
                before = tree.digest()
                staged = tree.stage({"a.py": "version = -1\n"}, base_digest=before)
                try:
                    self.assertNotEqual(staged.digest(), before)
                    self.assertEqual(tree.digest(), before)
                    self.assertEqual(len(tree._sig_cache), 1)
                finally:
                    staged.discard_staged()
            tree.write({"a.py": None})
            self.assertFalse(tree._sig_cache)

    def test_independent_copy_binary_crlf_and_conservative_weight_digest(self):
        with tempfile.TemporaryDirectory() as tmp:
            base = Path(tmp)
            pkg = base / "pkg_orig"
            (pkg / "srt/models").mkdir(parents=True)
            (pkg / "kernels").mkdir(parents=True)

            granite = pkg / "srt/models/granitemoe.py"
            granite.write_text(
                '"""Doc."""\n'
                "def _split_expert_params_mapping():\n"
                "    return [('w1', 0)]\n"
                "class GraniteMoe:\n"
                "    def load_weights(self): return _split_expert_params_mapping()\n"
                "    def forward(self, x): return x + 1\n",
                encoding="utf-8",
            )
            # Binary .co kernel + CRLF file + in-repo symlink (like GGUF headers)!
            (pkg / "kernels/gfx950.co").write_bytes(b"\x7fELF\xff\x80\xfe\x00binary")
            (pkg / "kernels/crlf.cuh").write_bytes(b"// line1\r\n// line2\r\n")
            os.symlink(granite, pkg / "srt/models/linked_header.py")

            tree = SourceTree.copy_from(pkg, base / "engine_tree")
            d0 = tree.digest()
            w0 = tree.weight_digest()

            # 1) Mutating original checkout in-place does NOT alter engine SourceTree!
            granite.write_text("MUTATED_OUTSIDE = True\n", encoding="utf-8")
            self.assertEqual(tree.digest(), d0)
            self.assertFalse(
                (Path(tree.root) / "srt/models/linked_header.py").is_symlink()
            )

            # 2) Binary .co and CRLF bytes round-trip bit-for-bit!
            snap_bytes = tree.read_all_bytes()
            self.assertEqual(
                snap_bytes["kernels/gfx950.co"], b"\x7fELF\xff\x80\xfe\x00binary"
            )
            self.assertEqual(tree.read("kernels/crlf.cuh"), "// line1\r\n// line2\r\n")

            # 3) Editing _split_expert_params_mapping() changes weight_digest()!
            stg_helper = tree.stage(
                {
                    "srt/models/granitemoe.py": "def _split_expert_params_mapping():\n"
                    "    return [('w2_changed', 1)]\n"
                    "class GraniteMoe:\n"
                    "    def load_weights(self): return _split_expert_params_mapping()\n"
                    "    def forward(self, x): return x + 1\n"
                },
                base_digest=d0,
            )
            self.assertNotEqual(stg_helper.weight_digest(), w0)
            stg_helper.discard_staged()

            # 4) Comment-only edit leaves weight_digest and forward_digest unchanged!
            f0 = tree.forward_digest()
            stg_doc = tree.stage(
                {
                    "srt/models/granitemoe.py": '"""New doc."""\n# note\n'
                    "def _split_expert_params_mapping():\n"
                    "    return [('w1', 0)]\n"
                    "class GraniteMoe:\n"
                    "    def load_weights(self): return _split_expert_params_mapping()\n"
                    "    def forward(self, x): return x + 1\n"
                },
                base_digest=d0,
            )
            self.assertEqual(stg_doc.weight_digest(), w0)
            self.assertEqual(stg_doc.forward_digest(), f0)
            stg_doc.discard_staged()

            # 5) Path traversal, symlinks, and stale base_digest are refused!
            evil_link = Path(tree.root) / "srt/models/evil.py"
            os.symlink("/etc/hosts", evil_link)
            try:
                for bad in (
                    "",
                    "/etc/passwd",
                    "../x.py",
                    "a\\b.py",
                    "srt/models/evil.py",
                ):
                    with self.assertRaises(InvalidSourcePathError):
                        tree.read(bad)
            finally:
                evil_link.unlink(missing_ok=True)
            with self.assertRaises(StaleTreeError):
                tree.write({"kernels/crlf.cuh": "// x\r\n"}, base_digest="wrong")
            # Text write({binary: None}) fails preflight BEFORE deleting the binary!
            with self.assertRaises(UnicodeDecodeError):
                tree.write({"kernels/gfx950.co": None})
            self.assertEqual(tree.digest(), d0)


class TestServerArgsCliAndHttpRoute(CustomTestCase):
    @staticmethod
    def _resolve_dummy(
        extra: Sequence[str], *, is_cuda: bool = True, is_hip: bool = False
    ):
        args = prepare_server_args(["--model-path", "dummy", *extra])
        with override_platform(is_cuda=is_cuda, is_hip=is_hip):
            args.resolve_once()
        return args

    def test_cli_verify_payload_builder_and_server_args(self):
        self.assertEqual(cli_main(["stages"]), 0)
        self.assertEqual(cli_main(["verify"]), 0)

        with tempfile.TemporaryDirectory() as tmp:
            fp = Path(tmp) / "p.py"
            fp.write_bytes(b"a = 1\r\n")
            from sglang.srt.live_update.__main__ import _build_parser

            ns = _build_parser().parse_args(
                [
                    "commit",
                    "--base-digest",
                    "d0",
                    "--file",
                    f"srt/a.py={fp}",
                    "--delete",
                    "srt/old.py",
                ]
            )
            payload = _build_client_payload(ns)
            self.assertEqual(
                payload["files"], {"srt/a.py": "a = 1\r\n", "srt/old.py": None}
            )

        with self.assertRaisesRegex(ValueError, "non-NVIDIA-CUDA platform"):
            self._resolve_dummy(
                ["--enable-live-update", "--admin-api-key", "k"], is_cuda=False
            )
        with self.assertRaisesRegex(ValueError, "non-NVIDIA-CUDA platform"):
            self._resolve_dummy(
                ["--device", "cuda", "--enable-live-update", "--admin-api-key", "k"],
                is_cuda=True,
                is_hip=True,
            )
        with self.assertRaisesRegex(ValueError, "non-CUDA device"):
            self._resolve_dummy(
                [
                    "--device",
                    "cuda_typo",
                    "--enable-live-update",
                    "--admin-api-key",
                    "k",
                ]
            )
        if sys.version_info >= (3, 12):
            ok = self._resolve_dummy(
                [
                    "--device",
                    "cuda:0",
                    "--cuda-graph-max-bs-decode",
                    "16",
                    "--enable-live-update",
                    "--admin-api-key",
                    "k",
                ]
            )
            self.assertTrue(ok.enable_live_update)

        with envs.SGLANG_RUST_SERVER.override(True):
            with self.assertRaisesRegex(ValueError, "--enable-live-update"):
                self._resolve_dummy(
                    [
                        "--device",
                        "cuda",
                        "--enable-live-update",
                        "--admin-api-key",
                        "k",
                    ]
                )

        # Uninitialized worker step reply carries valid rank >= 0 and pid > 0!
        uninit_wire = handle_scheduler_live_update_step(
            None, LiveUpdateWorkerReqInput(tx_id="t", step="quiesce"), tp_rank=1
        )
        decoded = decode_rank_step_replies([uninit_wire])
        self.assertEqual(len(decoded), 1)
        self.assertEqual(decoded[0].rank, 1)
        self.assertFalse(decoded[0].ok)

    def test_http_route_status_codes_501_400_and_200(self):
        if sys.version_info < (3, 12):
            return
        from sglang.srt.entrypoints import http_server
        from sglang.srt.managers.tokenizer_control_mixin import TokenizerControlMixin

        args = self._resolve_dummy(
            ["--device", "cuda", "--enable-live-update", "--admin-api-key", "k"]
        )

        class _StubTM(TokenizerControlMixin):
            def __init__(self, sargs):
                self.server_args = sargs

            def auto_create_handle_loop(self):
                pass

        stub_tm = _StubTM(args)
        old_gs = http_server._global_state
        try:
            gs = MagicMock()
            gs.tokenizer_manager = stub_tm
            http_server._global_state = gs
            reset_context()
            self.addCleanup(reset_context)
            publish(args, role="test")

            # Unwired status -> 200 OK; unwired check -> 501 NOT_IMPLEMENTED; bad deadline -> 400!
            r_status = asyncio.run(
                http_server.live_update(LiveUpdateReqInput(phase="status"), MagicMock())
            )
            self.assertEqual(r_status.status_code, HTTPStatus.OK)

            r_501 = asyncio.run(
                http_server.live_update(LiveUpdateReqInput(phase="check"), MagicMock())
            )
            self.assertEqual(r_501.status_code, HTTPStatus.NOT_IMPLEMENTED)

            r_400 = asyncio.run(
                http_server.live_update(
                    LiveUpdateReqInput(deadline_s=-5.0), MagicMock()
                )
            )
            self.assertEqual(r_400.status_code, HTTPStatus.BAD_REQUEST)
        finally:
            http_server._global_state = old_gs


class TestMultiRankLiveUpdateManager(CustomTestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        root = Path(self._tmp.name) / "tree"
        (root / "srt/models").mkdir(parents=True)
        (root / "kernels").mkdir(parents=True)
        (root / "srt/models/toy_model.py").write_bytes(
            b"SCALE = 1.0\r\ndef forward():\r\n    return 1\r\n"
        )
        (root / "srt/models/other.py").write_bytes(b"def helper():\n    return 10\n")
        (root / "kernels/gfx950.co").write_bytes(b"\x7fELF\xff\x80\x01")
        (root / "kernels/decode.cuh").write_bytes(b"// v1\n")
        self.tree = SourceTree(str(root))

        self.mods0: dict[str, types.ModuleType] = {}
        self.mods1: dict[str, types.ModuleType] = {}
        m0 = types.ModuleType("sglang.srt.models.toy_model")
        m1 = types.ModuleType("sglang.srt.models.toy_model")
        exec("SCALE = 1.0\ndef forward():\n    return 1\n", m0.__dict__)
        exec("SCALE = 1.0\ndef forward():\n    return 1\n", m1.__dict__)
        self.mods0["sglang.srt.models.toy_model"] = m0
        self.mods1["sglang.srt.models.toy_model"] = m1

        self.sched0 = _FakeRankScheduler()
        self.sched1 = _FakeRankScheduler()
        self.k_coord = _FakeJitAdapter()
        self.k_rank0 = _FakeJitAdapter()
        self.k_rank1 = _FakeJitAdapter()

        self.http_rec = StageRecord(
            pid=100, role=ProcessRole.HTTP, coverage_complete=True
        )
        self.detok_rec = StageRecord(
            pid=101, role=ProcessRole.DETOKENIZER, coverage_complete=True
        )
        self.r0_rec = StageRecord(
            pid=200,
            role=ProcessRole.RANK,
            rank=0,
            generation=1,
            coverage_complete=True,
            loaded_kernels=("argmax_fp16",),
            functions={"srt/models/toy_model.py::forward": {Stage.GRAPHS: ("cap",)}},
        )
        self.r1_rec = StageRecord(
            pid=201,
            role=ProcessRole.RANK,
            rank=1,
            generation=1,
            coverage_complete=True,
            loaded_kernels=("argmax_fp16",),
            functions={"srt/models/toy_model.py::forward": {Stage.GRAPHS: ("cap",)}},
        )

        self.up0 = RankUpdater(
            rank=0,
            pid=200,
            generation=1,
            scheduler=self.sched0,
            kernels=[self.k_rank0],
            snapshot_fn=lambda: self.r0_rec,
            module_lookup_fn=lambda name: self.mods0.get(name),
            swap_apply_fn=_real_module_swap_apply,
            swap_verify_fn=_real_module_swap_verify,
            swap_rollback_fn=_real_module_swap_rollback,
            teardown_fn=_fake_teardown,
            rebuild_fn=_fake_rebuild,
        )
        self.up1 = RankUpdater(
            rank=1,
            pid=201,
            generation=1,
            scheduler=self.sched1,
            kernels=[self.k_rank1],
            snapshot_fn=lambda: self.r1_rec,
            module_lookup_fn=lambda name: self.mods1.get(name),
            swap_apply_fn=_real_module_swap_apply,
            swap_verify_fn=_real_module_swap_verify,
            swap_rollback_fn=_real_module_swap_rollback,
            teardown_fn=_fake_teardown,
            rebuild_fn=_fake_rebuild,
        )
        self.sup = _FakeSupervisor(self.http_rec, self.detok_rec, [self.up0, self.up1])
        self.mgr = LiveUpdateManager(
            source_tree=self.tree,
            supervisor=self.sup,
            kernels=[self.k_coord],
            plan_fn=_standin_planner,
            backend_certified=True,
        )

    def _commit_version(self, version):
        result = self.mgr.commit(
            base_digest=self.tree.digest(),
            files={
                "srt/models/toy_model.py": (
                    f"SCALE = 1.0\r\ndef forward():\r\n    return {version}\r\n"
                )
            },
        )
        self.assertTrue(result.success, result)
        return result.tree_digest

    def test_commit_rollback_shares_bytes_and_bounds_retained_versions(self):
        launch = self.tree.digest()
        trees = self.mgr._retained_trees
        binary = "kernels/gfx950.co"
        with patch.object(self.tree, "read_all_bytes", side_effect=AssertionError):
            for n in range(2, 34):
                digest = self._commit_version(n)
                if n == 2:
                    first = digest
                self.assertIs(trees[launch][binary], trees[digest][binary])
                self.assertTrue(self.mgr.rollback(base_digest=digest).success)
                self.assertEqual(self.mgr.status().rollback_depth, 0)
                self.assertEqual(self.tree.digest(), launch)
            self.assertEqual(self.mgr.status().retained_versions, 10)
            self.assertNotIn(first, trees)
            bad = self.mgr.restart(target_digest=first)
            self.assertFalse(bad.success)
            self.assertIn("evicted", bad.message)
            self.assertFalse(self.sup.restarts)
            self.assertEqual(self.tree.digest(), launch)
            self.assertTrue(self.mgr.restart(target_digest=digest).success)
            self.assertEqual(self.tree.digest(), digest)
            self.assertTrue(self.mgr.restart(target_digest=launch).success)
            self.assertEqual(self.tree.digest(), launch)

    def test_undo_targets_survive_noops_and_failed_finalize_at_capacity(self):
        launch = self.tree.digest()
        heads = [self._commit_version(n) for n in range(2, 16)]
        self.assertEqual(self.mgr.status().updates, len(heads))
        self.assertEqual(self.mgr.status().rollback_depth, 8)
        for i in range(15):
            noop = self.mgr.commit(
                base_digest=self.tree.digest(),
                files={"srt/models/other.py": f"# {i}\ndef helper():\n    return 10\n"},
            )
            self.assertTrue(noop.success, noop)
            self.assertEqual(noop.message, "noop")
        active = self.tree.digest()
        self.assertTrue(self.mgr.restart(target_digest=active).success)
        before = list(self.mgr._retained_trees)
        self.assertEqual(set(before), {launch, active, *heads[-9:-1]})
        self.sup.drop_rank1_on = {RankStep.FINALIZE}
        failed = self.mgr.commit(
            base_digest=active,
            files={
                "srt/models/toy_model.py": "SCALE = 1.0\ndef forward(): return -1\n"
            },
        )
        self.assertFalse(failed.success)
        self.sup.drop_rank1_on.clear()
        self.assertEqual(self.tree.digest(), active)
        self.assertEqual(list(self.mgr._retained_trees), before)
        for expected in reversed(heads[-9:-1]):
            result = self.mgr.rollback(base_digest=self.tree.digest())
            self.assertTrue(result.success, result)
            self.assertEqual(result.tree_digest, expected)
        self.assertEqual(self.mgr.status().updates, len(heads) - 8)
        self.assertEqual(self.mgr.status().rollback_depth, 0)
        self.assertIn("exhausted", self.mgr.rollback().message)
        self.assertTrue(self.mgr.restart(target_digest=launch).success)
        self.assertEqual(self.mgr.status().updates, 0)
        self.assertEqual(self.tree.digest(), launch)

    def test_restart_history_tracks_add_delete_and_binary_restore(self):
        launch = self.tree.digest()
        original = self.tree.read_all_bytes()
        binary = "kernels/gfx950.co"
        with patch.object(self.tree, "read_all_bytes", side_effect=AssertionError):
            for n in range(16):
                result = self.mgr.restart(
                    base_digest=self.tree.digest(),
                    files={binary: None, "extra.py": f"a = {n}\r\n"},
                )
                self.assertTrue(result.success, result)
                self.assertLessEqual(self.mgr.status().retained_versions, 10)
                self.assertNotIn(binary, self.mgr._retained_trees[result.tree_digest])
            self.assertTrue(self.mgr.restart(target_digest=launch).success)
        self.assertEqual(self.tree.read_all_bytes(), original)

    def test_commits_cross_file_noop_crlf_and_missing_finalize_recovery(self):
        d0 = self.tree.digest()
        c1 = self.mgr.commit(
            base_digest=d0,
            files={
                "srt/models/toy_model.py": "SCALE = 1.0\r\ndef forward():\r\n    return 2\r\n"
            },
        )
        self.assertTrue(c1.success)
        self.assertEqual(self.mods0["sglang.srt.models.toy_model"].forward(), 2)
        self.assertEqual(self.mods1["sglang.srt.models.toy_model"].forward(), 2)

        # Comment-only noop on a DIFFERENT file (other.py) merges undo_bytes cleanly!
        c_noop = self.mgr.commit(
            base_digest=c1.tree_digest,
            files={"srt/models/other.py": "# comment\ndef helper():\n    return 10\n"},
        )
        self.assertTrue(c_noop.success)
        self.assertEqual(c_noop.message, "noop")
        self.assertEqual(self.mgr.status().updates, 1)

        # Missing FINALIZE ack on next commit reverts disk to c_noop and preserves history!
        self.sup.drop_rank1_on = {RankStep.FINALIZE}
        bad_fin = self.mgr.commit(
            base_digest=c_noop.tree_digest,
            files={
                "srt/models/toy_model.py": "SCALE = 1.0\r\ndef forward():\r\n    return 88\r\n"
            },
        )
        self.assertFalse(bad_fin.success)
        self.assertEqual(self.tree.digest(), c_noop.tree_digest)
        self.assertEqual(self.mgr.status().updates, 1)
        self.sup.drop_rank1_on.clear()

        # Rollback undoes BOTH toy_model.py AND other.py's comment back to exact CRLF d0!
        rb = self.mgr.rollback()
        self.assertTrue(rb.success)
        self.assertEqual(rb.tree_digest, d0)
        self.assertEqual(self.tree.digest(), d0)
        self.assertEqual(self.mgr.status().updates, 0)

    def test_kernel_specialization_drift_and_same_head_restart_bindings(self):
        d0 = self.tree.digest()
        prep = self.mgr.prepare(
            base_digest=d0, files={"kernels/decode.cuh": "// v2_longer\n"}
        )
        self.assertTrue(prep.success)

        # New specialization loaded between prepare and quiesce aborts before releasing graphs!
        orig_r1 = self.r1_rec
        self.r1_rec = msgspec.structs.replace(
            orig_r1, loaded_kernels=("argmax_fp16", "argmax_bf16")
        )
        self.sched0.events.clear()
        drift = self.mgr.commit(base_digest=d0, tx_id=prep.tx_id)
        self.assertFalse(drift.success)
        self.assertIn("loaded kernel specializations changed", drift.message)
        self.assertNotIn("release_graphs", self.sched0.events)
        self.r1_rec = orig_r1

        # Clean kernel prepare + commit -> same-digest restart (both target_digest and files=) preserves active_kernels!
        prep2 = self.mgr.prepare(
            base_digest=d0, files={"kernels/decode.cuh": "// v2_longer\n"}
        )
        cmt = self.mgr.commit(base_digest=d0, tx_id=prep2.tx_id)
        self.assertTrue(cmt.success)
        rs_same = self.mgr.restart(
            base_digest=cmt.tree_digest,
            files={"kernels/decode.cuh": "// v2_longer\n"},
        )
        self.assertTrue(rs_same.success)
        self.assertEqual(len(self.sup.restarts[-1][3]), 1)

        # If a new specialization is loaded AFTER commit, rollback refuses instead of leaving stale binding!
        self.r1_rec = msgspec.structs.replace(
            orig_r1, loaded_kernels=("argmax_fp16", "argmax_bf16")
        )
        rb_drift = self.mgr.rollback()
        self.assertFalse(rb_drift.success)
        self.assertIn("loaded kernel specializations changed", rb_drift.message)
        self.r1_rec = orig_r1

        # Rollback restores baseline on both ranks!
        rb = self.mgr.rollback()
        self.assertTrue(rb.success)
        self.assertEqual(self.k_rank0.bound["argmax_fp16"], "sha-baseline-v1")
        self.assertEqual(self.k_rank1.bound["argmax_fp16"], "sha-baseline-v1")

    def test_stale_rebuild_import_and_restart_weight_taint_persistence(self):
        d0 = self.tree.digest()

        # 1) Unloaded module other.py dynamically imported inside verify_derived() triggers recovery!
        def _sneaky_derived_import():
            self.mods0["sglang.srt.models.other"] = types.ModuleType(
                "sglang.srt.models.other"
            )
            return 1

        self.up0.resets.register_derived_check(
            "lazy_import_probe",
            recompute=_sneaky_derived_import,
            current=lambda: 1,
        )
        try:
            imp_fail = self.mgr.commit(
                base_digest=d0,
                files={
                    "srt/models/toy_model.py": "SCALE = 1.0\r\ndef forward():\r\n    return 4\r\n",
                    "srt/models/other.py": "def helper():\n    return 20\n",
                },
            )
            self.assertFalse(imp_fail.success)
            self.assertIn("pre-write module", imp_fail.message)
            self.assertEqual(self.tree.digest(), d0)
        finally:
            self.up0.resets._derived.pop("lazy_import_probe", None)
            self.mods0.pop("sglang.srt.models.other", None)

        # 2) Failed weight-reloading restart + failed recovery keeps _weights_tainted=True & UNHEALTHY!
        self.sup.restarts.clear()
        self.sup.fail_restart = True
        rs_fail = self.mgr.restart(
            base_digest=d0,
            files={
                "srt/models/toy_model.py": "SCALE = 9.0\r\ndef forward():\r\n    return 1\r\n"
            },
        )
        self.assertFalse(rs_fail.success)
        self.assertEqual(self.mgr.status().state, EngineState.UNHEALTHY)

        # Unlocked busy/invalid-deadline rejections must NEVER overwrite UNHEALTHY!
        bad_dl = self.mgr.commit(base_digest=d0, deadline_s=-1.0)
        self.assertFalse(bad_dl.success)
        self.assertEqual(self.mgr.status().state, EngineState.UNHEALTHY)
        self.assertEqual(self.mgr.status().state, EngineState.UNHEALTHY)

        self.sup.fail_restart = False
        rs_rec = self.mgr.restart(target_digest=d0)
        self.assertTrue(rs_rec.success)
        self.assertTrue(self.sup.restarts[-1][1])  # reload_weights == True!
        self.assertEqual(self.tree.digest(), d0)


if __name__ == "__main__":
    unittest.main()
