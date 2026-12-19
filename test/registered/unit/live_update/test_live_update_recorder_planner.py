"""Unit tests for Live Update Part 1.3 (Recorder) and Part 1.4 (Differ + Planner)."""

from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Sequence

from sglang.srt.live_update.differ import diff_source
from sglang.srt.live_update.kernels import KernelBuild
from sglang.srt.live_update.plan import FileChange, Level, plan
from sglang.srt.live_update.recorder import (
    ProcessRole,
    Stage,
    StageRecord,
    load_records,
)
from sglang.srt.live_update.source_tree import SourceTree
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=15, suite="base-a-test-cpu")


class _FakeTritonAdapter:
    family: str = "triton.jit"

    def owns(self, path: str) -> bool:
        return path.endswith(".py")

    def build(
        self, tree: SourceTree, paths: Sequence[str], out_dir: str
    ) -> list[KernelBuild]:
        return []

    def activate(self, builds: Sequence[KernelBuild]) -> dict[str, str]:
        return {}

    def rollback(self, previous: dict[str, str]) -> None:
        return None


class TestDifferAndPlanner(CustomTestCase):
    def test_differ_comment_and_docstring_noop(self):
        old = 'def f(x):\n    """old doc"""\n    return x + 1\n'
        new = 'def f(x):\n    """new doc"""\n    # comment\n    return x + 1\n'
        d = diff_source(old, new)
        self.assertEqual(d.changed, ())
        self.assertEqual(d.refused, ())

    def test_differ_trailing_literal_default_vs_required_kwonly(self):
        old = "def f(a, b=1):\n    return a + b\n"
        ok_new = "def f(a, b=2, c=None, *, flag=False):\n    return a + b\n"
        d_ok = diff_source(old, ok_new)
        self.assertEqual(d_ok.changed, ("f",))
        self.assertEqual(d_ok.refused, ())

        # Required kwonly parameter (kw_default is None in AST) MUST be refused!
        bad_new = "def f(a, b=1, *, req_kw):\n    return a + b\n"
        d_bad = diff_source(old, bad_new)
        self.assertEqual(d_bad.changed, ())
        self.assertTrue(any("incompatible_signature" in r for r in d_bad.refused))

    def test_differ_private_helper_vs_public_helper(self):
        old = "def run(x):\n    return x + 1\n"
        priv_new = (
            "def _helper(y):\n    return y * 2\n\ndef run(x):\n    return _helper(x)\n"
        )
        d_priv = diff_source(old, priv_new)
        self.assertEqual(d_priv.changed, ("run",))
        self.assertEqual(len(d_priv.added), 1)
        self.assertEqual(d_priv.added[0].qualname, "_helper")
        self.assertEqual(d_priv.added[0].callers, ("run",))
        self.assertEqual(d_priv.refused, ())

        # Public helper is refused in Stage A (could be imported across modules)
        pub_new = "def public_helper(y):\n    return y * 2\n\ndef run(x):\n    return public_helper(x)\n"
        d_pub = diff_source(old, pub_new)
        self.assertTrue(any("definition_added" in r for r in d_pub.refused))

    def test_differ_kernel_decorator_classification(self):
        old = "import triton\n@triton.jit\ndef _k(ptr):\n    pass\n"
        new = "import triton\n@triton.jit\ndef _k(ptr):\n    ptr = ptr\n"
        d = diff_source(old, new)
        self.assertEqual(d.kernel_functions, (("_k", "triton.jit"),))
        self.assertEqual(d.refused, ())

    def test_planner_consumer_union_blocks_shared_helper_when_runtime_disabled(self):
        with tempfile.TemporaryDirectory() as tmp:
            pkg = Path(tmp) / "sglang"
            (pkg / "srt" / "model_executor").mkdir(parents=True)
            (pkg / "srt" / "managers").mkdir(parents=True)
            fm_old = (
                "class ForwardMode:\n    def is_decode(self):\n        return True\n"
            )
            fm_new = (
                "class ForwardMode:\n    def is_decode(self):\n        return False\n"
            )
            (pkg / "srt" / "model_executor" / "forward_mode.py").write_text(fm_old)
            (pkg / "srt" / "managers" / "scheduler.py").write_text(
                "from sglang.srt.model_executor.forward_mode import ForwardMode\n"
                "def step(m: ForwardMode):\n    return m.is_decode()\n"
            )
            stree = SourceTree(str(pkg))
            # Record ONLY has Stage.GRAPHS (t=0 before scheduler step ran!)
            rec = StageRecord(
                pid=10,
                role=ProcessRole.RANK,
                coverage_complete=True,
                functions={
                    "srt/model_executor/forward_mode.py::ForwardMode.is_decode": {
                        Stage.GRAPHS: ()
                    }
                },
                loaded_files=("srt/model_executor/forward_mode.py",),
            )
            ch = [
                FileChange(
                    path="srt/model_executor/forward_mode.py",
                    old=fm_old,
                    new=fm_new,
                )
            ]
            # Stage A (allow_live_runtime=False): MUST escalate to WARM_RESTART!
            p_a = plan(
                changes=ch,
                records=[rec],
                source_tree=stree,
                backend_certified=True,
                allow_live_runtime=False,
            )
            self.assertEqual(p_a.level, Level.WARM_RESTART)
            self.assertTrue(p_a.reenter_event_loop)
            self.assertTrue(p_a.invalidate_graph_archive)

            # Stage B (allow_live_runtime=True): runs MODEL_FORWARD + reenter_event_loop!
            p_b = plan(
                changes=ch,
                records=[rec],
                source_tree=stree,
                backend_certified=True,
                allow_live_runtime=True,
            )
            self.assertEqual(p_b.level, Level.MODEL_FORWARD)
            self.assertTrue(p_b.reenter_event_loop)
            self.assertEqual(p_b.rerun, (Stage.GRAPHS,))

    def test_planner_preserves_reload_weights_on_full_restart(self):
        ch = [
            FileChange(
                path="srt/server_args.py",
                old="X = 1\n",
                new="X = 2\n",
            ),
            FileChange(
                path="srt/model_loader/loader.py",
                old="def load_model():\n    return 1\n",
                new="def load_model():\n    return 2\n",
            ),
        ]
        rec = StageRecord(pid=1, role=ProcessRole.RANK, coverage_complete=True)
        p = plan(changes=ch, records=[rec], backend_certified=True)
        self.assertEqual(p.level, Level.FULL_RESTART)
        self.assertTrue(p.reload_weights)

    def test_r2_acceptance_private_http_direct_weight_and_mixed_family(self):
        with tempfile.TemporaryDirectory() as tmp:
            pkg = Path(tmp) / "sglang"
            (pkg / "srt" / "configs").mkdir(parents=True)
            (pkg / "kernels").mkdir(parents=True)
            stree = SourceTree(str(pkg))

            # 1. Private HTTP method (`ModelConfig._derive_context_length`) -> FULL_RESTART!
            mc_old = "class ModelConfig:\n    def _derive_context_length(self):\n        return 4096\n"
            mc_new = "class ModelConfig:\n    def _derive_context_length(self):\n        return 8192\n"
            http_rec = StageRecord(
                pid=10,
                role=ProcessRole.HTTP,
                coverage_complete=True,
                functions={
                    "srt/configs/model_config.py::ModelConfig._derive_context_length": {
                        Stage.BOOT: ()
                    }
                },
                loaded_files=("srt/configs/model_config.py",),
            )
            rank_rec = StageRecord(
                pid=11, role=ProcessRole.RANK, coverage_complete=True
            )
            p_priv = plan(
                changes=[
                    FileChange(
                        path="srt/configs/model_config.py", old=mc_old, new=mc_new
                    )
                ],
                records=[http_rec, rank_rec],
                source_tree=stree,
                backend_certified=True,
            )
            self.assertEqual(p_priv.level, Level.FULL_RESTART)

            # 2. Direct Stage.WEIGHTS hit on `DeviceConfig.__init__` in `srt/configs/` -> WEIGHT!
            dc_old = "class DeviceConfig:\n    def __init__(self):\n        self.d = 'cuda'\n"
            dc_new = (
                "class DeviceConfig:\n    def __init__(self):\n        self.d = 'cpu'\n"
            )
            rank_w = StageRecord(
                pid=11,
                role=ProcessRole.RANK,
                coverage_complete=True,
                functions={
                    "srt/configs/device_config.py::DeviceConfig.__init__": {
                        Stage.WEIGHTS: ()
                    }
                },
            )
            p_w = plan(
                changes=[
                    FileChange(
                        path="srt/configs/device_config.py", old=dc_old, new=dc_new
                    )
                ],
                records=[rank_w],
                source_tree=stree,
                backend_certified=True,
            )
            self.assertEqual(p_w.level, Level.WEIGHT)
            self.assertTrue(p_w.reload_weights)

            # 3. Mixed-family file (Triton + CuTe): editing only Triton records ('kernels/mix.py', 'triton.jit')
            mix_old = (
                "import triton, cute\n"
                "@triton.jit\ndef hot(p): pass\n"
                "def launch_hot(p): return hot(p)\n"
                "@cute.kernel\ndef cold(p): pass\n"
            )
            mix_new = (
                "import triton, cute\n"
                "@triton.jit\ndef hot(p):\n    p = p\n"
                "def launch_hot(p): return hot(p)\n"
                "@cute.kernel\ndef cold(p): pass\n"
            )

            class _CuteAdapter(_FakeTritonAdapter):
                family: str = "cute.kernel"

            rank_mix = StageRecord(
                pid=11,
                role=ProcessRole.RANK,
                coverage_complete=True,
                functions={
                    "srt/model_loader/loader.py::DefaultModelLoader.load_model": {
                        Stage.WEIGHTS: ()
                    },
                    "kernels/mix.py::launch_hot": {Stage.FWD: ()},
                },
            )
            p_mix = plan(
                changes=[FileChange(path="kernels/mix.py", old=mix_old, new=mix_new)],
                records=[rank_mix],
                source_tree=stree,
                kernels=[_FakeTritonAdapter(), _CuteAdapter()],
                backend_certified=True,
            )
            self.assertEqual(p_mix.level, Level.MODEL_FORWARD)
            self.assertEqual(p_mix.kernel_families, (("kernels/mix.py", "triton.jit"),))

            # 4. Dropping default on posonly arg (`def f(a=1, /) -> def f(a, /)`) & moving def across import
            self.assertTrue(
                diff_source(
                    "def f(a=1, /): return a\n", "def f(a, /): return a\n"
                ).refused
            )
            self.assertTrue(
                diff_source(
                    "v = 1\ndef f(x=v): return x\nfrom math import pi as v\n",
                    "v = 1\nfrom math import pi as v\ndef f(x=v): return x\n",
                ).refused
            )

    def test_recorder_subprocess_warmup_disarm_and_capture_scope(self):
        rec_file = (
            Path(__file__).resolve().parents[4]
            / "python/sglang/srt/live_update/recorder.py"
        )
        with tempfile.TemporaryDirectory() as tmp:
            pkg = Path(tmp) / "sglang"
            (pkg / "srt" / "managers").mkdir(parents=True)
            (pkg / "srt" / "model_executor").mkdir(parents=True)
            (pkg / "srt" / "models").mkdir(parents=True)
            (pkg / "srt" / "model_loader").mkdir(parents=True)
            for d in (
                pkg,
                pkg / "srt",
                pkg / "srt" / "managers",
                pkg / "srt" / "model_executor",
                pkg / "srt" / "models",
                pkg / "srt" / "model_loader",
            ):
                (d / "__init__.py").write_text("")
            (pkg / "srt" / "model_loader" / "loader.py").write_text(
                "def _initialize_model(): pass\n"
                "class DefaultModelLoader:\n"
                "    def load_model(self): pass\n"
            )
            (pkg / "srt" / "managers" / "scheduler.py").write_text(
                "from sglang.srt.model_loader.loader import DefaultModelLoader, _initialize_model\n"
                "class Scheduler:\n"
                "    def init_tp_model_worker(self):\n"
                "        _initialize_model()\n"
                "        DefaultModelLoader().load_model()\n"
                "    def init_memory_pools(self): pass\n"
                "    def init_all_attention_backends(self): pass\n"
                "    def init_all_cuda_graphs(self):\n"
                "        from sglang.srt.models.m import fwd_fn\n"
                "        fwd_fn()\n"
                "    def init_model_worker(self):\n"
                "        self.init_tp_model_worker()\n"
                "        self.init_memory_pools()\n"
                "        self.init_all_attention_backends()\n"
                "        self.init_all_cuda_graphs()\n"
                "\n"
                "def _dispatch_event_loop_once(fn):\n"
                "    fn()\n"
            )
            (pkg / "srt" / "model_executor" / "model_runner.py").write_text(
                "class ModelRunner:\n    def forward(self, fn):\n        return fn()\n"
            )
            (pkg / "srt" / "models" / "m.py").write_text(
                "def fwd_fn(): return 1\n"
                "def post_disarm_unrecorded(): return 2\n"
                "def lazy_captured_fn(): return 3\n"
            )
            out_dir = Path(tmp) / "out"
            driver = (
                "import importlib.util, os, sys\n"
                f"sys.path.insert(0, {str(Path(tmp))!r})\n"
                f"os.environ['SGLANG_LIVE_UPDATE_PKG_ROOT'] = {str(pkg)!r}\n"
                f"spec = importlib.util.spec_from_file_location('_rec', {str(rec_file)!r})\n"
                "rec = importlib.util.module_from_spec(spec)\n"
                "sys.modules['_rec'] = rec\n"
                "spec.loader.exec_module(rec)\n"
                f"rec.arm({str(out_dir)!r})\n"
                "assert rec.snapshot().coverage_complete is False\n"
                "from sglang.srt.managers.scheduler import Scheduler, _dispatch_event_loop_once\n"
                "from sglang.srt.model_executor.model_runner import ModelRunner\n"
                "from sglang.srt.models import m\n"
                "s = Scheduler(); r = ModelRunner()\n"
                "s.init_model_worker()\n"
                "_dispatch_event_loop_once(lambda: r.forward(m.fwd_fn))\n"
                "rec.disarm()\n"
                "assert rec.snapshot().coverage_complete is True\n"
                "m.post_disarm_unrecorded()\n"
                "with rec.capture_scope(rec.Stage.GRAPHS):\n"
                "    m.lazy_captured_fn()\n"
                "snap = rec.snapshot()\n"
                "assert snap is not None and snap.role == rec.ProcessRole.RANK\n"
                "assert 'srt/models/m.py::fwd_fn' in snap.functions\n"
                "assert 'srt/models/m.py::post_disarm_unrecorded' not in snap.functions\n"
                "assert 'srt/models/m.py::lazy_captured_fn' in snap.functions\n"
            )
            env = dict(os.environ)
            msgspec_dir = str(Path(__import__("msgspec").__file__).resolve().parents[1])
            env["PYTHONPATH"] = f"{tmp}:{msgspec_dir}"
            res = subprocess.run(
                [sys.executable, "-c", driver], env=env, capture_output=True, text=True
            )
            self.assertEqual(res.returncode, 0, msg=res.stderr)
            loaded = load_records([str(out_dir)])
            self.assertEqual(len(loaded), 1)
            self.assertIn("srt/models/m.py::lazy_captured_fn", loaded[0].functions)

    def test_audit_regressions_differ_planner_and_sourcetree(self):
        # 1. Positional-only parameter edit does not raise TypeError
        d_pos = diff_source(
            "def f(x, /):\n    return x\n", "def f(x, /):\n    return x + 1\n"
        )
        self.assertEqual(d_pos.changed, ("f",))
        self.assertEqual(d_pos.refused, ())

        # 2. Moving def across executable statement is refused
        d_ord = diff_source(
            "x = 1\ndef f(v=x):\n    return v\nx = 2\n",
            "x = 1\nx = 2\ndef f(v=x):\n    return v\n",
        )
        self.assertTrue(d_ord.refused)

        # 3. Removing a relative import is refused
        d_rel = diff_source(
            "from .sub import g\ndef f(): return 1\n", "def f(): return 1\n"
        )
        self.assertTrue(d_rel.refused)

        # 4. Module-alias caller (`import sglang.srt.models.owned as model; model.calc()`)
        #    + HTTP BOOT function hit + quantization WEIGHTS hit + refused graph obligation
        with tempfile.TemporaryDirectory() as tmp:
            pkg = Path(tmp) / "sglang"
            (pkg / "srt" / "models").mkdir(parents=True)
            (pkg / "srt" / "managers").mkdir(parents=True)
            (pkg / "srt" / "models" / "owned.py").write_text("def calc(): return 1\n")
            (pkg / "srt" / "managers" / "scheduler.py").write_text(
                "import sglang.srt.models.owned as model\ndef step(): return model.calc()\n"
            )
            stree = SourceTree(str(pkg))
            rank_rec = StageRecord(
                pid=2,
                role=ProcessRole.RANK,
                coverage_complete=True,
                functions={"srt/models/owned.py::calc": {Stage.GRAPHS: ()}},
                loaded_files=("srt/models/owned.py",),
            )
            p_alias = plan(
                changes=[
                    FileChange(
                        path="srt/models/owned.py",
                        old="def calc(): return 1\n",
                        new="def calc(): return 2\n",
                    )
                ],
                records=[rank_rec],
                source_tree=stree,
                backend_certified=True,
                allow_live_runtime=False,
            )
            self.assertEqual(p_alias.level, Level.WARM_RESTART)
            self.assertTrue(p_alias.reenter_event_loop)

            # HTTP BOOT function hit escalates to FULL_RESTART
            http_rec = StageRecord(
                pid=1,
                role=ProcessRole.HTTP,
                coverage_complete=True,
                functions={"srt/models/owned.py::calc": {Stage.BOOT: ()}},
                loaded_files=("srt/models/owned.py",),
            )
            p_http = plan(
                changes=[
                    FileChange(
                        path="srt/models/owned.py",
                        old="def calc(): return 1\n",
                        new="def calc(): return 2\n",
                    )
                ],
                records=[http_rec, rank_rec],
                source_tree=stree,
                backend_certified=True,
            )
            self.assertEqual(p_http.level, Level.FULL_RESTART)

            # SourceTree rollback if _invalidate_pyc_for raises after os.replace
            orig_inv = stree._invalidate_pyc_for

            def _boom(target):
                if target.name == "owned.py" and target.read_text() == "NEW":
                    raise OSError("simulated pyc failure")
                orig_inv(target)

            stree._invalidate_pyc_for = _boom  # type: ignore[method-assign]
            with self.assertRaises(OSError):
                stree.write({"srt/models/owned.py": "NEW"})
            self.assertEqual(
                (pkg / "srt" / "models" / "owned.py").read_text(),
                "def calc(): return 1\n",
            )


if __name__ == "__main__":
    import unittest

    unittest.main()
