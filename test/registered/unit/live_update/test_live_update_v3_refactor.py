from __future__ import annotations

import enum
from pathlib import Path
import sys
import tempfile
import types

import pytest

from sglang.srt.live_update import kernels, plan, recorder, swap
from sglang.srt.live_update.plan import FileChange, Level
from sglang.srt.live_update.recorder import ProcessRole, Stage, StageRecord
from sglang.srt.live_update.source_tree import SourceTree
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def test_monitoring_gap_latched_on_disarm_and_enforced_by_plan() -> None:
    prev = recorder._STATE
    try:
        recorder._STATE = None
        with tempfile.TemporaryDirectory() as td:
            recorder.arm(td)
            st = recorder._STATE
            assert st is not None and st.monitoring_gap is False
            recorder.disarm()
            assert st.monitoring_gap is True
            # Re-arming does NOT clear monitoring_gap!
            recorder.arm(td)
            assert st.monitoring_gap is True
            rec = st.to_record()
            assert rec.monitoring_gap is True
            recorder.disarm()
    finally:
        recorder._STATE = prev

    with tempfile.TemporaryDirectory() as td:
        pkg = Path(td) / "sglang"
        (pkg / "srt" / "layers").mkdir(parents=True)
        rel = "srt/layers/sampler.py"
        s1 = "def sample(x): return x + 1\n"
        s2 = "def sample(x): return x + 2\n"
        (pkg / rel).write_text(s1)
        st_tree = SourceTree(str(pkg))
        chg = [FileChange(path=rel, old=s1, new=s2)]

        # Rank monitoring_gap -> WARM_RESTART
        r_gap = StageRecord(
            pid=2,
            role=ProcessRole.RANK,
            rank=0,
            coverage_complete=True,
            monitoring_gap=True,
            functions={f"{rel}::sample": {Stage.SERVE: ()}},
            loaded_files=(rel,),
        )
        p_rank = plan.plan(changes=chg, records=[r_gap], source_tree=st_tree, backend_certified=True, allow_live_runtime=True)
        assert p_rank.level == Level.WARM_RESTART
        assert any("monitoring_gap:rank" in s for s in p_rank.stale)

        # HTTP monitoring_gap -> FULL_RESTART
        h_gap = StageRecord(pid=1, role=ProcessRole.HTTP, rank=0, coverage_complete=True, monitoring_gap=True)
        r_ok = StageRecord(
            pid=2,
            role=ProcessRole.RANK,
            rank=0,
            coverage_complete=True,
            functions={f"{rel}::sample": {Stage.SERVE: ()}},
            loaded_files=(rel,),
        )
        p_http = plan.plan(changes=chg, records=[h_gap, r_ok], source_tree=st_tree, backend_certified=True, allow_live_runtime=True)
        assert p_http.level == Level.FULL_RESTART

        # WeightDaemon monitoring_gap -> WEIGHT + reload_weights=True
        wd_gap = StageRecord(pid=3, role=ProcessRole.WEIGHT_DAEMON, rank=0, coverage_complete=True, monitoring_gap=True)
        p_wd = plan.plan(changes=chg, records=[wd_gap, r_ok], source_tree=st_tree, backend_certified=True, allow_live_runtime=True)
        assert p_wd.level == Level.WEIGHT and p_wd.reload_weights is True


def test_code_as_data_raw_byte_invalidation_before_ast_noop() -> None:
    with tempfile.TemporaryDirectory() as td:
        pkg = Path(td) / "sglang"
        (pkg / "srt" / "layers").mkdir(parents=True)
        rel = "srt/layers/data_mod.py"
        s1 = "def f():\n    # comment v1\n    return 1\n"
        s2 = "def f():\n    # comment v2\n    return 1\n"
        (pkg / rel).write_text(s1)
        st_tree = SourceTree(str(pkg))
        r_cad = StageRecord(
            pid=2,
            role=ProcessRole.RANK,
            rank=0,
            coverage_complete=True,
            functions={f"{rel}::f": {Stage.FWD: ()}},
            code_as_data=(rel,),
            loaded_files=(rel,),
        )
        pl = plan.plan(changes=[FileChange(path=rel, old=s1, new=s2)], records=[r_cad], source_tree=st_tree, backend_certified=True, allow_live_runtime=True)
        assert pl.level == Level.WARM_RESTART
        assert any("code_as_data_changed" in r for r in pl.refused)


def test_swap_live_mutable_defaults_closures_and_targeted_verify() -> None:
    class Mode(enum.Enum):
        FAST = 1

    # 1. Mutable default constructed via helper (`make_cache()`) is caught live by swap.apply()!
    s1 = "def make_cache(): return {}\ndef f(x, cache=make_cache()):\n    return x + 1\n"
    s2 = s1.replace("x + 1", "x + 2")
    m = types.ModuleType("_ut_v3_mutdef")
    m.__file__ = "<v3_mutdef>"
    exec(compile(s1, "<v3_mutdef>", "exec", dont_inherit=True), m.__dict__)
    with pytest.raises(swap.Refused, match="mutable_default_state"):
        swap.apply(module=m, old_src=s1, new_src=s2)

    # 2. Immutable defaults (object sentinel, Enum) and super() __class__ closure ARE allowed!
    s_ok1 = (
        "SENT = object()\n"
        "class Base:\n"
        "    def run(self, x, s=SENT, m=Mode.FAST):\n"
        "        return x + 1\n"
        "class Sub(Base):\n"
        "    def run(self, x, s=SENT, m=Mode.FAST):\n"
        "        return super().run(x, s, m) + 10\n"
    )
    s_ok2 = s_ok1.replace("+ 10", "+ 20")
    m2 = types.ModuleType("_ut_v3_super")
    m2.__file__ = "<v3_super>"
    m2.__dict__["Mode"] = Mode
    exec(compile(s_ok1, "<v3_super>", "exec", dont_inherit=True), m2.__dict__)
    sub = m2.Sub()
    assert sub.run(5) == 16
    rep = swap.apply(module=m2, old_src=s_ok1, new_src=s_ok2)
    assert sub.run(5) == 26
    swap.verify(module=m2, expected_src=s_ok2, targets=["Sub.run"])
    swap.rollback(rep)
    assert sub.run(5) == 16


def test_triton_runtime_provenance_helper_bfs_and_direct_plan() -> None:
    """Verify _record_triton_launch records both kernel and cross-file helper under enclosing stages,
    allowing plan.plan() to approve MODEL_FORWARD directly without static AST alias guessing!"""
    with tempfile.TemporaryDirectory() as td:
        pkg = Path(td) / "sglang"
        (pkg / "kernels" / "ops").mkdir(parents=True)
        rel_h = "kernels/ops/helper_k.py"
        rel_c = "kernels/ops/caller_k.py"
        h1 = "import triton\n@triton.jit\ndef dev_h(x): return x + 1\n"
        h2 = h1.replace("x + 1", "x + 2")
        (pkg / rel_h).write_text(h1)
        (pkg / rel_c).write_text("import triton\n@triton.jit\ndef caller_k(x): return x\n")

        # Build lightweight mock JITFunction objects carrying real compiled code from pkg/kernels/ops/
        class FakeJIT:
            def __init__(self, fn):
                self.fn = fn

        ns_h: dict = {}
        exec(compile("def dev_h(x): return x + 1\n", str(pkg / rel_h), "exec"), ns_h)
        jit_h = FakeJIT(ns_h["dev_h"])
        ns_cold: dict = {}
        exec(compile("def cold_sibling(x): return x + 9\n", str(pkg / rel_c), "exec"), ns_cold)
        jit_cold = FakeJIT(ns_cold["cold_sibling"])
        ns_attr: dict = {}
        exec(compile("def sum(x): return x\n", str(pkg / rel_c), "exec"), ns_attr)
        jit_attr = FakeJIT(ns_attr["sum"])
        ns_c: dict = {"dev_h": jit_h, "cold_sibling": jit_cold, "sum": jit_attr}
        exec(compile("def caller_k(x, tl): return tl.sum(dev_h(x))\n", str(pkg / rel_c), "exec"), ns_c)
        jit_c = FakeJIT(ns_c["caller_k"])

        st = recorder._RecorderState(td, str(pkg))
        st.general_armed = True
        st.thread_stack().append(Stage.FWD)
        recorder._record_triton_launch(st, jit_c)

        assert f"{rel_c}::caller_k" in st.functions and Stage.FWD in st.functions[f"{rel_c}::caller_k"]
        assert f"{rel_h}::dev_h" in st.functions and Stage.FWD in st.functions[f"{rel_h}::dev_h"]
        assert f"{rel_h}::dev_h" in st.loaded_kernels
        # Unrelated sibling kernel AND attribute-only name (`tl.sum`) must NOT be marked observed!
        assert f"{rel_c}::cold_sibling" not in st.functions
        assert f"{rel_c}::sum" not in st.functions

        # In-place swap changes `jit_c.fn.__code__` while preserving `id(jit_c)`: new helper MUST be recorded!
        ns_h2: dict = {}
        exec(compile("def dev_h2(x): return x + 3\n", str(pkg / rel_h), "exec"), ns_h2)
        ns_c["dev_h2"] = FakeJIT(ns_h2["dev_h2"])
        exec(compile("def caller_k(x, tl): return tl.sum(dev_h2(x))\n", str(pkg / rel_c), "exec"), ns_c)
        jit_c.fn = ns_c["caller_k"]
        recorder._record_triton_launch(st, jit_c)
        assert f"{rel_h}::dev_h2" in st.functions and f"{rel_h}::dev_h2" in st.loaded_kernels

        # Now plan() approves MODEL_FORWARD for editing helper_k.py purely from runtime provenance!
        r_rank = StageRecord(
            pid=2,
            role=ProcessRole.RANK,
            rank=0,
            coverage_complete=True,
            functions=st.functions,
            loaded_kernels=tuple(sorted(st.loaded_kernels)),
            loaded_files=(rel_h, rel_c),
        )
        pl = plan.plan(
            changes=[FileChange(path=rel_h, old=h1, new=h2)],
            records=[r_rank],
            source_tree=SourceTree(str(pkg)),
            kernels=(kernels.TritonKernelAdapter(),),
            backend_certified=True,
            allow_live_runtime=True,
        )
        assert pl.level == Level.MODEL_FORWARD and not pl.reload_weights


def test_v3_final_audit_fixes_backends_cad_and_added_helper_defaults() -> None:
    from sglang.srt.live_update import differ

    with tempfile.TemporaryDirectory() as td:
        pkg = Path(td) / "sglang"
        (pkg / "kernels" / "ops").mkdir(parents=True)
        (pkg / "srt" / "layers").mkdir(parents=True)
        rel_k = "kernels/ops/be_kern.py"
        k1 = "import triton\n@triton.jit\ndef bk(x): return x + 1\n"
        k2 = k1.replace("x + 1", "x + 2")
        (pkg / rel_k).write_text(k1)

        # 1. Kernel observed in Stage.BACKENDS must schedule Stage.BACKENDS + Stage.GRAPHS!
        r_be = StageRecord(
            pid=2,
            role=ProcessRole.RANK,
            rank=0,
            coverage_complete=True,
            functions={f"{rel_k}::bk": {Stage.BACKENDS: ()}},
            loaded_kernels=(f"{rel_k}::bk",),
            loaded_files=(rel_k,),
        )
        pl_be = plan.plan(
            changes=[FileChange(path=rel_k, old=k1, new=k2)],
            records=[r_be],
            source_tree=SourceTree(str(pkg)),
            kernels=(kernels.TritonKernelAdapter(),),
            backend_certified=True,
            allow_live_runtime=True,
        )
        assert pl_be.level == Level.MODEL_FORWARD
        assert Stage.BACKENDS in pl_be.rerun and Stage.GRAPHS in pl_be.rerun

        # 2. Rank code_as_data must NOT mask HTTP FULL_RESTART or weight reload obligations!
        rel_sh = "srt/layers/shared_cad.py"
        s1 = "def f(): return 1\n"
        s2 = "def f(): return 2\n"
        (pkg / rel_sh).write_text(s1)
        r_rank = StageRecord(
            pid=2,
            role=ProcessRole.RANK,
            rank=0,
            coverage_complete=True,
            functions={f"{rel_sh}::f": {Stage.WEIGHTS: ()}},
            code_as_data=(rel_sh,),
            loaded_files=(rel_sh,),
        )
        r_http = StageRecord(
            pid=1,
            role=ProcessRole.HTTP,
            rank=0,
            coverage_complete=True,
            functions={f"{rel_sh}::f": {Stage.SERVE: ()}},
            loaded_files=(rel_sh,),
        )
        pl_cad = plan.plan(
            changes=[FileChange(path=rel_sh, old=s1, new=s2)],
            records=[r_http, r_rank],
            source_tree=SourceTree(str(pkg)),
            backend_certified=True,
            allow_live_runtime=True,
        )
        assert pl_cad.level == Level.FULL_RESTART and pl_cad.reload_weights is True

        # 2b. Non-Python asset registered in HTTP/WD code_as_data escalates monotonically!
        rel_json = "srt/layers/table.json"
        (pkg / rel_json).write_text('{"v": 1}\n')
        r_http_json = StageRecord(pid=1, role=ProcessRole.HTTP, rank=0, coverage_complete=True, code_as_data=(rel_json,))
        r_wd_json = StageRecord(pid=3, role=ProcessRole.WEIGHT_DAEMON, rank=0, coverage_complete=True, code_as_data=(rel_json,))
        pl_json = plan.plan(
            changes=[FileChange(path=rel_json, old='{"v": 1}\n', new='{"v": 2}\n')],
            records=[r_http_json, r_wd_json, r_rank],
            source_tree=SourceTree(str(pkg)),
            backend_certified=True,
            allow_live_runtime=True,
        )
        assert pl_json.level == Level.FULL_RESTART and pl_json.reload_weights is True

    # 3. Added helper with non-literal default must be refused in differ.py (matching swap.py)!
    d1 = "def run(x): return x + 1\n"
    d2 = "def _helper(x, dt=torch.bfloat16): return x\ndef run(x): return _helper(x)\n"
    fd = differ.diff_source(d1, d2)
    assert not fd.added and any("_helper" in r for r in fd.refused)


def test_tier1_per_binding_import_diff_and_preloaded_swap() -> None:
    from sglang.srt.live_update import differ

    # 1. Appending `, sqrt` to `from math import floor` (where `floor` is used at module scope)
    #    must flag ONLY `sqrt`, NOT `floor`!
    s1 = "from math import floor\nCONST = floor(3.7)\ndef run(x):\n    return x + CONST\n"
    s2 = "from math import floor, sqrt\nCONST = floor(3.7)\ndef run(x):\n    return int(sqrt(x)) + CONST\n"
    fd = differ.diff_source(s1, s2)
    assert not fd.refused
    assert len(fd.imports) == 1 and fd.imports[0].bound_name == "sqrt"
    assert fd.imports[0].used_only_by == ("run",)

    m = types.ModuleType("_ut_t1_imp")
    m.__file__ = "<t1_imp>"
    exec(compile(s1, "<t1_imp>", "exec"), m.__dict__)
    assert m.run(9) == 12
    rep = swap.apply(module=m, old_src=s1, new_src=s2)
    assert m.run(9) == 6
    swap.rollback(rep)
    assert m.run(9) == 12 and not hasattr(m, "sqrt")

    # 2. __future__ change, rebinding existing import, unloaded module, __getattr__-only attr,
    #    and binding collision must ALL be refused!
    assert any(
        "future_import_changed" in r
        for r in differ.diff_source("def f(): return 1\n", "from __future__ import annotations\ndef f(): return 1\n").refused
    )
    assert any(
        "import_rebound" in r
        for r in differ.diff_source("from math import sin as g\ndef f(x): return g(x)\n", "from math import cos as g\ndef f(x): return g(x)\n").refused
    )

    # Unloaded module -> refused in swap.apply() (never triggers importlib.import_module)
    s_u1 = "def f(x): return x\n"
    s_u2 = "import _nonexistent_unloaded_xyz\ndef f(x): return _nonexistent_unloaded_xyz.g(x)\n"
    mu = types.ModuleType("_ut_t1_unloaded")
    mu.__file__ = "<t1_unloaded>"
    exec(compile(s_u1, "<t1_unloaded>", "exec"), mu.__dict__)
    with pytest.raises(swap.Refused, match="import_module_not_loaded_or_unsupported"):
        swap.apply(module=mu, old_src=s_u1, new_src=s_u2)

    # Module exposing attr only via __getattr__ (not in __dict__) -> refused!
    fake_dyn = types.ModuleType("_ut_t1_dyn_src")
    fake_dyn.__getattr__ = lambda name: 42  # type: ignore[attr-defined]
    sys.modules["_ut_t1_dyn_src"] = fake_dyn
    try:
        s_d1 = "def f(x): return x\n"
        s_d2 = "from _ut_t1_dyn_src import magic\ndef f(x): return x + magic\n"
        md = types.ModuleType("_ut_t1_dyn_dst")
        md.__file__ = "<t1_dyn_dst>"
        exec(compile(s_d1, "<t1_dyn_dst>", "exec"), md.__dict__)
        with pytest.raises(swap.Refused, match="missing_from_module_dict"):
            swap.apply(module=md, old_src=s_d1, new_src=s_d2)
    finally:
        sys.modules.pop("_ut_t1_dyn_src", None)


def test_tier1_added_helper_dag_self_and_mutual_recursion() -> None:
    with tempfile.TemporaryDirectory() as td:
        pkg = Path(td) / "sglang"
        (pkg / "srt" / "layers").mkdir(parents=True)
        rel = "srt/layers/dag_h.py"
        st = SourceTree(str(pkg))

        # 1. Two-hop chain `fwd -> _h1 -> _h2` AND self-recursion `fwd -> _rec -> _rec` -> MODEL_FORWARD!
        s1 = "def fwd(x): return x + 1\n"
        s2 = (
            "def _h2(x): return x + 2\n"
            "def _h1(x): return _h2(x)\n"
            "def _rec(n): return 0 if n <= 0 else _rec(n - 1)\n"
            "def fwd(x): return _h1(x) + _rec(x)\n"
        )
        (pkg / rel).write_text(s1)
        rec = StageRecord(
            pid=2,
            role=ProcessRole.RANK,
            rank=0,
            coverage_complete=True,
            functions={f"{rel}::fwd": {Stage.FWD: ()}},
            loaded_files=(rel,),
        )
        pl = plan.plan(
            changes=[FileChange(path=rel, old=s1, new=s2)],
            records=[rec],
            source_tree=st,
            backend_certified=True,
            allow_live_runtime=True,
        )
        assert pl.level == Level.MODEL_FORWARD and not pl.reload_weights

        # 2. Mutual recursion with TWO roots `fwd(FWD) -> _a <-> _b <- wt(WEIGHTS)` -> MUST inherit WEIGHTS!
        m1 = "def fwd(x): return x + 1\ndef wt(x): return x + 2\n"
        m2 = (
            "def _a(x): return _b(x) if x > 0 else 0\n"
            "def _b(x): return _a(x - 1) if x > 0 else 1\n"
            "def fwd(x): return _a(x)\n"
            "def wt(x): return _b(x)\n"
        )
        (pkg / rel).write_text(m1)
        rec_mw = StageRecord(
            pid=2,
            role=ProcessRole.RANK,
            rank=0,
            coverage_complete=True,
            functions={f"{rel}::fwd": {Stage.FWD: ()}, f"{rel}::wt": {Stage.WEIGHTS: ()}},
            loaded_files=(rel,),
        )
        pl_mw = plan.plan(
            changes=[FileChange(path=rel, old=m1, new=m2)],
            records=[rec_mw],
            source_tree=st,
            backend_certified=True,
            allow_live_runtime=True,
        )
        assert pl_mw.level == Level.WEIGHT and pl_mw.reload_weights is True

        # 3. Unrooted mutual cycle `_a <-> _b` with no observed caller -> MUST escalate to WARM_RESTART!
        u1 = "def fwd(x): return x + 1\n"
        u2 = (
            "def _a(x): return _b(x)\n"
            "def _b(x): return _a(x)\n"
            "def fwd(x): return x + 2\n"
        )
        (pkg / rel).write_text(u1)
        pl_u = plan.plan(
            changes=[FileChange(path=rel, old=u1, new=u2)],
            records=[rec],
            source_tree=st,
            backend_certified=True,
            allow_live_runtime=True,
        )
        assert pl_u.level == Level.WARM_RESTART


def test_tier1_canonical_type_checking_and_annotation_compatibility() -> None:
    from sglang.srt.live_update import differ

    # 1. Editing imports inside an existing canonical `if TYPE_CHECKING:` block is allowed!
    t1 = "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    import os\ndef f(x): return x + 1\n"
    t2 = "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    import os\n    import sys\ndef f(x): return x + 2\n"
    fd = differ.diff_source(t1, t2)
    assert not fd.refused and fd.changed == ("f",)

    # 2. Shadowing `TYPE_CHECKING = True`, adding executable stmt inside guard, or adding a brand-new guard -> REFUSED!
    sh1 = "from typing import TYPE_CHECKING\nTYPE_CHECKING = True\nif TYPE_CHECKING:\n    import os\ndef f(x): return x + 1\n"
    sh2 = sh1.replace("import os", "import sys")
    assert differ.diff_source(sh1, sh2).refused

    ex1 = "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    import os\ndef f(x): return x + 1\n"
    ex2 = "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    X = 1\ndef f(x): return x + 1\n"
    assert differ.diff_source(ex1, ex2).refused

    new_g1 = "from typing import TYPE_CHECKING\ndef f(x): return x + 1\n"
    new_g2 = "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    import os\ndef f(x): return x + 1\n"
    assert differ.diff_source(new_g1, new_g2).refused

    # 3. Runtime annotation change (param or return) on existing function -> REFUSED!
    a1 = "def f(x: int) -> int:\n    return x + 1\n"
    a2 = "def f(x: float) -> int:\n    return x + 1\n"
    a3 = "def f(x: int) -> float:\n    return x + 1\n"
    assert any("incompatible_signature" in r for r in differ.diff_source(a1, a2).refused)
    assert any("incompatible_signature" in r for r in differ.diff_source(a1, a3).refused)

    # 4. Audit catches: dotted-sub vs dotted-alias key collision, relative import reordering,
    #    nested `import sys as TYPE_CHECKING`, and dotted-alias re-export resolution!
    assert any(
        "import_rebound" in r
        for r in differ.diff_source("import urllib.parse\ndef f(): return 1\n", "import urllib.parse as urllib\ndef f(): return 1\n").refused
    )
    assert any(
        "statement_or_constant_changed" in r
        for r in differ.diff_source("from .m import X\nS = X\ndef f(): return 1\n", "S = X\nfrom .m import X\ndef f(): return 1\n").refused
    )
    nested_tc1 = "from typing import TYPE_CHECKING\nif True:\n    import sys as TYPE_CHECKING\nif TYPE_CHECKING:\n    import math as backend\ndef f(): return 1\n"
    nested_tc2 = nested_tc1.replace("import math as backend", "import os as backend")
    assert differ.diff_source(nested_tc1, nested_tc2).refused
    ann_tc1 = "from typing import TYPE_CHECKING\ndef g(x: (TYPE_CHECKING := True)):\n    pass\nif TYPE_CHECKING:\n    import math as backend\n"
    ann_tc2 = ann_tc1.replace("import math as backend", "import os as backend")
    assert differ.diff_source(ann_tc1, ann_tc2).refused
    star_tc1 = "from typing import TYPE_CHECKING\nif True:\n    from flags import *\nif TYPE_CHECKING:\n    import math as backend\n"
    star_tc2 = star_tc1.replace("import math as backend", "import os as backend")
    assert differ.diff_source(star_tc1, star_tc2).refused


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))