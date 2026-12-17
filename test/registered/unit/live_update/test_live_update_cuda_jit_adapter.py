from __future__ import annotations

from pathlib import Path
import tempfile
import types

import msgspec
import pytest

from sglang.srt.live_update import cuda_jit_adapter as cj, plan
from sglang.srt.live_update.kernels import KernelBuild
from sglang.srt.live_update.plan import FileChange, Level
from sglang.srt.live_update.recorder import ProcessRole, Stage, StageRecord
from sglang.srt.live_update.source_tree import SourceTree
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _write_manifest(td: Path, mf: cj.JitManifest) -> tuple[str, Path]:
    mp = cj._publish_manifest(td, mf)
    return cj.make_manifest_token(mf.spec_id, mp), mp


def _make_manifest(
    *,
    sid: str,
    deps: tuple[tuple[str, str], ...],
    digest: str = "bk1:dk1",
    so_path: str = "/tmp/fake.so",
    exports: tuple[str, ...] = ("run_k",),
    refusal: str = "",
) -> cj.JitManifest:
    return cj.JitManifest(
        spec_id=sid,
        spec_json="{}",
        deps=deps,
        digest=digest,
        so_path=so_path,
        binary_sha256="0" * 64,
        exports=exports,
        refusal=refusal,
    )


def test_cuda_jit_owns_only_in_tree_jit_sources() -> None:
    ad = cj.CudaJitKernelAdapter()
    assert ad.owns("kernels/jit/csrc/sampling/argmax.cuh")
    assert ad.owns("kernels/jit/include/sgl_kernel/utils.cuh")
    assert not ad.owns("kernels/aot/csrc/elementwise/activation.cu")
    assert not ad.owns("kernels/ops/sampling/argmax_jit.py")
    assert not ad.owns("srt/layers/moe/configs/b200.json")


def test_cuda_jit_plan_fail_closed_matrix_and_shared_header_fanout() -> None:
    ad = cj.CudaJitKernelAdapter()
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        pkg = td_p / "sglang"
        (pkg / "kernels" / "jit" / "include" / "sgl_kernel").mkdir(parents=True)
        (pkg / "kernels" / "jit" / "csrc" / "sampling").mkdir(parents=True)
        hdr = "kernels/jit/include/sgl_kernel/common.cuh"
        src = "kernels/jit/csrc/sampling/argmax.cuh"
        cold = "kernels/jit/csrc/sampling/unused.cuh"
        (pkg / hdr).write_text("// v1\n")
        (pkg / src).write_text("// v1\n")
        (pkg / cold).write_text("// v1\n")
        st = SourceTree(str(pkg))

        tok_fwd, _ = _write_manifest(
            td_p, _make_manifest(sid="sid_fwd", deps=((hdr, "h1"), (src, "s1")))
        )
        tok_be, _ = _write_manifest(
            td_p, _make_manifest(sid="sid_be", deps=((hdr, "h1"),))
        )
        tok_wt, _ = _write_manifest(
            td_p, _make_manifest(sid="sid_wt", deps=((hdr, "h1"),))
        )
        tok_ref, _ = _write_manifest(
            td_p,
            _make_manifest(sid="sid_ref", deps=((src, "s1"),), refusal="header_only=False"),
        )

        # 1. Observed FWD kernel edit -> MODEL_FORWARD (GRAPHS)
        r_fwd = StageRecord(
            pid=2,
            role=ProcessRole.RANK,
            rank=0,
            coverage_complete=True,
            functions={"cuda_jit:sid_fwd": {Stage.FWD: ()}},
            loaded_kernels=(cj.CUDA_JIT_INVENTORY_TOKEN, tok_fwd),
        )
        pl = plan.plan(
            changes=[FileChange(path=src, old="// v1\n", new="// v2\n")],
            records=[r_fwd],
            source_tree=st,
            kernels=(ad,),
            backend_certified=True,
            allow_live_runtime=True,
        )
        assert pl.level == Level.MODEL_FORWARD
        assert pl.rerun == (Stage.GRAPHS,)
        assert pl.kernel_paths == (src,)

        # 2. Shared header fanout: affects BOTH sid_fwd (FWD) and sid_be (BACKENDS) -> BACKENDS + GRAPHS!
        r_fan = StageRecord(
            pid=2,
            role=ProcessRole.RANK,
            rank=0,
            coverage_complete=True,
            functions={
                "cuda_jit:sid_fwd": {Stage.FWD: ()},
                "cuda_jit:sid_be": {Stage.BACKENDS: ()},
            },
            loaded_kernels=(cj.CUDA_JIT_INVENTORY_TOKEN, tok_fwd, tok_be),
        )
        pl_fan = plan.plan(
            changes=[FileChange(path=hdr, old="// v1\n", new="// v2\n")],
            records=[r_fan],
            source_tree=st,
            kernels=(ad,),
            backend_certified=True,
            allow_live_runtime=True,
        )
        assert pl_fan.level == Level.MODEL_FORWARD
        assert Stage.BACKENDS in pl_fan.rerun and Stage.GRAPHS in pl_fan.rerun

        # 3. Shared header fanout where ONE consumer ran in WEIGHTS -> WEIGHT + reload_weights=True!
        r_wt = StageRecord(
            pid=2,
            role=ProcessRole.RANK,
            rank=0,
            coverage_complete=True,
            functions={
                "cuda_jit:sid_fwd": {Stage.FWD: ()},
                "cuda_jit:sid_wt": {Stage.WEIGHTS: ()},
            },
            loaded_kernels=(cj.CUDA_JIT_INVENTORY_TOKEN, tok_fwd, tok_wt),
        )
        pl_wt = plan.plan(
            changes=[FileChange(path=hdr, old="// v1\n", new="// v2\n")],
            records=[r_wt],
            source_tree=st,
            kernels=(ad,),
            backend_certified=True,
            allow_live_runtime=True,
        )
        assert pl_wt.level == Level.WEIGHT and pl_wt.reload_weights is True

        # 4. Unobserved `.cuh` (not in any manifest's sgl_deps.json) -> WARM_RESTART!
        pl_cold = plan.plan(
            changes=[FileChange(path=cold, old="// v1\n", new="// v2\n")],
            records=[r_fwd],
            source_tree=st,
            kernels=(ad,),
            backend_certified=True,
            allow_live_runtime=True,
        )
        assert pl_cold.level == Level.WARM_RESTART

        # 5. `header_only=False` refusal -> WARM_RESTART!
        r_ref = StageRecord(
            pid=2,
            role=ProcessRole.RANK,
            rank=0,
            coverage_complete=True,
            functions={"cuda_jit:sid_ref": {Stage.FWD: ()}},
            loaded_kernels=(cj.CUDA_JIT_INVENTORY_TOKEN, tok_ref),
        )
        pl_ref = plan.plan(
            changes=[FileChange(path=src, old="// v1\n", new="// v2\n")],
            records=[r_ref],
            source_tree=st,
            kernels=(ad,),
            backend_certified=True,
            allow_live_runtime=True,
        )
        assert pl_ref.level == Level.WARM_RESTART

        # 6. Divergent rank bindings (rank 0 vs rank 1) -> WARM_RESTART!
        tok_fwd2, _ = _write_manifest(
            td_p,
            _make_manifest(sid="sid_fwd", deps=((hdr, "h1"), (src, "s1")), digest="bk2:dk2"),
        )
        r_fwd_r1 = StageRecord(
            pid=3,
            role=ProcessRole.RANK,
            rank=1,
            coverage_complete=True,
            functions={"cuda_jit:sid_fwd": {Stage.FWD: ()}},
            loaded_kernels=(cj.CUDA_JIT_INVENTORY_TOKEN, tok_fwd2),
        )
        pl_div = plan.plan(
            changes=[FileChange(path=src, old="// v1\n", new="// v2\n")],
            records=[r_fwd, r_fwd_r1],
            source_tree=st,
            kernels=(ad,),
            backend_certified=True,
            allow_live_runtime=True,
        )
        assert pl_div.level == Level.WARM_RESTART and any(
            "divergent_rank_bindings" in x for x in pl_div.refused
        )

        # 7. Refused manifest with EMPTY deps (untrackable) alongside eligible sibling MUST fail closed!
        tok_empty_ref, _ = _write_manifest(
            td_p,
            _make_manifest(sid="sid_empty_ref", deps=(), refusal="missing_or_empty_sgl_deps"),
        )
        r_sibling_ref = StageRecord(
            pid=2,
            role=ProcessRole.RANK,
            rank=0,
            coverage_complete=True,
            functions={"cuda_jit:sid_fwd": {Stage.FWD: ()}},
            loaded_kernels=(cj.CUDA_JIT_INVENTORY_TOKEN, tok_fwd, tok_empty_ref),
        )
        pl_sref = plan.plan(
            changes=[FileChange(path=src, old="// v1\n", new="// v2\n")],
            records=[r_sibling_ref],
            source_tree=st,
            kernels=(ad,),
            backend_certified=True,
            allow_live_runtime=True,
        )
        assert pl_sref.level == Level.WARM_RESTART

        # 8. HTTP consumer + WeightDaemon consumer preserves BOTH FULL_RESTART and reload_weights=True!
        r_http_c = StageRecord(
            pid=1, role=ProcessRole.HTTP, rank=0, coverage_complete=True, loaded_kernels=(tok_fwd,)
        )
        r_wd_c = StageRecord(
            pid=3, role=ProcessRole.WEIGHT_DAEMON, rank=0, coverage_complete=True, loaded_kernels=(tok_wt,)
        )
        pl_hw = plan.plan(
            changes=[FileChange(path=hdr, old="// v1\n", new="// v2\n")],
            records=[r_http_c, r_wd_c, r_fwd],
            source_tree=st,
            kernels=(ad,),
            backend_certified=True,
            allow_live_runtime=True,
        )
        assert pl_hw.level == Level.FULL_RESTART and pl_hw.reload_weights is True


def test_cuda_jit_proxy_atomic_swap_rollback_and_reload_cap() -> None:
    prev_rt = cj._RUNTIME
    cj._RUNTIME = cj._CudaJitRuntimeState()
    try:
        with tempfile.TemporaryDirectory() as td:
            td_p = Path(td)
            so_a = td_p / "k_a.so"
            so_b = td_p / "k_b.so"
            so_c = td_p / "k_c.so"
            so_bad = td_p / "k_bad.so"
            for p, content in ((so_a, b"A"), (so_b, b"B"), (so_c, b"C"), (so_bad, b"BAD")):
                p.write_bytes(content)

            fake_mods = {
                str(so_a): types.SimpleNamespace(run_k=lambda x: x + 1),
                str(so_b): types.SimpleNamespace(run_k=lambda x: x + 10),
                str(so_c): types.SimpleNamespace(run_k=lambda x: x + 100),
                str(so_bad): types.SimpleNamespace(wrong_name=lambda x: x),
            }
            load_calls: list[str] = []

            def fake_loader(path: str):
                load_calls.append(path)
                return fake_mods[path]

            sid = "sid_proxy"
            mf_a = _make_manifest(
                sid=sid, deps=(), digest="bkA:dkA", so_path=str(so_a), exports=("run_k",)
            )
            kb_a = KernelBuild(
                name=f"cuda_jit:{sid}",
                path=str(so_a),
                digest="bkA:dkA",
                family="cuda_jit",
                is_baseline=True,
            )
            bind_a = cj._ActiveBinding(module=fake_mods[str(so_a)], build=kb_a, manifest=mf_a)
            cj._RUNTIME.active[sid] = bind_a
            cj._RUNTIME.resident[(sid, "bkA:dkA")] = bind_a
            cj._RUNTIME.baseline_digests[sid] = "bkA:dkA"
            proxy = cj._LiveJitModuleProxy(sid)
            cached_export = proxy.run_k  # Simulate caller caching bound export!
            cached_get_fn = proxy.get_function("run_k")  # Simulate get_function() alias!

            ad = cj.CudaJitKernelAdapter(module_loader=fake_loader, max_live_reloads=3)
            assert proxy.run_k(5) == 6 and cached_export(5) == 6 and cached_get_fn(5) == 6

            # A -> B -> C -> B -> A: cached export follows every swap, and B/A rollback needs 0 new loads!
            sha_b, sha_c, sha_bad = (
                cj._sha256_file(so_b),
                cj._sha256_file(so_c),
                cj._sha256_file(so_bad),
            )
            kb_b = KernelBuild(name=f"cuda_jit:{sid}", path=str(so_b), digest=f"bkB:dkB:{sha_b}", family="cuda_jit")
            kb_c = KernelBuild(name=f"cuda_jit:{sid}", path=str(so_c), digest=f"bkC:dkC:{sha_c}", family="cuda_jit")
            undo_b = ad.activate([kb_b])
            ad.verify([kb_b])
            assert proxy.run_k(5) == 15 and cached_export(5) == 15 and cached_get_fn(5) == 15

            undo_c = ad.activate([kb_c])
            ad.verify([kb_c])
            assert proxy.run_k(5) == 105 and cached_export(5) == 105
            assert len(load_calls) == 2  # only B and C loaded

            # Rollback C -> B -> A uses pinned modules with 0 additional dlopen calls!
            ad.activate(undo_c)
            assert cached_export(5) == 15
            ad.activate(undo_b)
            assert cached_export(5) == 6
            assert len(load_calls) == 2

            # Malformed digest or tampered SHA256 MUST be rejected BEFORE dlopen!
            with pytest.raises(RuntimeError, match="Malformed CUDA JIT KernelBuild.digest"):
                ad.activate([KernelBuild(name=f"cuda_jit:{sid}", path=str(so_bad), digest="bkBad:dkBad", family="cuda_jit")])
            with pytest.raises(RuntimeError, match="SHA256 mismatch"):
                ad.activate([KernelBuild(name=f"cuda_jit:{sid}", path=str(so_bad), digest=f"bkBad:dkBad:{'f'*64}", family="cuda_jit")])
            assert len(load_calls) == 2  # rejected before dlopen!

            # Failed activation (missing export) leaves active binding untouched (still A) and counts toward cap!
            kb_bad = KernelBuild(name=f"cuda_jit:{sid}", path=str(so_bad), digest=f"bkBad:dkBad:{sha_bad}", family="cuda_jit")
            with pytest.raises(RuntimeError, match="missing export"):
                ad.activate([kb_bad])
            assert cached_export(5) == 6

            # Cap of 3 extra loads (B, C, bad) is now exhausted -> next new .so is refused!
            so_d = td_p / "k_d.so"
            so_d.write_bytes(b"D")
            kb_d = KernelBuild(name=f"cuda_jit:{sid}", path=str(so_d), digest=f"bkD:dkD:{cj._sha256_file(so_d)}", family="cuda_jit")
            with pytest.raises(RuntimeError, match="reload cap"):
                ad.activate([kb_d])
    finally:
        cj._RUNTIME = prev_rt


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
