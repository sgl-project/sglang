from __future__ import annotations

import gc
from pathlib import Path
import sys
import tempfile
import types
import weakref

import pytest
from triton.runtime.jit import _triton_jit_function_registry

from sglang.srt.live_update import differ, kernels, stages, swap
from sglang.srt.live_update.source_tree import SourceTree
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def test_swap_defaults_lru_cache_and_frozen_gc_isolation() -> None:
    with tempfile.TemporaryDirectory() as td:
        fp = Path(td) / "mod_swap.py"
        s1 = (
            "sentinel = object()\n"
            "class Box:\n"
            "    @staticmethod\n"
            "    def calc(x: int, scale: int = 2) -> int:\n"
            "        return x * scale\n"
            "def f(x=sentinel, k: int = 1) -> int:\n"
            "    return k if x is sentinel else -k\n"
        )
        s2 = s1.replace("scale: int = 2", "scale: int = 10").replace(
            "k: int = 1", "k: int = 2"
        )
        m = types.ModuleType("mod_swap")
        m.__file__ = str(fp)
        sys.modules["mod_swap"] = m
        exec(compile(s1, str(fp), "exec", dont_inherit=True), m.__dict__)
        assert m.f() == 1
        assert m.Box.calc(3) == 6
        gc.freeze()
        try:

            class _CycleReq:
                def __init__(self) -> None:
                    self.me = self

            req = _CycleReq()
            wr = weakref.ref(req)
            rep = swap.apply(module=m, old_src=s1, new_src=s2)
            assert m.f() == 2
            assert m.f.__defaults__[0] is m.sentinel
            assert m.Box.calc(3) == 30
            swap.verify(module=m, expected_src=s2)
            del req
            gc.collect()
            assert wr() is None
            swap.rollback(rep)
            assert m.f() == 1
            assert m.Box.calc(3) == 6
            with pytest.raises(RuntimeError):
                swap.verify(module=m, expected_src=s2)
            swap.verify(module=m, expected_src=s1)
        finally:
            gc.unfreeze()
            sys.modules.pop("mod_swap", None)


def test_differ_conservatively_refuses_changed_nested_closure() -> None:
    c1 = "def make_cb():\n    def _cb(): return 1\n    return _cb\n"
    c2 = "def make_cb():\n    def _cb(): return 2\n    return _cb\n"
    fd = differ.diff_source(c1, c2)
    assert any("nested_function_changed" in r for r in fd.refused)


def test_triton_kernel_adapter_inplace_chain_and_preload_registry() -> None:
    with tempfile.TemporaryDirectory() as td:
        live_ops = Path(td) / "live" / "sglang" / "kernels" / "ops"
        stg_ops = Path(td) / "staged" / "sglang" / "kernels" / "ops"
        live_ops.mkdir(parents=True)
        stg_ops.mkdir(parents=True)
        k1 = (
            "import triton\n"
            "@triton.heuristics({'H': lambda a: 1})\n"
            "@triton.jit\n"
            "def my_kern(x, H):\n"
            "    return x + 1\n"
        )
        k2 = (
            "import triton\n"
            "import triton.language as tile_ops\n"
            "@triton.heuristics({'H': lambda a: 1})\n"
            "@triton.jit\n"
            "def my_kern(x, H):\n"
            "    tile_ops.debug_barrier()\n"
            "    return x + 1\n"
        )
        (live_ops / "_ut_triton.py").write_text(k1)
        (stg_ops / "_ut_triton.py").write_text(k2)
        import sglang.kernels.ops

        mod_name = "sglang.kernels.ops._ut_triton"
        mk = types.ModuleType(mod_name)
        mk.__file__ = str(live_ops / "_ut_triton.py")
        sys.modules[mod_name] = mk
        setattr(sglang.kernels.ops, "_ut_triton", mk)
        exec(compile(k1, mk.__file__, "exec", dont_inherit=True), mk.__dict__)
        cached_handle = mk.my_kern
        hooks: list[int] = []
        mk.my_kern.fn.add_pre_run_hook(lambda *a, **kw: hooks.append(1))

        ad = kernels.TritonKernelAdapter()
        st = SourceTree(str(Path(td) / "staged" / "sglang"))
        builds = ad.prepare(
            staged_tree=st,
            changed_paths=["kernels/ops/_ut_triton.py"],
            active_kernels=["my_kern"],
        )
        undo = ad.activate(builds)
        ad.verify(builds)
        assert cached_handle is mk.my_kern
        assert "debug_barrier" in cached_handle.fn.src
        assert (
            cached_handle.fn.device_caches.default_factory.__self__ is cached_handle.fn
        )
        assert len(cached_handle.fn.pre_run_hooks) == 1
        assert _triton_jit_function_registry[f"{mod_name}:my_kern"] is cached_handle.fn
        ad.activate(undo)
        assert "debug_barrier" not in cached_handle.fn.src
        sys.modules.pop(mod_name, None)


def test_stages_module_tree_signature_allows_scratch_realloc_rejects_shape_drift() -> (
    None
):
    import torch

    m = torch.nn.Linear(4, 4, bias=False)
    m.register_buffer("buf", torch.zeros(4))
    sig = stages.capture_module_tree_signature(m)
    # Reallocating scratch buffer with identical shape/dtype during CUDA Graph recapture is valid
    m.register_buffer("buf", torch.ones(4))
    stages.verify_module_tree_signature(m, sig)
    # Changing buffer shape or adding a buffer is rejected
    m.register_buffer("buf", torch.ones(8))
    with pytest.raises(RuntimeError):
        stages.verify_module_tree_signature(m, sig)


def test_swap_allows_unique_qualname_after_comment_line_shift() -> None:
    """A prior comment-only edit shifts line numbers without swapping live code; the next real edit must succeed."""
    s0 = "def f(x):\n    return x + 1\n"
    s1 = "# comment 1\n# comment 2\n\ndef f(x):\n    return x + 1\n"
    s2 = "# comment 1\n# comment 2\n\ndef f(x):\n    return x + 2\n"
    m = types.ModuleType("_ut_lineno_shift")
    m.__file__ = "<lineno_shift>"
    exec(compile(s0, "<lineno_shift>", "exec", dont_inherit=True), m.__dict__)
    assert m.f(3) == 4
    # First edit (comment-only) is a no-op: live co_firstlineno remains 1 while source moves to line 4.
    rep1 = swap.apply(module=m, old_src=s0, new_src=s1)
    assert rep1.functions == ()
    assert m.f.__code__.co_firstlineno == 1
    # Second edit changes body using s1 as old_src: fingerprint fallback matches uniquely and swaps cleanly.
    rep2 = swap.apply(module=m, old_src=s1, new_src=s2)
    assert rep2.functions == ("f",)
    assert m.f(3) == 5
    swap.verify(module=m, expected_src=s2)
    swap.rollback(rep2)
    assert m.f(3) == 4


def test_swap_rejects_shifted_lineno_when_fingerprint_mismatches() -> None:
    s0 = "def f(x):\n    return x + 1\n"
    s1_wrong = "# shifted\n\ndef f(x):\n    return x + 99\n"
    s2 = "# shifted\n\ndef f(x):\n    return x + 2\n"
    m = types.ModuleType("_ut_lineno_mismatch")
    m.__file__ = "<lineno_mismatch>"
    exec(compile(s0, "<lineno_mismatch>", "exec", dont_inherit=True), m.__dict__)
    with pytest.raises(swap.Refused, match="lineno does not match"):
        swap.apply(module=m, old_src=s1_wrong, new_src=s2)


def test_clear_lru_caches_pins_nested_dict_cuda_tensors_and_deduplicates() -> None:
    """Nested dicts of CUDA tensors (including cycles) must be pinned and deduplicated across clears."""
    import functools

    class Tensor:
        def __init__(self, tag: str):
            self.is_cuda = True
            self.tag = tag

    t_direct = Tensor("direct")
    t_dict = Tensor("dict")
    t_nested = Tensor("nested")

    mod_name = "sglang.srt._ut_dict_pin_mod"
    mod = types.ModuleType(mod_name)

    @functools.cache
    def get_ws():
        cyc = {"inner": {"deep": t_nested}, "flat": t_dict}
        cyc["self"] = cyc
        return (t_direct, cyc)

    mod.get_ws = get_ws
    sys.modules[mod_name] = mod
    try:
        _ = mod.get_ws()
        pins: dict[int, object] = {}
        cleared = stages.clear_sglang_lru_caches(pinned_cuda_tensors=pins)
        assert cleared >= 1
        assert {id(t_direct), id(t_dict), id(t_nested)} <= set(pins.keys())
        # Re-populating and clearing again into the same dict deduplicates by object id.
        _ = mod.get_ws()
        before_len = len(pins)
        stages.clear_sglang_lru_caches(pinned_cuda_tensors=pins)
        assert len(pins) == before_len
    finally:
        sys.modules.pop(mod_name, None)


def test_clear_lru_caches_preserve_cuda_tensors_skips_gpu_workspace_wrappers() -> None:
    """When preserve_cuda_tensors=True, pure-Python memos clear while GPU-tensor caches stay intact."""
    import functools

    class Tensor:
        def __init__(self):
            self.is_cuda = True

    mod_name = "sglang.srt._ut_preserve_cuda_mod"
    mod = types.ModuleType(mod_name)
    calls = {"ws": 0, "cfg": 0}

    @functools.cache
    def get_gpu_ws():
        calls["ws"] += 1
        return {"buf": Tensor()}

    @functools.cache
    def get_py_cfg():
        calls["cfg"] += 1
        return {"k": 1}

    mod.get_gpu_ws = get_gpu_ws
    mod.get_py_cfg = get_py_cfg
    sys.modules[mod_name] = mod
    try:
        first_ws = mod.get_gpu_ws()
        _ = mod.get_py_cfg()
        stages.clear_sglang_lru_caches(preserve_cuda_tensors=True)
        # Pure-Python memo was cleared; GPU workspace wrapper stayed intact with zero reallocation.
        assert mod.get_gpu_ws() is first_ws
        assert calls["ws"] == 1
        _ = mod.get_py_cfg()
        assert calls["cfg"] == 2
    finally:
        sys.modules.pop(mod_name, None)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
