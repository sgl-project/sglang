"""CPU-only tests for the JIT build pipeline: ninja generation and the cache.

Everything here runs against synthetic files, so the invariants that matter — a
bad recorded dependency list never causes reuse, differing flags never share a
directory, a moved clone still hits — are checked without a GPU or a compiler.
"""

from __future__ import annotations

import importlib.util
import os
import pathlib
import sys

import msgspec
import pytest

from sglang.kernels.jit.utils import arch
from sglang.kernels.jit.utils.arch import CompileArch
from sglang.kernels.jit.utils.compile import cache, loader, ninja, toolchain
from sglang.kernels.jit.utils.compile.paths import KERNEL_PATH
from sglang.kernels.jit.utils.compile.sail_flags import filter_hgcc_flags
from sglang.kernels.jit.utils.compile.spec import BuildSpec
from sglang.srt.utils import is_xpu
from sglang.test.ci.ci_register import register_cpu_ci


@pytest.fixture(autouse=True)
def _stub_tvm_ffi_paths(monkeypatch):
    # XPU images do not ship tvm_ffi; only the paths' text reaches the ninja file.
    if is_xpu() and importlib.util.find_spec("tvm_ffi") is None:
        monkeypatch.setattr(
            toolchain,
            "tvm_ffi_paths",
            lambda: (("/opt/tvm_ffi/include",), "/opt/tvm_ffi/lib", "tvm_ffi"),
        )


@pytest.fixture(autouse=True)
def _fresh_digests():
    cache.clear_digest_cache()
    yield
    cache.clear_digest_cache()


register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _write(path: pathlib.Path, text: str) -> pathlib.Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    return path


def _spec(**overrides) -> BuildSpec:
    base = dict(
        module_args=("activation", "bf16_t"),
        cpp_files=(),
        cuda_files=(),
        cpp_wrappers=(("run", "Kernel::run"),),
        cuda_wrappers=(),
        cflags=("-O3",),
        cuda_cflags=("-O3",),
        ldflags=(),
        include_paths=(),
        header_only=True,
    )
    base.update(overrides)
    return BuildSpec(**base)


def _build_key(**overrides) -> str:
    spec = _spec(**overrides)
    return cache.compute_build_key(spec, build_file=ninja.generate(spec))


def _entries(paths) -> list:
    out = []
    for path in paths:
        root, relpath = cache._normalize_path(path)
        out.append(
            cache._DepEntry(root=root, relpath=relpath, digest=cache._file_digest(path))
        )
    return out


def _publish_leaf(scope: pathlib.Path, paths, *, module_name="m") -> pathlib.Path:
    """Create a leaf the way commit_build would: name derived from its own list."""
    entries = _entries(paths)
    leaf = scope / f"{cache._DEPS_KEY_PREFIX}{cache._deps_key(entries)}"
    leaf.mkdir(parents=True)
    (leaf / cache._DEPS_FILE).write_bytes(msgspec.json.encode(entries))
    (leaf / f"{module_name}.so").write_bytes(b"")
    return leaf


# --------------------------------------------------------------------------
# Anchor roots
# --------------------------------------------------------------------------


def test_in_tree_paths_normalize_to_an_anchor():
    header = KERNEL_PATH / "include" / "sgl_kernel" / "utils.cuh"
    root, relpath = cache._normalize_path(header)
    assert root == "kernels"
    assert relpath == "include/sgl_kernel/utils.cuh"
    assert cache._resolve_path(root=root, relpath=relpath) == header


def test_unknown_paths_fall_back_to_absolute(tmp_path):
    root, relpath = cache._normalize_path(tmp_path / "elsewhere.h")
    assert root == "abs"
    assert cache._resolve_path(root=root, relpath=relpath) == tmp_path / "elsewhere.h"


def test_unresolvable_anchor_is_a_miss_not_a_crash():
    assert cache._resolve_path(root="pkg:does-not-exist", relpath="x.h") is None


def test_anchor_roots_are_symlink_resolved(tmp_path, monkeypatch):
    """Anchors must be symlink-resolved, since the paths matched against them are.

    `/usr/local/cuda` is a symlink to `/usr/local/cuda-<version>`; an unresolved
    anchor makes every toolkit header miss it and fall through to `sys`, whose
    relpath then carries the CUDA version and breaks reuse across upgrades.

    The toolkit stands in for all of them — one comprehension resolves every
    anchor — and it is faked rather than read off the machine so this still
    guards on the CPU-only runners, which have no toolkit at all.
    """
    from sglang.kernels.jit.utils.compile import toolchain

    versioned = tmp_path / "cuda-12.9"
    versioned.mkdir()
    (tmp_path / "cuda").symlink_to(versioned)
    monkeypatch.setattr(toolchain, "toolkit_home", lambda: tmp_path / "cuda")

    # `__wrapped__` is the undecorated function: the anchors are memoized for
    # the process, and the real ones were already computed by an earlier test.
    roots = dict(cache._anchor_roots.__wrapped__())
    assert roots["toolkit"] == versioned


# --------------------------------------------------------------------------
# build_key — what must and must not change it
# --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "overrides",
    [
        {"module_args": ("activation", "fp16_t")},
        {"cuda_cflags": ("-O3", "--use_fast_math")},
        {"cflags": ("-O2",)},
        {"ldflags": ("-lfoo",)},
        {"cpp_wrappers": (("run", "Other::run"),)},
        {"include_paths": ("/opt/extra",)},
        {"header_only": False, "cpp_files": ("/tmp/x.cpp",), "cpp_wrappers": ()},
        {"cuda_files": ("/tmp/x.cuh",), "cuda_units": (("UNIT=1",),)},
        {"compile_arch": CompileArch(10, 0, "f")},
    ],
    ids=[
        "args",
        "cuda_cflags",
        "cflags",
        "ldflags",
        "wrappers",
        "includes",
        "mode",
        "units",
        "compile_arch",
    ],
)
def test_build_key_separates_every_build_input(overrides, monkeypatch):
    """Two builds differing in any of these must never share a directory.

    Sharing one would let a lookup select a leaf produced under different flags,
    which is the failure the whole two-key split exists to prevent.
    """
    if "compile_arch" in overrides:
        # 显式 CUDA 架构仅在 CUDA 工具链上生效，固定探针以覆盖该缓存键边界。
        monkeypatch.setattr(toolchain, "is_sail_runtime", lambda: False)
        monkeypatch.setattr(toolchain, "is_hip_runtime", lambda: False)
        monkeypatch.setattr(
            toolchain, "get_compile_arch", lambda: CompileArch(9, 0, "a")
        )
    assert _build_key(**overrides) != _build_key()


def test_build_key_covers_the_whole_ninja_file():
    """Every flag reaching the compiler reaches the key, because the key is
    taken over the generated build file itself rather than over a hand-listed
    subset of inputs."""
    spec = _spec()
    baseline = cache.compute_build_key(spec, build_file=ninja.generate(spec))
    tampered = ninja.generate(spec).replace("-O3", "-O0")
    assert cache.compute_build_key(spec, build_file=tampered) != baseline


def test_build_key_tracks_direct_source_contents(tmp_path):
    source = _write(tmp_path / "a.cu", "// v1")
    before = _build_key(cuda_files=(str(source),))
    source.write_text("// v2")
    cache.clear_digest_cache()
    assert _build_key(cuda_files=(str(source),)) != before


def test_no_unordered_container_reaches_the_key(monkeypatch):
    """Nothing hashed into a key may iterate in `PYTHONHASHSEED` order.

    A set or dict among the hashed parts would make the same tree key
    differently in two processes: no error, no wrong result, the cache simply
    never hits again. Verified end-to-end by running the key computation under
    several hash seeds; this pins the property cheaply.
    """
    recorded = []
    original = cache._hash_parts
    monkeypatch.setattr(
        cache,
        "_hash_parts",
        lambda parts: recorded.append(list(parts)) or original(recorded[-1]),
    )
    _build_key()

    def walk(value, path="parts"):
        assert not isinstance(value, (set, frozenset, dict)), (
            f"unordered container at {path}: {type(value).__name__}"
        )
        if isinstance(value, (list, tuple)):
            for index, item in enumerate(value):
                walk(item, f"{path}[{index}]")

    walk(recorded)


def test_build_key_is_independent_of_install_location():
    """Absolute paths are anchor-normalized, which is what lets a second clone
    of the same tree reuse the first clone's builds."""
    text = ninja.generate(_spec())
    assert str(KERNEL_PATH) not in cache._normalize_text(text)


# --------------------------------------------------------------------------
# deps_key — a leaf that reproduces its own name
# --------------------------------------------------------------------------


def test_leaf_is_found_when_nothing_changed(tmp_path):
    dep = _write(tmp_path / "dep.h", "// v1")
    leaf = _publish_leaf(tmp_path, [dep])
    assert cache.find_prebuilt(scope=tmp_path, module_name="m") == leaf / "m.so"


def test_leaf_is_skipped_when_a_dependency_changed(tmp_path):
    dep = _write(tmp_path / "dep.h", "// v1")
    _publish_leaf(tmp_path, [dep])
    dep.write_text("// v2")
    cache.clear_digest_cache()
    assert cache.find_prebuilt(scope=tmp_path, module_name="m") is None


def test_leaf_survives_an_mtime_only_change(tmp_path):
    dep = _write(tmp_path / "dep.h", "// stable")
    leaf = _publish_leaf(tmp_path, [dep])
    os.utime(dep, (0, 0))
    cache.clear_digest_cache()
    assert cache.find_prebuilt(scope=tmp_path, module_name="m") == leaf / "m.so"


def test_leaf_is_skipped_when_a_dependency_disappeared(tmp_path):
    dep = _write(tmp_path / "dep.h", "// here")
    _publish_leaf(tmp_path, [dep])
    dep.unlink()
    cache.clear_digest_cache()
    assert cache.find_prebuilt(scope=tmp_path, module_name="m") is None


def test_a_leaf_that_does_not_match_its_own_name_is_skipped(tmp_path):
    """The recorded list is verified, not trusted.

    This is what replaces a shared manifest plus a format-version check: a
    truncated, tampered, or foreign list simply fails to reproduce the leaf's
    own name, so no schema field has to be believed.
    """
    dep = _write(tmp_path / "dep.h", "// v1")
    leaf = _publish_leaf(tmp_path, [dep])
    other = _write(tmp_path / "other.h", "// x")
    (leaf / cache._DEPS_FILE).write_bytes(msgspec.json.encode(_entries([dep, other])))
    assert cache.find_prebuilt(scope=tmp_path, module_name="m") is None


@pytest.mark.parametrize(
    "payload",
    [b"", b"not json", b'[["kernels", "a.h"]]'],
    ids=["empty", "garbage", "wrong-shape"],
)
def test_an_unreadable_dependency_list_is_a_miss(tmp_path, payload):
    dep = _write(tmp_path / "dep.h", "// v1")
    leaf = _publish_leaf(tmp_path, [dep])
    (leaf / cache._DEPS_FILE).write_bytes(payload)
    assert cache.find_prebuilt(scope=tmp_path, module_name="m") is None


def test_a_foreign_leaf_does_not_block_a_valid_one(tmp_path):
    """A leaf naming a file that does not exist here is skipped, not fatal.

    A shared, merged manifest could not do this: one unresolvable entry would
    make every lookup fail permanently on this machine.
    """
    dep = _write(tmp_path / "dep.h", "// v1")
    good = _publish_leaf(tmp_path, [dep])

    foreign = tmp_path / f"{cache._DEPS_KEY_PREFIX}{'0' * 16}"
    foreign.mkdir()
    (foreign / cache._DEPS_FILE).write_bytes(
        msgspec.json.encode(
            [cache._DepEntry(root="sys", relpath="include/c++/99/absent.h", digest="x")]
        )
    )
    (foreign / "m.so").write_bytes(b"")
    os.utime(foreign, None)  # make the foreign leaf the newest

    assert cache.find_prebuilt(scope=tmp_path, module_name="m") == good / "m.so"


def test_a_hit_survives_an_unwritable_cache(tmp_path, monkeypatch):
    """Touching the leaf is bookkeeping; it must never turn a hit into a crash.

    The cache root can be a read-only mount, and a prune racing the lookup
    leaves nothing to touch -- either way `os.utime` raises, and before this it
    escaped `find_prebuilt` and took `load_jit` down on an otherwise good hit.
    """
    header = _write(tmp_path / "a.h", "x")
    scope = tmp_path / "scope"
    _publish_leaf(scope, [header], module_name="m")

    def deny(*args, **kwargs):
        raise PermissionError("read-only file system")

    monkeypatch.setattr(cache.os, "utime", deny)
    assert cache.find_prebuilt(scope=scope, module_name="m") is not None


def test_missing_library_is_not_a_hit(tmp_path):
    dep = _write(tmp_path / "dep.h", "// v1")
    leaf = _publish_leaf(tmp_path, [dep])
    (leaf / "m.so").unlink()
    assert cache.find_prebuilt(scope=tmp_path, module_name="m") is None


# --------------------------------------------------------------------------
# Commit-side guards
# --------------------------------------------------------------------------


def test_empty_dependency_scan_is_rejected():
    """An empty scan must not be recorded: it would narrow the checked set to
    nothing, the one shape of bad recorded data that could cause reuse."""
    assert not cache._covers_direct_sources(entries=[], direct_sources=["/x/a.cuh"])


def test_scan_missing_a_direct_source_is_rejected(tmp_path):
    other = _write(tmp_path / "other.h", "// x")
    entries = _entries([other])
    assert not cache._covers_direct_sources(
        entries=entries, direct_sources=[str(tmp_path / "a.cuh")]
    )
    assert cache._covers_direct_sources(entries=entries, direct_sources=[str(other)])


def test_build_directory_entries_are_dropped(tmp_path):
    """The generated translation unit is not a dependency of itself.

    Its path is unstable and its contents are already a function of inputs the
    build key covers, so recording it would defeat reuse across clones.
    """
    build_dir = (tmp_path / "build").resolve()
    generated = _write(build_dir / "cuda.cu", "// generated")
    outside = _write(tmp_path / "real.h", "// real")
    entries = cache._to_entries(dependencies=[generated, outside], build_dir=build_dir)
    assert [entry.relpath for entry in entries] == [str(outside)]


def test_build_directory_entries_are_dropped_behind_a_symlink(tmp_path):
    """The staging dir's own files are dropped even behind a symlinked cache root.
    Recorded, they vanish when the leaf is published, so the leaf never hits."""
    volume = tmp_path / "volume"
    volume.mkdir()
    (tmp_path / "cache").symlink_to(volume)
    build_dir = tmp_path / "cache" / "build"
    _write(build_dir / "cuda.cu", "// generated")
    outside = _write(tmp_path / "real.h", "// real")
    entries = cache._to_entries(
        dependencies=[pathlib.Path("cuda.cu"), outside], build_dir=build_dir
    )
    assert [entry.relpath for entry in entries] == [str(outside)]


def test_publish_loses_the_race_gracefully(tmp_path):
    """Two processes building identical content: the loser adopts the winner's leaf."""
    winner = tmp_path / "leaf"
    winner.mkdir()
    (winner / "m.so").write_bytes(b"winner")
    staging = tmp_path / "staging"
    staging.mkdir()
    (staging / "m.so").write_bytes(b"loser")

    assert cache._publish(staging=staging, leaf=winner) == winner
    assert (winner / "m.so").read_bytes() == b"winner"


def test_build_lock_excludes_a_second_holder(tmp_path):
    """One compile per module variant per node, not one per process.

    Every tensor-parallel rank hits the same cold cache at the same instant.
    Without exclusion each runs a full compile — measured with 8 ranks, all
    eight compiled; with it, one compiled and seven took the cache. The lock
    saves duplicated work only; the atomic rename is what makes publication
    safe, so a missing lock is slow rather than wrong.
    """
    import threading

    from sglang.kernels.jit.utils.compile import loader

    held, release, contender_entered = (threading.Event() for _ in range(3))

    def holder():
        with loader._build_lock(tmp_path):
            held.set()
            release.wait(5)

    def contender():
        with loader._build_lock(tmp_path):
            contender_entered.set()

    first = threading.Thread(target=holder)
    first.start()
    assert held.wait(5)

    second = threading.Thread(target=contender)
    second.start()
    assert not contender_entered.wait(0.3), "entered while the lock was held"

    release.set()
    first.join(5)
    second.join(5)
    assert contender_entered.is_set(), "never entered after the lock was released"


def test_parallel_compile_queries_the_device_before_its_threads(monkeypatch):
    """Builders probe the GPU, and concurrent first probes abort the process on ROCm,
    so the calling thread must make the first device query before any builder runs."""
    import threading

    import torch

    from sglang.kernels.jit.utils.compile.parallel import parallel_compile

    queried_from = []
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda device: queried_from.append(threading.current_thread()),
    )

    seen = parallel_compile([lambda: list(queried_from)] * 2)
    assert seen == [[threading.current_thread()]] * 2


# --------------------------------------------------------------------------
# ninja generation
# --------------------------------------------------------------------------


def test_generated_ninja_keeps_depfiles_on_disk():
    """`deps = gcc` must not be emitted.

    That setting folds each depfile into ninja's binary log and deletes it,
    leaving the cache with nothing to record the dependency closure from.
    """
    text = ninja.generate(_spec(cuda_wrappers=(("run", "K::run"),)))
    assert "deps = gcc" not in text
    assert "depfile = $out.d" in text


@pytest.mark.parametrize("cudart_name", ["libcudart.so", "libcudart.so.13"])
def test_pure_cpp_module_does_not_link_the_gpu_runtime(
    tmp_path, monkeypatch, cudart_name
):
    """A module with no `.cu` sources must not ask the linker for libcudart.

    `ngram_corpus` is five .cpp files and no device code, and it is built on
    CPU-only CI runners that have no CUDA toolkit — linking it there fails with
    `cannot find -lcudart`. tvm-ffi keyed the runtime flags off the presence of
    `.cu` sources for exactly this reason.
    """
    # CUDA pip wheels may ship only the versioned soname, without libcudart.so.
    (tmp_path / cudart_name).touch()
    monkeypatch.setattr(toolchain, "cuda_lib_dir", lambda: str(tmp_path))
    cpu_only = _spec(cpp_files=("/tmp/a.cpp",), cpp_wrappers=(), header_only=False)
    ldflags = next(
        line
        for line in ninja.generate(cpu_only).splitlines()
        if line.startswith("ldflags = ")
    )
    gpu_runtime_flags = {
        "-lcudart",
        f"-l:{cudart_name}",
        "-lamdhip64",
        "-lhggcrt1",
        "-lhggc",
    }
    assert not gpu_runtime_flags.intersection(ldflags.split())

    with_device = _spec(cuda_files=("/tmp/a.cu",), cpp_wrappers=(), header_only=False)
    ldflags = next(
        line
        for line in ninja.generate(with_device).splitlines()
        if line.startswith("ldflags = ")
    )
    if toolchain.is_sail_runtime():
        assert {"-lhggcrt1", "-lhggc"} <= set(ldflags.split())
    elif toolchain.is_hip_runtime():
        assert "-lamdhip64" in ldflags.split()
    else:
        expected = "-lcudart" if cudart_name == "libcudart.so" else f"-l:{cudart_name}"
        assert expected in ldflags.split()


def test_generated_ninja_is_deterministic():
    spec = _spec(cuda_wrappers=(("run", "K::run"),))
    assert ninja.generate(spec) == ninja.generate(spec)


# --------------------------------------------------------------------------
# depfile parsing
# --------------------------------------------------------------------------


def test_depfile_parsing_handles_continuations_and_escaped_spaces():
    text = "cuda_0.o: /a/cuda.cu \\\n  /a/with\\ space.cuh \\\n  /b/plain.h\n"
    assert ninja._parse_depfile(text) == [
        "/a/cuda.cu",
        "/a/with space.cuh",
        "/b/plain.h",
    ]


def test_depfile_parsing_unescapes_hash_and_dollar():
    """A depfile path containing # or $ must be recorded with its literal spelling."""
    text = "x.o: /a/b\\#c.h /a/d$$e.h /ok.h\n"
    assert ninja._parse_depfile(text) == [
        "/a/b#c.h",
        "/a/d$e.h",
        "/ok.h",
    ]


# --------------------------------------------------------------------------
# Layout
# --------------------------------------------------------------------------


def test_a_family_target_compiles_and_caches_as_itself(monkeypatch):
    # CUDA family target 与 SAIL/ROCm 的架构命名不同，使用受控 CUDA 探针。
    monkeypatch.setattr(toolchain, "is_sail_runtime", lambda: False)
    monkeypatch.setattr(toolchain, "is_hip_runtime", lambda: False)
    monkeypatch.setattr(cache, "is_sail_runtime", lambda: False)
    monkeypatch.setattr(cache, "is_hip_runtime", lambda: False)
    monkeypatch.setattr(cache, "is_musa_runtime", lambda: False)
    family = CompileArch(10, 0, "f")
    assert "-gencode=arch=compute_100f,code=sm_100f" in ninja.generate(
        _spec(compile_arch=family)
    )
    scope = cache.build_key_dir(
        module_name="sgl_kernel_jit_activation_bf16_t", build_key="abc", arch=family
    )
    assert scope.parent.parent.name == "sm100f"


@pytest.mark.parametrize(
    "local, cuda, family",
    [
        (CompileArch(10, 3, "a"), (13, 1), CompileArch(10, 0, "f")),
        (CompileArch(10, 0, "a"), (13, 1), CompileArch(10, 0, "f")),
        (CompileArch(12, 1, "a"), (13, 1), CompileArch(12, 0, "f")),
        (CompileArch(9, 0, "a"), (13, 1), CompileArch(9, 0, "a")),
        (CompileArch(10, 3, "a"), (12, 8), CompileArch(10, 3, "a")),
    ],
)
def test_cuda_arch_policy_resolves_the_family_target(monkeypatch, local, cuda, family):
    monkeypatch.setattr(arch, "get_compile_arch", lambda kernel_name="": local)
    monkeypatch.setattr(arch, "jit_cuda_version", lambda: cuda)
    monkeypatch.setattr(arch, "is_hip_runtime", lambda: False)
    monkeypatch.setattr(arch, "is_musa_runtime", lambda: False)
    monkeypatch.setattr(arch, "is_sail_runtime", lambda: False)
    assert arch.resolve_compile_arch("specific") == local
    assert arch.resolve_compile_arch("family") == family
    with pytest.raises(ValueError, match="CUDA arch policy"):
        arch.resolve_compile_arch("exact")


@pytest.mark.parametrize(
    "option,operand",
    [
        ("-gencode", "arch=compute_89,code=sm_89"),
        ("--generate-code", "arch=compute_89,code=sm_89"),
        ("-Xptxas", "--split-compile=0"),
        ("--ptxas-options", "-v,--register-usage-level=10"),
    ],
)
@pytest.mark.parametrize("joined", [False, True])
def test_hgcc_removes_nvcc_options_without_leaving_operands(option, operand, joined):
    """Orphaned arch=... operands and joined ptxas flags break HGCC builds."""
    flags = ["--ftz=false", "-DSGL_TOPK_MODE=1"]
    flags += [f"{option}={operand}"] if joined else [option, operand]
    flags += ["--fmad=false", "-O3", "-Xcompiler", "-fPIC"]
    original = flags.copy()
    assert filter_hgcc_flags(flags) == [
        "--ftz=false",
        "-DSGL_TOPK_MODE=1",
        "--fmad=false",
        "-O3",
        "-Xcompiler",
        "-fPIC",
    ]
    assert flags == original


def test_hgcc_unsupported_warning_option_preserves_math_flags():
    """TileLang's v2 diagnostic switch is rejected by the HGCC 2.2 driver."""
    assert filter_hgcc_flags(
        ["--ftz=false", "-Wno-deprecated-declarations", "--fmad=false"]
    ) == ["--ftz=false", "--fmad=false"]


def test_hgcc_mixed_nvcc_flags_preserve_math_option_order():
    """Dropping CUDA-only tuning must not weaken explicit FTZ/FMA settings."""
    flags = [
        "--use_fast_math",
        "-gencode",
        "arch=compute_89,code=sm_89",
        "--ftz=false",
        "-Xptxas=-v",
        "--ptxas-options",
        "--register-usage-level=10",
        "--fmad=false",
        "--expt-relaxed-constexpr",
    ]
    assert filter_hgcc_flags(flags) == [
        "--use_fast_math",
        "--ftz=false",
        "--fmad=false",
        "--expt-relaxed-constexpr",
    ]


def _patch_jit_platform(monkeypatch, platform: str) -> None:
    target = CompileArch(12, 0, "f")
    monkeypatch.setattr(loader, "resolve_compile_arch", lambda *a, **kw: target)
    for mod in (arch, loader, toolchain, cache):
        for name in ("hip", "musa", "sail"):
            attr = f"is_{name}_runtime"
            if hasattr(mod, attr):
                monkeypatch.setattr(mod, attr, lambda n=name: platform == n)
    if platform == "hip":
        monkeypatch.setattr(
            arch, "rocm_gcn_arch_name", lambda: "gfx950:sramecc+:xnack-"
        )
        monkeypatch.setattr(
            toolchain, "gpu_arch_name", lambda: "gfx950:sramecc+:xnack-"
        )
    elif platform == "musa":
        monkeypatch.setattr(
            toolchain,
            "base_include_paths",
            lambda: ["/opt/tvm_ffi/include"],
        )
        monkeypatch.setattr(
            toolchain, "toolkit_home", lambda: pathlib.Path("/opt/musa")
        )
    elif platform == "sail":
        monkeypatch.setattr(
            toolchain,
            "base_include_paths",
            lambda: ["/opt/tvm_ffi/include"],
        )
    monkeypatch.setattr(toolchain, "compilers", lambda: ("c++", f"/opt/{platform}/cc"))
    monkeypatch.setattr(
        toolchain,
        "tvm_ffi_paths",
        lambda: (("/opt/tvm_ffi/include",), "/opt/tvm_ffi/lib", "tvm_ffi"),
    )
    monkeypatch.setattr(cache, "_environment_fingerprint", lambda *a, **kw: "fp")


@pytest.mark.parametrize("platform", ["cuda", "hip", "musa", "sail"])
def test_nvcc_host_opt_level_ninja_flags_and_cache_key_isolation(monkeypatch, platform):
    """Direct -O0 reaches ninja's cudaflags (separating build_key) on CUDA/nvcc
    while leaving C++ cxxflags and non-nvcc backends untouched at -O3."""
    _patch_jit_platform(monkeypatch, platform)

    spec_default, ninja_default = loader._prepare_build_spec(
        "sample_mod",
        cuda_wrappers=[("run", "Kernel::run")],
    )
    spec_o0, ninja_o0 = loader._prepare_build_spec(
        "sample_mod",
        cuda_wrappers=[("run", "Kernel::run")],
        nvcc_host_opt_level=0,
    )
    spec_o3, ninja_o3 = loader._prepare_build_spec(
        "sample_mod",
        cuda_wrappers=[("run", "Kernel::run")],
        nvcc_host_opt_level=3,
    )

    def _flag_line(build_text: str, prefix: str) -> list[str]:
        return next(
            line for line in build_text.splitlines() if line.startswith(prefix)
        ).split()

    cuda_flags_o0 = _flag_line(ninja_o0, "cudaflags = ")
    cxx_flags_o0 = _flag_line(ninja_o0, "cxxflags = ")
    assert "-O3" in cxx_flags_o0
    assert "-O0" not in cxx_flags_o0

    key_default = cache.compute_build_key(spec_default, build_file=ninja_default)
    key_o0 = cache.compute_build_key(spec_o0, build_file=ninja_o0)
    key_o3 = cache.compute_build_key(spec_o3, build_file=ninja_o3)
    assert key_o3 == key_default

    if platform == "cuda":
        assert "-O0" in cuda_flags_o0
        assert "-O3" not in cuda_flags_o0
        # Must not be emitted as `-Xcompiler -O0`, which nvcc's own -O3 overrides.
        assert "-Xcompiler -O0" not in ninja_o0
        assert key_o0 != key_default
    else:
        assert "-O3" in cuda_flags_o0
        assert "-O0" not in cuda_flags_o0
        assert key_o0 == key_default


@pytest.mark.parametrize("platform", ["cuda", "hip", "musa", "sail"])
def test_nvcc_host_opt_level_rejects_conflicting_extra_cuda_cflags(
    monkeypatch, platform
):
    """On CUDA, top-level -O/--optimize flags in extra_cuda_cflags (including
    compound strings) would follow default flags and silently override
    nvcc_host_opt_level; sub-tool options are allowed. Non-nvcc backends still
    validate type/range but ignore nvcc_host_opt_level without rejecting caller
    -O flags."""
    _patch_jit_platform(monkeypatch, platform)

    if platform == "cuda":
        for bad_flags in (
            ["-O3"],
            ["--use_fast_math", "-O2"],
            ["--use_fast_math -O2"],
            ["--optimize 2"],
            ["-O0"],
            ["-Os"],
            ["-Ofast"],
            ["--optimize=3"],
            ["-Xptxas", "-O3", "-O2"],
            ["-Xptxas -O3 -O2"],
        ):
            with pytest.raises(ValueError, match="conflicts with"):
                loader._prepare_build_spec(
                    "sample_mod",
                    cuda_wrappers=[("run", "Kernel::run")],
                    extra_cuda_cflags=bad_flags,
                    nvcc_host_opt_level=0,
                )

        for allowed_flags in (
            ["-Xptxas", "-O3"],
            ["-Xptxas -O3"],
            ["-Xptxas=-O3"],
            ["--ptxas-options", "-O3"],
            ["-Xcicc", "-O3"],
            ["-Xlinker", "-O1"],
            ["-Xcompiler", "-O3"],
            ["--compiler-options", "-O3"],
        ):
            spec, _ = loader._prepare_build_spec(
                "sample_mod",
                cuda_wrappers=[("run", "Kernel::run")],
                extra_cuda_cflags=allowed_flags,
                nvcc_host_opt_level=0,
            )
            assert tuple(allowed_flags) == spec.cuda_cflags[-len(allowed_flags) :]

        # Without nvcc_host_opt_level, legacy callers passing -O3 remain valid.
        spec, _ = loader._prepare_build_spec(
            "sample_mod",
            cuda_wrappers=[("run", "Kernel::run")],
            extra_cuda_cflags=["-O3"],
        )
        assert "-O3" in spec.cuda_cflags
    else:
        spec, build_text = loader._prepare_build_spec(
            "sample_mod",
            cuda_wrappers=[("run", "Kernel::run")],
            extra_cuda_cflags=["-O2"],
            nvcc_host_opt_level=0,
        )
        assert "-O3" in spec.cuda_cflags
        assert "-O0" not in spec.cuda_cflags
        assert spec.cuda_cflags[-1] == "-O2"
        cuda_line = next(
            line for line in build_text.splitlines() if line.startswith("cudaflags = ")
        ).split()
        assert "-O3" in cuda_line
        assert "-O2" in cuda_line
        assert "-O0" not in cuda_line

        for bad_level in (1.0, 4, True):
            with pytest.raises(ValueError, match="Invalid nvcc_host_opt_level"):
                loader._prepare_build_spec(
                    "sample_mod",
                    cuda_wrappers=[("run", "Kernel::run")],
                    extra_cuda_cflags=["-O2"],
                    nvcc_host_opt_level=bad_level,
                )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
