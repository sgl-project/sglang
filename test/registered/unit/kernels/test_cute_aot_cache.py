"""CPU-only tests for the persistent CuTe DSL cache's packaged (read-only) roots.

Objects are synthetic files and loading is stubbed, so the lookup order and the
rule that a packaged root is never written are checked without CuTe or a GPU.
"""

from __future__ import annotations

import importlib.metadata
import os
import pathlib

import pytest

from sglang.kernels.jit import cute_aot_cache as cac
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")

KEY = ("kernel", (("m", 1),))


@pytest.fixture(autouse=True)
def _isolated(monkeypatch):
    """No installed package adds roots, and roots resolve afresh per test."""
    monkeypatch.setattr(importlib.metadata, "entry_points", lambda group=None: [])
    monkeypatch.delenv("SGLANG_CUTE_AOT_PREBUILT_DIRS", raising=False)
    cac.clear_packaged_roots()
    yield
    cac.clear_packaged_roots()


@pytest.fixture
def loads(monkeypatch):
    """Stub the object loader: a loaded function is the object's text; an object
    whose text is "broken" fails to load. Returns the paths loaded, in order."""
    seen: list[pathlib.Path] = []

    def load(path, prefix, enable_tvm_ffi):
        seen.append(pathlib.Path(path))
        text = pathlib.Path(path).read_text()
        if text == "broken":
            raise RuntimeError("not an object")
        return text

    monkeypatch.setattr(cac, "_load_object", load)
    return seen


def _cache(tmp_path, *packaged):
    return cac.JITPersistentCache(
        tmp_path / "cache", enable_tvm_ffi=False, packaged_paths=packaged
    )


def _object(directory: pathlib.Path, cache, text: str) -> pathlib.Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{cache._key_to_hash(KEY)}.o"
    path.write_text(text)
    return path


def _tree(root: pathlib.Path) -> dict[str, str]:
    return {
        str(p.relative_to(root)): p.read_text() for p in root.rglob("*") if p.is_file()
    }


def test_a_packaged_object_serves_a_cache_miss(tmp_path, loads):
    package = tmp_path / "pkg"
    jit = _cache(tmp_path, package)
    obj = _object(package, jit, "from package")
    before = _tree(package)
    assert KEY in jit
    assert jit[KEY] == "from package"
    assert loads == [obj]
    assert _tree(package) == before  # no lock file, no copy, nothing written
    assert list(jit.cache_path.iterdir()) == []  # nor a lock file in the cache dir


def test_the_cache_directory_is_searched_before_the_package(tmp_path, loads):
    package = tmp_path / "pkg"
    jit = _cache(tmp_path, package)
    _object(package, jit, "from package")
    _object(jit.cache_path, jit, "from cache")
    assert jit[KEY] == "from cache"


def test_a_packaged_object_that_fails_to_load_is_kept_and_skipped(tmp_path, loads):
    broken, good = tmp_path / "broken", tmp_path / "good"
    jit = _cache(tmp_path, broken, good)
    bad = _object(broken, jit, "broken")
    _object(good, jit, "from good")
    assert jit[KEY] == "from good"
    assert bad.read_text() == "broken"


def test_a_miss_everywhere_is_a_miss(tmp_path, loads, monkeypatch):
    package = tmp_path / "pkg"
    package.mkdir()
    jit = _cache(tmp_path, package)
    looked = []
    real = jit._try_load_from_packages
    monkeypatch.setattr(jit, "_try_load_from_packages", lambda *a: looked.append(a) or real(*a))
    assert KEY not in jit
    assert loads == []
    assert len(looked) == 1  # the packages are searched once per miss


def test_a_compile_is_stored_in_the_cache_directory_only(tmp_path, loads):
    package = tmp_path / "pkg"
    package.mkdir()
    jit = _cache(tmp_path, package)

    class _Compiled:
        def export_to_c(self, directory, name, function_prefix):
            (pathlib.Path(directory) / f"{name}.o").write_text("compiled")

    jit[KEY] = _Compiled()
    stored = jit.cache_path / f"{jit._key_to_hash(KEY)}.o"
    assert stored.read_text() == "compiled"
    assert _tree(package) == {}


def test_packaged_roots_come_from_the_env_then_entry_points(tmp_path, monkeypatch):
    first, second, from_package = (tmp_path / n for n in ("a", "b", "ep"))
    for path in (first, second, from_package):
        path.mkdir()

    class _EntryPoint:
        name = "test-pack"

        def load(self):
            return lambda: str(from_package)

    monkeypatch.setattr(
        importlib.metadata,
        "entry_points",
        lambda group=None: (
            [_EntryPoint()] if group == cac.PREBUILT_ENTRY_POINT_GROUP else []
        ),
    )
    missing = tmp_path / "absent"
    monkeypatch.setenv(
        "SGLANG_CUTE_AOT_PREBUILT_DIRS",
        os.pathsep.join(str(p) for p in (first, missing, second)),
    )
    assert cac.packaged_roots() == (first, second, from_package)


def test_get_jit_cache_looks_in_the_same_relative_directory_of_each_root(
    tmp_path, monkeypatch
):
    seen = []

    def fingerprint(paths, enable_tvm_ffi, target_arch):
        seen.append((paths[0], enable_tvm_ffi, target_arch))
        return "fp"

    monkeypatch.setattr(cac, "_compute_source_fingerprint", fingerprint)
    monkeypatch.setattr(cac, "_resolve_target_arch", lambda: "sm_103")
    package = tmp_path / "pkg"
    package.mkdir()
    monkeypatch.setenv("SGLANG_CUTE_AOT_PREBUILT_DIRS", str(package))
    jit = cac.get_jit_cache("glm", cache_dir=tmp_path / "cache", enable_tvm_ffi=False)
    assert jit.cache_path == tmp_path / "cache" / "fp" / "glm"
    assert jit.packaged_paths == (package / "fp" / "glm",)
    assert {s[1:] for s in seen} == {(False, "sm_103")}
    assert not (package / "fp").exists()  # resolving never creates package dirs


def test_a_process_local_cache_has_no_storage(tmp_path, monkeypatch):
    monkeypatch.setenv("SGLANG_CUTE_AOT_PREBUILT_DIRS", str(tmp_path))
    jit = cac.get_jit_cache("glm", cache_dir=None)
    assert type(jit) is cac.JITCache
