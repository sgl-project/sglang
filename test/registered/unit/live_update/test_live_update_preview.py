# SPDX-License-Identifier: Apache-2.0
"""A planning preview must give the same answers as a real staging directory."""

import os
from pathlib import Path

import pytest

from sglang.srt.live_update.plan import _get_tree_index
from sglang.srt.live_update.source_tree import (
    InvalidSourcePathError,
    SourceTree,
    StaleTreeError,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _digests(tree):
    return tree.digest(), tree.weight_digest(), tree.forward_digest()


def test_preview_is_equivalent_to_staging_and_candidate_local(tmp_path):
    tree = SourceTree(str(tmp_path))
    tree.write_bytes(
        {
            "a.py": b"def first(): return 1\n",
            "b.py": b"def other(): return 2\n",
            "call.py": b"from sglang.a import first\n",
            "srt/models/layer.py": b"def compute(): return 1\r\n",
            "kernels/run.py": b'HEADER = "outer.cuh"\n',
            "kernels/outer.cuh": b'#include "initial.h"\n',
            "kernels/blob.co": b"\x00\xff",
        }
    )
    base = _digests(tree)
    for module, name in (("a", "first"), ("b", "other"), ("a", "first")):
        patch = {
            "call.py": f"from sglang.{module} import {name}\n".encode(),
            "srt/models/layer.py": b"def compute(): return 7\r\n",
            "kernels/outer.cuh": f'#include "{module}.h"\n'.encode(),
            "kernels/blob.co": b"",
        }
        view = tree.stage_for_plan(patch, base_digest=base[0])
        index = _get_tree_index(view)
        disk = tree.stage_bytes(patch, base_digest=base[0])
        try:
            assert _digests(view) == _digests(disk)
            assert view.weight_digest() != base[1]
            assert view.forward_digest() != base[2]
            assert index.any_importers[module] == {"call.py"}
            assert index.native_header_importers[module + ".h"] == {"kernels/run.py"}
            fresh = _get_tree_index(disk)
            for key in (
                "module_importers",
                "explicit_symbol_importers",
                "native_header_importers",
                "native_include_edges",
                "file_called_attrs",
                "reexports",
                "loader_files",
            ):
                assert getattr(index, key) == getattr(fresh, key)
        finally:
            disk.discard_staged()
            view.discard_staged()
        assert _digests(tree) == base
        assert not (tree._file_index_cache.keys() & patch.keys())


def test_preview_reuses_only_verified_files(tmp_path, monkeypatch):
    tree = SourceTree(str(tmp_path))
    tree.write({"unchanged.py": "x = 1", "a.py": "x = 2"})
    base = tree.digest()
    unchanged = tmp_path / "unchanged.py"
    stat = unchanged.stat()
    reads = []
    original = Path.read_bytes

    def read(path):
        if path == unchanged:
            reads.append(path)
        return original(path)

    monkeypatch.setattr(Path, "read_bytes", read)
    for v in (3, 4):
        view = tree.stage_for_plan({"a.py": f"x = {v}".encode()}, base_digest=base)
        assert _get_tree_index(view) is not None
        view.discard_staged()
    assert reads == [unchanged]
    assert unchanged.stat().st_ctime_ns == stat.st_ctime_ns
    unchanged.write_text("x = 9")
    os.utime(unchanged, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    with pytest.raises(StaleTreeError):
        tree.stage_for_plan({"a.py": b"x = 3"}, base_digest=base)


def test_preview_rejects_drift_during_index_read(tmp_path):
    tree = SourceTree(str(tmp_path))
    tree.write({"a.py": "x = 2", "b.py": "x = 1"})
    view = tree.stage_for_plan({"a.py": b"x = 3"}, base_digest=tree.digest())
    (tmp_path / "b.py").write_text("x = 4")
    with pytest.raises(StaleTreeError):
        _get_tree_index(view)


def test_preview_path_guards_and_structural_changes(tmp_path):
    tree = SourceTree(str(tmp_path))
    tree.write({"a.py": "x = 1"})
    base = tree.digest()
    for patch in ({"a.py": None}, {"nested/b.py": b"x = 3"}):
        stage = tree.stage_for_plan(patch, base_digest=base)
        try:
            assert isinstance(stage, SourceTree)
            assert stage.digest() != base
        finally:
            stage.discard_staged()
    (tmp_path / "link.py").symlink_to("a.py")
    for path in ("link.py", "../a.py", "a.py"):
        with pytest.raises(InvalidSourcePathError):
            tree.stage_for_plan({path: b"x = 3"}, base_digest=base)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
