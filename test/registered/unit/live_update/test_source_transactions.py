"""CPU tests for candidate identity, exact undo, and Git discovery."""

import os
import subprocess
import sys
from pathlib import Path

import pytest

from sglang.srt.live_update.git_changes import discover_changes
from sglang.srt.live_update.plan import FileChange, Level, evaluate_apply_policy, plan
from sglang.srt.live_update.recorder import ProcessRole, StageRecord
from sglang.srt.live_update.source_tree import (
    EDIT_CACHE_SIZE,
    InvalidSourcePathError,
    SourceTree,
    StaleTreeError,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

PATH = "srt/layers/worker.py"
OLD = "def f(): return 1\r\n"
NEW = "def f(): return 2\n"


def digests(tree):
    return tree.digest(), tree.weight_digest(), tree.forward_digest()


def test_zero_copy_preview_matches_disk_and_raw_undo(tmp_path, monkeypatch):
    tree = SourceTree(str(tmp_path / "live"))
    original = {
        PATH: OLD.encode(),
        "srt/models/m.py": b"v=1",
        "other": b"\0\xff",
        "kernels/a.cu": b"// header",
    }
    tree.write_bytes(original)
    base = digests(tree)
    patch = {
        PATH: None,
        "srt/models/m.py": b"v=2",
        "kernels/b.cu": b"",
        "other": b"\xff",
    }
    disk = tree.stage_bytes(patch, base[0])
    old_stat = Path(tree.root, "kernels/a.cu").stat()
    with monkeypatch.context() as m:

        def forbidden(*args, **kwargs):
            raise AssertionError("preview copied files or changed disk")

        m.setattr("shutil.copytree", forbidden)
        m.setattr("os.link", forbidden)
        m.setattr("tempfile.TemporaryDirectory", forbidden)
        view = tree.stage_for_plan(patch, base[0])
    patch[PATH] = b"tampered"
    assert view.read(PATH) is None
    assert view.read_all_bytes() == disk.read_all_bytes()
    assert digests(view) == digests(disk)
    assert all(x != y for x, y in zip(base, digests(view)))
    assert tree.read_all_bytes() == original
    assert Path(tree.root, "kernels/a.cu").stat().st_ctime_ns == old_stat.st_ctime_ns
    with pytest.raises(RuntimeError):
        view.write({PATH: "oops"})
    view.discard_staged()
    disk.discard_staged()
    assert not Path(disk.root).exists() and digests(tree) == base
    undo = tree.write_bytes(patch, base[0])
    tree.write_bytes(undo)
    assert tree.read_all_bytes() == original and tree.read(PATH) == OLD
    with pytest.raises(UnicodeDecodeError):
        tree.write({PATH: NEW, "other": "ok"})
    assert tree.read_all_bytes() == original


def test_copy_dereferences_internal_links_without_sharing_storage(tmp_path):
    src = tmp_path / "src"
    src.mkdir()
    (src / "a.py").write_text(OLD)
    (src / "b.py").symlink_to("a.py")
    (tmp_path / "outside").write_text("outside")
    (src / "external").symlink_to(tmp_path / "outside")
    tree = SourceTree.copy_from(src, tmp_path / "active")
    (src / "a.py").write_text("overwritten")
    assert tree.read_all_bytes() == {"a.py": OLD.encode(), "b.py": OLD.encode()}


def test_same_size_same_mtime_drift_is_not_masked_by_digest(tmp_path):
    tree = SourceTree(str(tmp_path))
    tree.write({"a.py": "v=1", PATH: OLD})
    base = tree.digest()
    view = tree.stage_for_plan({PATH: NEW.encode()}, base)
    a = tmp_path / "a.py"
    st = a.stat()
    a.write_text("v=2")
    os.utime(a, ns=(st.st_atime_ns, st.st_mtime_ns))
    # Exercise the write preflight fast path before digest() forces a scan.
    with pytest.raises(StaleTreeError):
        tree.write({PATH: NEW}, base)
    assert tree.active_digest() != base
    assert tree.digest() != base
    with pytest.raises(StaleTreeError):
        view.verify_staged()
    assert tree.read(PATH) == OLD


def test_stale_or_hidden_candidate_change_never_executes(tmp_path):
    tree = SourceTree(str(tmp_path))
    tree.write({PATH: OLD})
    normal = tree.stage_for_plan({PATH: NEW.encode()}, tree.digest())
    rec = StageRecord(role=ProcessRole.RANK, pid=1, coverage_complete=True)
    change = FileChange(path=PATH, old=OLD, new=NEW)
    assert plan([change], [rec], normal).level == Level.WARM_RESTART
    hidden = tree.stage_for_plan(
        {PATH: NEW.encode(), "srt/server_args.py": b"X=1"}, tree.digest()
    )
    for edits, view in (
        ([change], hidden),
        ([], normal),
        ([FileChange(path=PATH, old="fake", new=NEW)], normal),
    ):
        p = plan(edits, [rec], view)
        assert evaluate_apply_policy(p, True).action == "refresh"


def test_replay_uses_supplied_revisions_but_transactions_bind_old_bytes(tmp_path):
    """An active checkout can provide import context for older revisions."""
    tree = SourceTree(str(tmp_path))
    tree.write_bytes({PATH: b"pass", "kernels/aot/x.cubin": b"\xff"})
    rec = StageRecord(role=ProcessRole.RANK, pid=1, coverage_complete=True)
    change = FileChange(path=PATH, old=OLD, new=NEW)
    replay = plan([change], [rec], tree)
    assert not replay.stale and replay.level == Level.WARM_RESTART
    assert plan([change], [rec], tree, base_digest=tree.digest()).stale
    binary = FileChange(path="kernels/aot/x.cubin", old=b"\xff", new=b"\xfe")
    candidate = tree.stage_for_plan({binary.path: binary.new}, tree.digest())
    for source in tree, candidate:
        p = plan([binary], [rec], source)
        assert (
            p.full_restart and evaluate_apply_policy(p).action == "external_cold_start"
        )


@pytest.mark.parametrize("materialize", [True, False])
def test_noop_patch_is_ignored_but_unrelated_drift_invalidates_view(
    tmp_path, materialize
):
    tree = SourceTree(str(tmp_path / "active"))
    tree.write({PATH: OLD, "same.py": "pass", "other.py": "pass"})
    rec = StageRecord(role=ProcessRole.RANK, pid=1, coverage_complete=True)
    change = FileChange(path=PATH, old=OLD, new=NEW)
    noop = FileChange(path="same.py", old="pass", new="pass")
    stage = tree.stage_bytes if materialize else tree.stage_for_plan
    view = stage({PATH: NEW.encode(), "same.py": b"pass", "gone": None}, tree.digest())
    try:
        assert not plan([change, noop], [rec], view).stale
        assert plan([noop], [rec], view).stale
        tree.write({"other.py": "x = 1"})
        assert plan([change], [rec], view).stale
    finally:
        view.discard_staged()


def test_symlinks_noncanonical_paths_and_redirection_are_rejected(tmp_path):
    tree = SourceTree(str(tmp_path))
    tree.write({PATH: OLD})
    digest = tree.digest()
    (tmp_path / "link").symlink_to("srt")
    for name in (
        "link/file.py",
        "../x",
        "//x",
        "a/./x",
        "a//x",
        "a\\b",
        "a.pyc",
        "__pycache__/a",
        ".git/index",
        "",
    ):
        with pytest.raises(InvalidSourcePathError):
            tree.write({name: "x"})
    with pytest.raises(InvalidSourcePathError):
        tree.stage_for_plan({PATH: b"x"}, digest)
    with pytest.raises(InvalidSourcePathError):
        tree.write({"sub": "a", "sub/file": "b"})


def test_atomic_write_rolls_back_late_failure_and_invalidates_bytecode(
    tmp_path, monkeypatch
):
    tree = SourceTree(str(tmp_path))
    tree.write({"a.py": OLD, "b.py": OLD})
    cache = tmp_path / "__pycache__"
    cache.mkdir()
    stale = cache / "a.cpython-312.pyc"
    stale.write_bytes(b"old")
    invalidate = tree._invalidate_pyc_for

    def fail(target):
        if target.name == "b.py" and target.read_bytes() == NEW.encode():
            raise OSError("failed after replacement")
        invalidate(target)

    monkeypatch.setattr(tree, "_invalidate_pyc_for", fail)
    with pytest.raises(OSError, match="after replacement"):
        tree.write({"a.py": NEW, "b.py": NEW})
    assert tree.read("a.py") == tree.read("b.py") == OLD
    assert not stale.exists()


def test_discover_against_active_after_revert_with_untracked_and_deleted(tmp_path):
    checkout = tmp_path / "checkout"
    pkg = checkout / "python/sglang"
    pkg.mkdir(parents=True)
    subprocess.run(["git", "init", "-q"], cwd=checkout, check=True)
    (pkg / "existing.py").write_bytes(OLD.encode())
    (pkg / "new file.py").write_text(NEW)
    (pkg / "ignored.txt").write_text("ignored")
    (checkout / ".gitignore").write_text("ignored.txt\n")
    active = SourceTree(str(tmp_path / "active"))
    active.write({"gone.py": OLD, "existing.py": NEW})
    digest, patch = discover_changes(active, checkout)
    assert patch == {
        "existing.py": OLD.encode(),
        "gone.py": None,
        "new file.py": NEW.encode(),
        "ignored.txt": b"ignored",
    }
    active.write_bytes(patch, digest)
    assert discover_changes(active, checkout) == (active.digest(), {})
    (pkg / "existing.py").write_text(NEW)
    assert discover_changes(active, checkout)[1] == {"existing.py": NEW.encode()}


def test_cached_manifest_remains_immutable_and_checkable(tmp_path):
    tree = SourceTree(str(tmp_path))
    tree.write({PATH: OLD})
    view = tree.stage_for_plan({PATH: NEW.encode()}, tree.digest())
    d = view.digest()
    view.manifest()[1].clear()
    assert view.digest() == d
    with pytest.raises(TypeError):
        view._patch[PATH] = OLD.encode()
    tree.write({"srt/other.py": OLD})
    with pytest.raises(StaleTreeError):
        view.digest()
    with pytest.raises(StaleTreeError):
        view.forward_digest()


def test_many_edits_do_not_evict_unchanged_importers(tmp_path):
    tree = SourceTree(tmp_path)
    tree.write({"core.py": "x = 0", "user.py": "import core"})
    digest = tree.digest()
    calls = []

    def analyze(text):
        calls.append(text)
        return text

    for i in range(1, 2 * EDIT_CACHE_SIZE + 1):
        value = f"x = {i}"
        view = tree.stage_for_plan({"core.py": value.encode()}, digest)
        assert view.dependency_analysis("user.py", analyze) == "import core"
        assert view.dependency_analysis("core.py", analyze, value) == value
    assert calls.count("import core") == 1
    assert len(tree._edit_analyses) == EDIT_CACHE_SIZE
    assert tree.dependency_analysis("core.py", analyze, "x = 1") == "x = 1"
    assert calls.count("x = 1") == 2


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
