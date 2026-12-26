"""CPU-only tests for the JIT prewarm manifest: what is recorded replays as the same call."""

from __future__ import annotations

import pytest

from sglang.kernels.jit.utils.compile import loader, prewarm
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

_CALL = dict(
    cuda_files=["sampling/softmax.cuh"],
    cuda_wrappers=[("softmax", "SoftmaxKernel<512, 4>::run")],
    extra_cuda_cflags=["--use_fast_math"],
    header_only=True,
    cuda_arch_policy="family",
)


@pytest.fixture
def manifest(tmp_path, monkeypatch):
    path = tmp_path / "prewarm" / "m.jsonl"
    monkeypatch.setattr(prewarm, "_manifest", None)
    monkeypatch.setattr(prewarm, "_recorded", set())
    prewarm.set_manifest(path)
    return path


def test_replay_reproduces_the_recorded_call(manifest, monkeypatch):
    prewarm.record(("sampling_softmax", 512, 4), dict(_CALL, cpp_files=None))
    prewarm.record(("sampling_softmax", 512, 4), dict(_CALL))  # deduped
    assert len(manifest.read_text().splitlines()) == 1

    calls = []
    monkeypatch.setattr(loader, "load_jit", lambda *a, **kw: calls.append((a, kw)))
    thread = prewarm.start_replay(manifest, max_workers=1)
    thread.join()
    assert calls == [(("sampling_softmax", "512", "4"), _CALL)]


def test_first_manifest_wins(manifest, tmp_path):
    prewarm.set_manifest(tmp_path / "other.jsonl")
    prewarm.record(("a",), {})
    assert manifest.exists() and not (tmp_path / "other.jsonl").exists()


def test_stale_entries_do_not_stop_replay(manifest, monkeypatch):
    prewarm.record(("bad",), {})
    prewarm.record(("good",), {})
    built = []

    def load_jit(*args, **kwargs):
        if args == ("bad",):
            raise RuntimeError("source moved")
        built.append(args)

    monkeypatch.setattr(loader, "load_jit", load_jit)
    prewarm.start_replay(manifest, max_workers=2).join()
    assert built == [("good",)]


def test_nothing_to_replay(tmp_path):
    assert prewarm.start_replay(tmp_path / "missing.jsonl") is None


def test_restart_appends_only_new_requests(manifest, monkeypatch):
    prewarm.record(("a",), {})
    monkeypatch.setattr(prewarm, "_manifest", None)
    monkeypatch.setattr(prewarm, "_recorded", set())
    prewarm.set_manifest(manifest)  # a new process on the same manifest
    prewarm.record(("a",), {})
    prewarm.record(("b",), {})
    assert len(manifest.read_text().splitlines()) == 2
