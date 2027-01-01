"""CPU unit tests for the HiCache fast_file direct-I/O capability probe (I-044 / P-044).

``HiCacheFastFile._supports_direct_io`` is a *capability probe*: a host pool that
cannot zero-copy (the Qwen4 Mamba host pool with registered PLE slot side states)
raises ``NotImplementedError`` from ``get_page_buffer_meta``. Before the fix that
exception aborted startup; the fix treats it as "unsupported" and falls back to
the staged whole-page path (which carries the side states).

These tests pin the probe contract on CPU -- no GPU, no server, no filesystem:
  * NotImplementedError -> False (the fix; Mamba side-state pool)
  * a normal pool returning page-buffer metadata -> True
  * a pool returning None -> False
  * vector I/O unavailable / unsupported layout -> False without probing
  * a *different* exception still propagates (the catch is narrow, not a blanket
    swallow -- proves the guard has discriminating power)

Usage:
    python -m pytest test/registered/hicache/test_fastfile_direct_io_probe.py -q
"""

import pytest
import torch

from sglang.srt.mem_cache.storage.fast_file.fast_file_store import HiCacheFastFile
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class _FakeHostPool:
    """Minimal stand-in for HostKVCache: only what the probe reads."""

    def __init__(
        self, *, layout="page_first_direct", page_size=64, meta=None, exc=None
    ):
        self.layout = layout
        self.page_size = page_size
        self._meta = meta
        self._exc = exc
        self.probe_calls = 0

    def get_page_buffer_meta(self, probe):
        self.probe_calls += 1
        assert isinstance(probe, torch.Tensor)
        assert probe.numel() == self.page_size
        if self._exc is not None:
            raise self._exc
        return self._meta


def _make_fastfile(*, vector_io_supported=True):
    # Bypass __init__ (filesystem / os.readv setup); the probe only reads
    # _vector_io_supported and the class-level _DIRECT_IO_LAYOUTS.
    ff = HiCacheFastFile.__new__(HiCacheFastFile)
    ff._vector_io_supported = vector_io_supported
    return ff


def test_not_implemented_error_falls_back_to_unsupported():
    ff = _make_fastfile()
    pool = _FakeHostPool(
        exc=NotImplementedError(
            "Mamba storage zero-copy does not carry registered slot side "
            "states; use a whole-page storage backend."
        )
    )
    assert ff._supports_direct_io(pool) is False
    assert pool.probe_calls == 1  # the probe ran and was caught, not skipped


def test_normal_pool_supports_direct_io():
    ff = _make_fastfile()
    # A pool that can zero-copy returns (ptrs, sizes) metadata.
    pool = _FakeHostPool(meta=([1000, 2000], [4096, 4096]))
    assert ff._supports_direct_io(pool) is True


def test_none_meta_is_unsupported():
    ff = _make_fastfile()
    pool = _FakeHostPool(meta=None)
    assert ff._supports_direct_io(pool) is False


def test_no_vector_io_skips_probe():
    ff = _make_fastfile(vector_io_supported=False)
    pool = _FakeHostPool()
    assert ff._supports_direct_io(pool) is False
    assert pool.probe_calls == 0  # short-circuits before touching the pool


def test_unsupported_layout_skips_probe():
    ff = _make_fastfile()
    pool = _FakeHostPool(layout="layer_first")
    assert ff._supports_direct_io(pool) is False
    assert pool.probe_calls == 0


def test_other_exceptions_still_propagate():
    # The fix catches ONLY NotImplementedError; a genuine bug must not be
    # silently swallowed into a fallback.
    ff = _make_fastfile()
    pool = _FakeHostPool(exc=RuntimeError("unexpected pool failure"))
    with pytest.raises(RuntimeError, match="unexpected pool failure"):
        ff._supports_direct_io(pool)


@pytest.mark.parametrize("layout", ["page_first", "page_first_direct"])
def test_both_direct_io_layouts_probe(layout):
    ff = _make_fastfile()
    pool = _FakeHostPool(layout=layout, meta=([1000], [4096]))
    assert ff._supports_direct_io(pool) is True
    assert pool.probe_calls == 1
