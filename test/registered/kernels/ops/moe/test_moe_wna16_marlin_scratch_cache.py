"""Unit and CUDA-guarded tests for stream- & capture-safe Marlin scratch caching."""

import ast
import contextlib
import importlib.util
import sys
import types
from pathlib import Path

import pytest

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")

try:
    import torch

    _HAS_CUDA = torch.cuda.is_available()
except ImportError:
    torch = None
    _HAS_CUDA = False

REPO_ROOT = Path(__file__).resolve().parents[5]
MARLIN_PY = REPO_ROOT / "python/sglang/kernels/ops/moe/moe_wna16_marlin.py"


class _FakeDevice:
    def __init__(self, dev_type="cuda", index=0):
        self.type = dev_type
        self.index = index


class _FakeBuffer:
    _next_id = 1

    def __init__(self, size, *, device, dtype, base_id=None):
        self.size = size
        self.device = device
        self.dtype = dtype
        if base_id is None:
            self.base_id = _FakeBuffer._next_id
            _FakeBuffer._next_id += 1
        else:
            self.base_id = base_id

    def numel(self):
        return self.size

    def __getitem__(self, item):
        assert isinstance(item, slice) and item.start is None
        return _FakeBuffer(
            item.stop, device=self.device, dtype=self.dtype, base_id=self.base_id
        )


def _load_marlin_with_fake_torch():
    state = {
        "cuda_available": True,
        "current_device": 0,
        "stream_id": 1001,
        "capturing_by_dev": {},
        "compiling": False,
        "alloc_calls": 0,
    }

    fake_torch = types.ModuleType("torch")
    fake_torch.float32 = "float32"
    fake_torch.bfloat16 = "bfloat16"
    fake_torch.int32 = "int32"
    fake_torch.Tensor = _FakeBuffer
    fake_torch.device = _FakeDevice
    fake_torch.dtype = str

    def _empty(shape, *, dtype=None, device=None):
        state["alloc_calls"] += 1
        sz = shape if isinstance(shape, int) else shape[0]
        return _FakeBuffer(sz, device=device, dtype=dtype)

    fake_torch.empty = _empty

    @contextlib.contextmanager
    def _dev_ctx(idx):
        prev = state["current_device"]
        state["current_device"] = idx
        try:
            yield
        finally:
            state["current_device"] = prev

    fake_cuda = types.SimpleNamespace(
        is_available=lambda: state["cuda_available"],
        current_device=lambda: state["current_device"],
        device=_dev_ctx,
        current_stream=lambda dev=None: types.SimpleNamespace(
            cuda_stream=state["stream_id"]
        ),
        is_current_stream_capturing=lambda: state["capturing_by_dev"].get(
            state["current_device"], False
        ),
    )
    fake_torch.cuda = fake_cuda
    fake_torch.compiler = types.SimpleNamespace(
        is_compiling=lambda: state["compiling"]
    )

    fake_sglang = types.ModuleType("sglang")
    fake_kernels = types.ModuleType("sglang.kernels")
    fake_arch = types.ModuleType("sglang.kernels.arch")
    fake_arch.current_arch = lambda: types.SimpleNamespace(num_sms=132)
    fake_jit = types.ModuleType("sglang.kernels.jit")
    fake_jit_utils = types.ModuleType("sglang.kernels.jit.utils")
    fake_jit_utils.cache_once = lambda fn: fn
    fake_jit_utils.load_jit = lambda *a, **k: None
    fake_jit_utils.make_cpp_args = lambda *a, **k: ""
    fake_log = types.ModuleType("sglang.kernels.kernel_api_logging")
    fake_log.debug_kernel_api = lambda fn: fn

    keys = (
        "torch",
        "sglang",
        "sglang.kernels",
        "sglang.kernels.arch",
        "sglang.kernels.jit",
        "sglang.kernels.jit.utils",
        "sglang.kernels.kernel_api_logging",
    )
    saved = {k: sys.modules.get(k) for k in keys}
    try:
        sys.modules["torch"] = fake_torch
        sys.modules["sglang"] = fake_sglang
        sys.modules["sglang.kernels"] = fake_kernels
        sys.modules["sglang.kernels.arch"] = fake_arch
        sys.modules["sglang.kernels.jit"] = fake_jit
        sys.modules["sglang.kernels.jit.utils"] = fake_jit_utils
        sys.modules["sglang.kernels.kernel_api_logging"] = fake_log
        spec = importlib.util.spec_from_file_location("_test_marlin_cache", MARLIN_PY)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod, fake_torch, state
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def test_marlin_py_preserves_current_arch_num_sms():
    src = MARLIN_PY.read_text(encoding="utf-8")
    ast.parse(src)
    assert "sms = current_arch().num_sms" in src
    assert "a_tmp = _get_empty(device, a.dtype)" in src
    assert "c_tmp = _get_c_tmp(device, max_c_tmp_size)" in src
    assert "c_tmp = _get_empty(device, torch.float32)" in src


def test_empty_and_c_tmp_cache_reuse_growth_and_device_index():
    mod, ft, state = _load_marlin_with_fake_torch()
    mod._clear_scratch_cache()

    # Implicit cuda device (index=None) resolves via current_device(), not 0.
    state["current_device"] = 1
    e1 = mod._get_empty(_FakeDevice("cuda", None), ft.int32)
    e2 = mod._get_empty(_FakeDevice("cuda", 1), ft.int32)
    e0 = mod._get_empty(_FakeDevice("cuda", 0), ft.int32)
    assert e1 is e2
    assert e1 is not e0
    assert state["alloc_calls"] == 2

    # _or_empty returns caller tensor untouched and reuses cached empty for None.
    existing = _FakeBuffer(16, device=_FakeDevice("cuda", 1), dtype=ft.int32)
    assert mod._or_empty(existing, _FakeDevice("cuda", 1), ft.int32) is existing
    assert mod._or_empty(None, _FakeDevice("cuda", 1), ft.int32) is e1

    # _get_c_tmp allocates on demand, reuses for <= size, and grows for > size.
    c1 = mod._get_c_tmp(_FakeDevice("cuda", 1), 1024)
    c2 = mod._get_c_tmp(_FakeDevice("cuda", 1), 512)
    assert c1.base_id == c2.base_id
    assert c1.size == 1024 and c2.size == 512
    assert state["alloc_calls"] == 3

    c3 = mod._get_c_tmp(_FakeDevice("cuda", 1), 4096)
    assert c3.base_id != c1.base_id and c3.size == 4096
    c4 = mod._get_c_tmp(_FakeDevice("cuda", 1), 2048)
    assert c4.base_id == c3.base_id and c4.size == 2048
    assert state["alloc_calls"] == 4

    # Requests above _MAX_CACHE_C_TMP_SIZE allocate dynamically without caching.
    big = mod._get_c_tmp(_FakeDevice("cuda", 1), mod._MAX_CACHE_C_TMP_SIZE + 1)
    assert big.base_id != c3.base_id
    assert big.size == mod._MAX_CACHE_C_TMP_SIZE + 1

    # Non-positive size returns cached empty float32.
    z = mod._get_c_tmp(_FakeDevice("cuda", 1), 0)
    assert z.size == 0


def test_c_tmp_multi_stream_isolation_and_bounded_cap():
    mod, _, state = _load_marlin_with_fake_torch()
    mod._clear_scratch_cache()
    dev = _FakeDevice("cuda", 0)

    seen_ids = set()
    for s in range(mod._MAX_CACHED_STREAMS_PER_DEVICE):
        state["stream_id"] = 2000 + s
        buf = mod._get_c_tmp(dev, 512)
        seen_ids.add(buf.base_id)
    assert len(seen_ids) == mod._MAX_CACHED_STREAMS_PER_DEVICE
    assert len(mod._C_TMP_CACHE) == mod._MAX_CACHED_STREAMS_PER_DEVICE

    # Exceeding _MAX_CACHED_STREAMS_PER_DEVICE falls back without eviction.
    state["stream_id"] = 9999
    extra1 = mod._get_c_tmp(dev, 512)
    extra2 = mod._get_c_tmp(dev, 512)
    assert extra1.base_id != extra2.base_id
    assert len(mod._C_TMP_CACHE) == mod._MAX_CACHED_STREAMS_PER_DEVICE
    state["stream_id"] = 2000
    assert mod._get_c_tmp(dev, 512).base_id in seen_ids


def test_device_scoped_capture_and_compiler_safety():
    mod, ft, state = _load_marlin_with_fake_torch()
    mod._clear_scratch_cache()
    dev0 = _FakeDevice("cuda", 0)
    dev1 = _FakeDevice("cuda", 1)

    # Multi-GPU capture check: current_device=0 eager, but cuda:1 is capturing.
    state["current_device"] = 0
    state["capturing_by_dev"] = {0: False, 1: True}
    cap_e1 = mod._get_empty(dev1, ft.bfloat16)
    cap_c1 = mod._get_c_tmp(dev1, 256)
    assert len(mod._EMPTY_CACHE) == 0
    assert len(mod._C_TMP_CACHE) == 0
    assert cap_e1.size == 0 and cap_c1.size == 256
    assert state["current_device"] == 0

    # Even with a warm cache, capture bypasses global cache unconditionally
    # so captured graphs never alias eager buffers or UAF on cache clear.
    state["capturing_by_dev"] = {0: False}
    warm_e = mod._get_empty(dev0, ft.bfloat16)
    warm_c = mod._get_c_tmp(dev0, 1024)
    state["capturing_by_dev"] = {0: True}
    cap_e0 = mod._get_empty(dev0, ft.bfloat16)
    cap_c0 = mod._get_c_tmp(dev0, 256)
    assert cap_e0 is not warm_e
    assert cap_c0.base_id != warm_c.base_id

    # torch.compiler.is_compiling() bypasses global caches.
    state["capturing_by_dev"] = {0: False}
    state["compiling"] = True
    comp_c = mod._get_c_tmp(dev0, 256)
    assert comp_c.base_id != warm_c.base_id

    # CPU/non-CUDA tensors bypass global caches.
    state["compiling"] = False
    cpu_c = mod._get_c_tmp(_FakeDevice("cpu", None), 256)
    assert cpu_c.device.type == "cpu"


@pytest.mark.skipif(not _HAS_CUDA, reason="Requires CUDA GPU")
def test_cuda_marlin_scratch_cache_live_streams_and_graph():
    from sglang.kernels.ops.moe.moe_wna16_marlin import (
        _clear_scratch_cache,
        _get_c_tmp,
        _get_empty,
    )

    _clear_scratch_cache()
    try:
        dev = torch.device("cuda:0")
        e1 = _get_empty(dev, torch.int32)
        e2 = _get_empty(dev, torch.int32)
        assert e1 is e2

        s1 = torch.cuda.Stream(device=dev)
        s2 = torch.cuda.Stream(device=dev)
        with torch.cuda.stream(s1):
            b1a = _get_c_tmp(dev, 2048)
            b1b = _get_c_tmp(dev, 1024)
        with torch.cuda.stream(s2):
            b2 = _get_c_tmp(dev, 1024)
        assert b1a.data_ptr() == b1b.data_ptr()
        assert b1a.data_ptr() != b2.data_ptr()

        # Warm cache, capture a CUDAGraph, clear global cache, then replay safely.
        cap_stream = torch.cuda.Stream(device=dev)
        with torch.cuda.stream(cap_stream):
            warm = _get_c_tmp(dev, 1024)
            warm_ptr = warm.data_ptr()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=cap_stream):
            cap_buf = _get_c_tmp(dev, 1024)
            cap_buf.fill_(3.0)
        assert cap_buf.data_ptr() != warm_ptr
        _clear_scratch_cache()
        graph.replay()
        torch.cuda.synchronize()
        assert float(cap_buf[0].item()) == 3.0
    finally:
        _clear_scratch_cache()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
