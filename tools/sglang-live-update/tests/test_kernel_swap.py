from importlib.util import module_from_spec, spec_from_file_location

import pytest
from sglang_live_update import swap
from sglang_live_update.kernels import TritonKernelAdapter

PATH = "kernels/ops/example.py"
SOURCE = """\
import triton

@triton.jit
def add(x):
    return x + 1

@triton.jit
def other(x):
    return x * 2
"""
EDIT = SOURCE.replace("x + 1", "x + 2")


@pytest.fixture(params=[SOURCE])
def module(tmp_path, monkeypatch, request):
    runtime = pytest.importorskip("triton.runtime.jit")
    monkeypatch.setattr(runtime, "_triton_jit_function_registry", {})
    path = tmp_path / "example.py"
    path.write_text(request.param)
    spec = spec_from_file_location("example", path)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_jit_round_trip_without_compiling(module):
    assert TritonKernelAdapter().owns(PATH)
    jit = module.add
    other = module.other.device_caches
    baseline = jit.device_caches
    baseline[0] = object()
    key = jit.cache_key
    original = jit.fn.__code__
    entries = swap.apply_files([PATH], {PATH: SOURCE}, {PATH: EDIT}, {PATH: module}.get)
    assert module.add is jit and jit.fn(2) == 4
    assert "x + 2" in jit.src and jit.cache_key != key
    assert not jit.device_caches and jit.device_caches is not baseline
    assert jit.device_caches.default_factory == baseline.default_factory
    assert module.other.device_caches is other
    candidate = jit.device_caches
    candidate[0] = object()
    inverse = swap.revert(entries)
    assert jit.device_caches is baseline and baseline[0] is not candidate[0]
    assert jit.fn.__code__ is original and jit.fn(2) == 3
    assert "x + 1" in jit.src and jit.cache_key == key
    swap.revert(inverse)
    assert jit.device_caches is candidate and jit.fn(2) == 4


def test_reject_signature_change_and_source_drift(module):
    cache = module.add.device_caches
    with pytest.raises(swap.Refused):
        swap.apply_files(
            [PATH],
            {PATH: SOURCE},
            {PATH: EDIT.replace("add(x)", "add(x, y)")},
            {PATH: module}.get,
        )
    assert module.add.device_caches is cache and module.add.fn(2) == 3
    module.add._unsafe_update_src("def add(x):\n    return x - 1\n")
    with pytest.raises(swap.Refused, match="source drift"):
        swap.apply_files([PATH], {PATH: SOURCE}, {PATH: EDIT}, {PATH: module}.get)
    assert module.add.device_caches is cache and module.add.fn(2) == 3


CALLER = (
    SOURCE
    + """
@triton.jit
def caller(x):
    return add(x)
"""
)


@pytest.mark.parametrize("module", [CALLER], indirect=True)
def test_reject_inlined_helper(module):
    key = module.caller.cache_key
    with pytest.raises(swap.Refused, match="referenced by caller"):
        swap.apply_files(
            [PATH],
            {PATH: CALLER},
            {PATH: CALLER.replace("x + 1", "x + 2")},
            {PATH: module}.get,
        )
    assert module.caller.cache_key == key and module.add.fn(2) == 3


_GPU_KERNEL = """\
import triton
import triton.language as tl

@triton.jit
def write_value(dst):
    tl.store(dst, 41)
"""


@pytest.mark.parametrize("module", [_GPU_KERNEL], indirect=True)
def test_recompile_and_restore_on_gpu(module):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("requires a CUDA device")
    dst = torch.zeros(1, device="cuda", dtype=torch.int32)

    def run():
        module.write_value[(1,)](dst)
        return dst.item()

    assert run() == 41
    entries = swap.apply_files(
        [PATH],
        {PATH: _GPU_KERNEL},
        {PATH: _GPU_KERNEL.replace("41", "42")},
        {PATH: module}.get,
    )
    try:
        assert run() == 42
    finally:
        swap.revert(entries)
    assert run() == 41
