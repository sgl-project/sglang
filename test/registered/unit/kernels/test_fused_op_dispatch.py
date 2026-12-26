"""Dispatch-contract tests for the unified ``BaseFusedOp`` (RFC #29630, #26426).

``BaseFusedOp`` replaced ``MultiPlatformOp`` as the single operator
abstraction; these tests pin down the parts of that contract that a refactor
could silently break:

- the priority ladder: explicit ``backend=`` > global forced backend > OOT
  platform override > declared optimized kernel backends > platform-specific
  forward > native fallback;
- the standard ``nn.Module`` behavior (hooks, traversal);
- static-dispatch caching and per-call ``backend_eligible`` gating;
- the torch.compile enter/leave protocol (idempotency, TopK / FusedMoE
  special paths);
- the deprecated ``MultiPlatformOp`` alias and its OOT plugin surface.

Platform detection is mocked, so everything here runs on a CPU-only box.
"""

import pytest
import torch
from torch import nn

import sglang.kernels.fused_op as fo
from sglang.kernels.fused_op import BaseFusedOp
from sglang.kernels.spec import CapabilityRequirement as Cap
from sglang.kernels.spec import KernelBackend, PlatformInfo
from sglang.test.ci.ci_register import register_cpu_ci


@pytest.fixture(autouse=True)
def _reset_global_state():
    saved_oot = {k: dict(v) for k, v in BaseFusedOp._oot_forward_registry.items()}
    saved_compile = {
        k: dict(v) for k, v in BaseFusedOp._oot_compile_forward_registry.items()
    }
    yield
    fo.set_fused_op_backend(None)
    fo.disable_fused_op_trace()
    fo.clear_fused_op_trace()
    BaseFusedOp._oot_forward_registry.clear()
    BaseFusedOp._oot_forward_registry.update(saved_oot)
    BaseFusedOp._oot_compile_forward_registry.clear()
    BaseFusedOp._oot_compile_forward_registry.update(saved_compile)


register_cpu_ci(est_time=17, suite="base-a-test-cpu")

_CUDA = PlatformInfo(device_type="cuda", cuda_arch_major=9, cuda_arch_minor=0)
_HIP = PlatformInfo(device_type="hip")
_CPU = PlatformInfo()


def _mock_platform(monkeypatch, *, key="", info=_CPU, oot_key=None):
    monkeypatch.setattr(fo, "_platform_key", lambda: key)
    monkeypatch.setattr(fo, "_platform", lambda: info)
    monkeypatch.setattr(fo, "_oot_dispatch_key", lambda: oot_key)


@pytest.fixture
def _compiler_state(monkeypatch, tmp_path):
    monkeypatch.setenv("TORCHINDUCTOR_CACHE_DIR", str(tmp_path))
    torch._dynamo.reset()
    yield
    torch._dynamo.reset()


class _OotTensorOp(BaseFusedOp):
    """Return different tensor values to identify the selected implementation.

    Plugin functions are defined outside this class, so the tests also check
    that dispatch and compilation work without platform-specific methods.
    """

    op = "test.oot_tensor"

    def __init__(self):
        super().__init__()
        self.offset = 1

    def forward_native(self, x, *, scale=1):
        return x * scale - self.offset


class _KeepOotDispatch(_OotTensorOp):
    def _torch_compile_forward(self, num_tokens):
        return None


def forward_myplat(self, x, *, scale=1):
    return x * scale + self.offset


def forward_myplat_compile(self, x, *, scale=1):
    return x * scale + 2 * self.offset


def forward_myplat_graph_break(self, x, *, scale=1):
    y = x * scale
    torch._dynamo.graph_break()
    return y + 2 * self.offset


class _OotModel(nn.Module):
    def __init__(self, op):
        super().__init__()
        self.op = op

    def forward(self, x):
        return self.op(x, scale=2) * 3


class _AllPlatformsOp(BaseFusedOp):
    """Marks which path ran by returning its name."""

    op = "test.all_platforms"

    def forward_native(self, x):
        return "native"

    def forward_cuda(self, x):
        return "cuda"

    def forward_hip(self, x):
        return "hip"

    def forward_npu(self, x):
        return "npu"

    def forward_xpu(self, x):
        return "xpu"

    def forward_musa(self, x):
        return "musa"

    def forward_mlu(self, x):
        return "mlu"

    def forward_cpu(self, x):
        return "cpu"


class _CudaOnlyPlatformOp(BaseFusedOp):
    op = "test.cuda_only_platform"

    def forward_native(self, x):
        return "native"

    def forward_cuda(self, x):
        return "cuda"


class _BackendAndPlatformOp(BaseFusedOp):
    """Declared JIT backend + a CUDA platform forward."""

    op = "test.backend_and_platform"
    priority = (KernelBackend.JIT, KernelBackend.TORCH)
    capabilities = {KernelBackend.JIT: frozenset({Cap.CUDA})}

    def forward_native(self, x):
        return "native"

    def forward_jit(self, x):
        return "jit"

    def forward_cuda(self, x):
        return "cuda"


class _UndeclaredBackendOp(BaseFusedOp):
    """Overrides forward_aiter but does not declare it in ``capabilities``."""

    op = "test.undeclared_backend"

    def forward_native(self, x):
        return "native"

    def forward_aiter(self, x):
        return "aiter"


# --- nn.Module contract -------------------------------------------------------


# --- platform dispatch + native fallback ---------------------------------------


@pytest.mark.parametrize(
    "key, expect",
    [
        ("cuda", "cuda"),
        ("hip", "hip"),
        ("npu", "npu"),
        ("xpu", "xpu"),
        ("musa", "musa"),
        ("mlu", "mlu"),
        ("cpu", "cpu"),
        ("", "native"),
    ],
)
def test_platform_forward_dispatch(monkeypatch, key, expect):
    _mock_platform(monkeypatch, key=key)
    assert _AllPlatformsOp()(torch.zeros(1)) == expect


# --- optimized-backend selection ------------------------------------------------


def test_declared_backend_beats_platform_forward(monkeypatch):
    _mock_platform(monkeypatch, key="cuda", info=_CUDA)
    assert _BackendAndPlatformOp()(torch.zeros(1)) == "jit"


def test_capability_filters_backend_to_platform_forward(monkeypatch):
    # JIT is declared CUDA-only; on HIP the platform chain (-> forward_cuda) runs.
    _mock_platform(monkeypatch, key="hip", info=_HIP)
    assert _BackendAndPlatformOp()(torch.zeros(1)) == "cuda"


def test_undeclared_backend_not_auto_selected(monkeypatch):
    _mock_platform(monkeypatch, key="", info=_CPU)
    op = _UndeclaredBackendOp()
    assert op(torch.zeros(1)) == "native"
    # ... but stays reachable by explicit request.
    assert op(torch.zeros(1), backend=KernelBackend.AITER) == "aiter"


def test_priority_order_decides_between_backends(monkeypatch):
    class _TwoBackends(BaseFusedOp):
        op = "test.two_backends"
        priority = (KernelBackend.TRITON, KernelBackend.JIT, KernelBackend.TORCH)
        capabilities = {
            KernelBackend.TRITON: frozenset(),
            KernelBackend.JIT: frozenset(),
        }

        def forward_native(self, x):
            return "native"

        def forward_triton(self, x):
            return "triton"

        def forward_jit(self, x):
            return "jit"

    class _Flipped(_TwoBackends):
        priority = (KernelBackend.JIT, KernelBackend.TRITON, KernelBackend.TORCH)

    _mock_platform(monkeypatch, key="cuda", info=_CUDA)
    assert _TwoBackends()(torch.zeros(1)) == "triton"
    assert _Flipped()(torch.zeros(1)) == "jit"


def test_explicit_backend_beats_forced_global(monkeypatch):
    _mock_platform(monkeypatch, key="cuda", info=_CUDA)
    op = _BackendAndPlatformOp()
    fo.set_fused_op_backend(KernelBackend.TORCH)
    assert op(torch.zeros(1)) == "native"  # forced global
    assert op(torch.zeros(1), backend=KernelBackend.JIT) == "jit"  # explicit wins


def test_forced_global_falls_back_when_unimplemented(monkeypatch):
    # The global debug switch must not take down ops that lack the forced
    # backend (e.g. forcing "torch" on a device-only op like the DSA indexer,
    # whose forward_native raises NotImplementedError).
    _mock_platform(monkeypatch, key="cuda", info=_CUDA)

    class _DeviceOnly(BaseFusedOp):
        op = "test.device_only"

        def forward_native(self, x):
            raise NotImplementedError

        def forward_cuda(self, x):
            return "cuda"

    op = _DeviceOnly()
    fo.set_fused_op_backend(KernelBackend.TORCH)
    assert op(torch.zeros(1)) == "cuda"  # fell back to normal dispatch
    fo.set_fused_op_backend(KernelBackend.JIT)
    assert op(torch.zeros(1)) == "cuda"  # no jit backend -> fall back too
    # Explicit per-call selection stays strict.
    fo.set_fused_op_backend(None)
    with pytest.raises(NotImplementedError):
        op(torch.zeros(1), backend=KernelBackend.JIT)


def test_forced_global_beats_platform_and_oot(monkeypatch):
    _mock_platform(monkeypatch, key="", oot_key="myplat")
    BaseFusedOp.register_oot_forward(
        _CudaOnlyPlatformOp, lambda self, x: "oot", "myplat"
    )
    op = _CudaOnlyPlatformOp()
    fo.set_fused_op_backend(KernelBackend.TORCH)
    assert op(torch.zeros(1)) == "native"
    fo.set_fused_op_backend(None)
    assert op(torch.zeros(1)) == "oot"


# --- OOT platform overrides ----------------------------------------------------


def test_oot_registered_forward_wins_over_method(monkeypatch):
    class _OotOp(BaseFusedOp):
        op = "test.oot"

        def forward_native(self, x):
            return "native"

        def forward_myplat(self, x):
            return "method"

    _mock_platform(monkeypatch, oot_key="myplat")
    assert _OotOp()(torch.zeros(1)) == "method"  # forward_<key> lookup

    BaseFusedOp.register_oot_forward(_OotOp, lambda self, x: "registered", "myplat")
    assert _OotOp()(torch.zeros(1)) == "registered"  # registry beats method


def test_oot_registration_is_exact_type(monkeypatch):
    _mock_platform(monkeypatch, oot_key="myplat")
    BaseFusedOp.register_oot_forward(
        _CudaOnlyPlatformOp, lambda self, x: "oot", "myplat"
    )

    class _Sub(_CudaOnlyPlatformOp):
        pass

    assert _CudaOnlyPlatformOp()(torch.zeros(1)) == "oot"
    # Subclasses do not inherit the registered forward (pre-existing
    # MultiPlatformOp semantics: lookup is by exact type).
    assert _Sub()(torch.zeros(1)) == "native"


def test_oot_registered_bound_method_receives_op_instance(monkeypatch, _compiler_state):
    """A shared bound method uses the op's state in eager and compile modes."""
    _mock_platform(monkeypatch, oot_key="myplat")
    donor = _OotTensorOp()
    donor.offset = 9
    BaseFusedOp.register_oot_forward(_OotTensorOp, donor.forward_native, "myplat")
    BaseFusedOp.register_oot_compile_forward(
        _OotTensorOp, donor.forward_native, "myplat"
    )
    op = _OotTensorOp()
    op.offset = 3
    x = torch.tensor([1.0, 2.0])
    torch.testing.assert_close(op(x), x - 3)
    op.enter_torch_compile(num_tokens=1)
    try:
        compiled = torch.compile(_OotModel(op).forward, backend="eager", fullgraph=True)
        torch.testing.assert_close(compiled(x), (x * 2 - 3) * 3)
    finally:
        op.leave_torch_compile()
    torch.testing.assert_close(op(x), x - 3)


# --- dispatch caching + per-call gates ------------------------------------------


def test_backend_eligible_override_gates_per_call(monkeypatch):
    class _Gated(BaseFusedOp):
        op = "test.gated"
        priority = (KernelBackend.JIT, KernelBackend.TORCH)
        capabilities = {KernelBackend.JIT: frozenset()}

        def forward_native(self, x):
            return "native"

        def forward_jit(self, x):
            return "jit"

        def backend_eligible(self, backend, *args, **kwargs):
            if not super().backend_eligible(backend, *args, **kwargs):
                return False
            if backend is KernelBackend.JIT:
                return args[0].shape[-1] % 2 == 0
            return True

    _mock_platform(monkeypatch, key="", info=_CPU)
    op = _Gated()
    assert op(torch.zeros(4)) == "jit"
    assert op(torch.zeros(3)) == "native"  # same instance, per-call bounce
    assert op(torch.zeros(8)) == "jit"


def _selected_and_ran(op, x):
    selected = op.selected_backend(x)
    ran = op(x)
    assert selected == next((b for b in KernelBackend if b.value == ran), None)
    return selected


class _GatedBackendAndPlatformOp(_BackendAndPlatformOp):
    def backend_eligible(self, backend, *args, **kwargs):
        if not super().backend_eligible(backend, *args, **kwargs):
            return False
        return backend is not KernelBackend.JIT or args[0].shape[-1] % 2 == 0


@pytest.mark.parametrize("op_cls", [_BackendAndPlatformOp, _GatedBackendAndPlatformOp])
@pytest.mark.parametrize(
    "key, info, oot_key",
    [
        ("cuda", _CUDA, None),
        ("hip", _HIP, None),
        ("", _CPU, None),
        ("", _CUDA, "myplat"),
    ],
)
def test_selected_backend_is_the_backend_forward_runs(
    monkeypatch, op_cls, key, info, oot_key
):
    _mock_platform(monkeypatch, key=key, info=info, oot_key=oot_key)
    BaseFusedOp.register_oot_forward(op_cls, lambda self, x: "oot", "myplat")
    op = op_cls()
    for compile_mode in (False, True, False):
        if compile_mode:
            op.enter_torch_compile(num_tokens=1)
        else:
            op.leave_torch_compile()
        selected = [_selected_and_ran(op, torch.zeros(n)) for n in (4, 3)]
        if compile_mode or oot_key is not None or key != "cuda":
            assert selected == [None, None]
        elif op_cls is _GatedBackendAndPlatformOp:
            assert selected == [KernelBackend.JIT, None]
        else:
            assert selected == [KernelBackend.JIT, KernelBackend.JIT]


def test_gated_dispatch_runs_the_first_eligible_backend(monkeypatch):
    class _TwoGated(BaseFusedOp):
        op = "test.two_gated"
        priority = (KernelBackend.TRITON, KernelBackend.JIT, KernelBackend.TORCH)
        capabilities = {
            KernelBackend.TRITON: frozenset(),
            KernelBackend.JIT: frozenset(),
        }

        def forward_native(self, x):
            return "native"

        def forward_triton(self, x):
            return "triton"

        def forward_jit(self, x):
            return "jit"

        def backend_eligible(self, backend, *args, **kwargs):
            if not super().backend_eligible(backend, *args, **kwargs):
                return False
            return backend is not KernelBackend.TRITON or args[0].shape[-1] % 2 == 0

    _mock_platform(monkeypatch, key="", info=_CPU)
    op = _TwoGated()
    selected = [_selected_and_ran(op, torch.zeros(n)) for n in (4, 3)]
    assert selected == [KernelBackend.TRITON, KernelBackend.JIT]


@pytest.mark.parametrize("gated", [False, True])
def test_backend_dropped_from_auto_backend_methods_is_never_selected(
    monkeypatch, gated
):
    class _DropsTriton(BaseFusedOp):
        op = "test.drops_triton"
        priority = (KernelBackend.TRITON, KernelBackend.JIT, KernelBackend.TORCH)
        capabilities = {
            KernelBackend.TRITON: frozenset(),
            KernelBackend.JIT: frozenset(),
        }

        def forward_native(self, x):
            return "native"

        def forward_triton(self, x):
            return "triton"

        def forward_jit(self, x):
            return "jit"

        def _auto_backend_methods(self):
            return tuple(
                c
                for c in super()._auto_backend_methods()
                if c[0] is not KernelBackend.TRITON
            )

    class _GatedDropsTriton(_DropsTriton):
        def backend_eligible(self, backend, *args, **kwargs):
            return super().backend_eligible(backend, *args, **kwargs)

    _mock_platform(monkeypatch, key="", info=_CPU)
    op = _GatedDropsTriton() if gated else _DropsTriton()
    assert op._auto_backend_candidates() == (KernelBackend.JIT,)
    assert op.auto_selected_backend() is KernelBackend.JIT
    assert _selected_and_ran(op, torch.zeros(4)) is KernelBackend.JIT


def test_torch_compile_in_priority_runs_forward_torch_compile(monkeypatch):
    class _CompileFirst(BaseFusedOp):
        op = "test.compile_first"
        priority = (KernelBackend.TORCH_COMPILE, KernelBackend.TORCH)

        def forward_native(self, x):
            return "native"

        def forward_torch_compile(self, x):
            return "torch_compile"

    _mock_platform(monkeypatch, key="", info=_CPU)
    op = _CompileFirst()
    assert _selected_and_ran(op, torch.zeros(4)) is KernelBackend.TORCH_COMPILE


def test_selected_backend_names_a_backend_pinned_in_init(monkeypatch):
    class _Pinned(_UndeclaredBackendOp):
        def __init__(self, pin):
            super().__init__()
            self._forward_method = pin(self)

        def _wrapper(self, x):
            return "wrapper"

    _mock_platform(monkeypatch, key="hip", info=_HIP)
    op = _Pinned(lambda op: op.forward_aiter)
    assert _selected_and_ran(op, torch.zeros(1)) is KernelBackend.AITER
    op.enter_torch_compile(num_tokens=1)
    assert _selected_and_ran(op, torch.zeros(1)) is None
    op.leave_torch_compile()
    assert _selected_and_ran(op, torch.zeros(1)) is KernelBackend.AITER
    assert _selected_and_ran(_Pinned(lambda op: op._wrapper), torch.zeros(1)) is None


# --- torch.compile protocol -----------------------------------------------------


@pytest.mark.parametrize("op_cls", [_OotTensorOp, _KeepOotDispatch])
@pytest.mark.parametrize("warmed", [False, True])
def test_oot_compile_registration_roundtrip(monkeypatch, op_cls, warmed):
    """A registered compile function wins over the subclass selection method.

    Leaving compile mode restores the previous eager function, including an
    instance whose eager function had not yet been selected.
    """
    _mock_platform(monkeypatch, oot_key="myplat")
    BaseFusedOp.register_oot_forward(op_cls, forward_myplat, "myplat")
    BaseFusedOp.register_oot_compile_forward(op_cls, forward_myplat_compile, "myplat")
    op = op_cls()
    x = torch.tensor([1.0, 2.0, 3.0])
    if warmed:
        torch.testing.assert_close(op(x), x + 1)
    for _ in range(2):
        original = op._forward_method
        op.enter_torch_compile(num_tokens=1)
        assert op.is_torch_compile
        torch.testing.assert_close(op(x, scale=2), x * 2 + 2)
        op.enter_torch_compile(num_tokens=16)
        torch.testing.assert_close(op(x, scale=2), x * 2 + 2)
        op.leave_torch_compile()
        assert not op.is_torch_compile
        assert op._forward_method is original
        op.leave_torch_compile()
        torch.testing.assert_close(op(x), x + 1)


def test_oot_compile_registration_requires_active_key(monkeypatch):
    _mock_platform(monkeypatch, oot_key="other")
    BaseFusedOp.register_oot_compile_forward(
        _OotTensorOp, forward_myplat_compile, "myplat"
    )
    op = _OotTensorOp()
    x = torch.tensor([1.0, 2.0])
    op.enter_torch_compile(num_tokens=1)
    torch.testing.assert_close(op(x), x - 1)
    op.leave_torch_compile()
    torch.testing.assert_close(op(x), x - 1)


@pytest.mark.parametrize("warmed", [False, True])
def test_oot_eager_registration_preserves_compile_fallback(monkeypatch, warmed):
    _mock_platform(monkeypatch, oot_key="myplat")
    BaseFusedOp.register_oot_forward(_OotTensorOp, forward_myplat, "myplat")
    op = _OotTensorOp()
    x = torch.tensor([1.0, 2.0])
    if warmed:
        torch.testing.assert_close(op(x), x + 1)
    op.enter_torch_compile(num_tokens=1)
    torch.testing.assert_close(op(x), x - 1)
    op.leave_torch_compile()
    torch.testing.assert_close(op(x), x + 1)


# --- tracing --------------------------------------------------------------------


# --- deprecated MultiPlatformOp alias --------------------------------------------


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__]))
