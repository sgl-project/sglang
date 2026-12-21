import sys
import types
from contextlib import nullcontext

import pytest
import torch

from sglang.srt.batch_invariant_ops import batch_invariant_ops as ops
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


@pytest.fixture
def native_bmm(monkeypatch):
    was_enabled = ops.is_batch_invariant_mode_enabled()
    had_bmm = ops._original_torch_bmm is not None
    ops.disable_batch_invariant_mode()
    original = torch.bmm
    try:
        with monkeypatch.context() as patch:
            # Exercise real dispatcher registration with CPU-only replacements.
            patch.setattr(ops, "get_dispatch_device_backend", lambda: "CPU")
            patch.setattr(ops, "_is_npu", False)
            patch.setattr(ops, "mm_batch_invariant", lambda a, b: a + b)
            patch.setattr(ops, "bmm_batch_invariant", lambda a, b, *, out=None: a + b)
            patch.setattr(torch, "bmm", original)
            try:
                yield original
            finally:
                ops.disable_batch_invariant_mode()
    finally:
        if was_enabled:
            ops.enable_batch_invariant_mode(enable_bmm=had_bmm)


def _assert_mode(enabled, enable_bmm, native_bmm):
    assert ops.is_batch_invariant_mode_enabled() is enabled
    assert torch.bmm is (ops.bmm_batch_invariant if enable_bmm else native_bmm)
    a = torch.tensor([[2.0]], device="cpu")
    b = torch.tensor([[3.0]], device="cpu")
    assert torch.mm(a, b).item() == (5.0 if enabled else 6.0)
    for bmm in (torch.bmm, torch.ops.aten.bmm.default):
        assert bmm(a.unsqueeze(0), b.unsqueeze(0)).item() == (
            5.0 if enable_bmm else 6.0
        )


@pytest.mark.parametrize("initial_bmm", [None, False, True])
@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("raises", [False, True])
def test_scope_restores_dispatch(native_bmm, initial_bmm, enabled, raises):
    was_enabled = initial_bmm is not None
    if was_enabled:
        ops.enable_batch_invariant_mode(enable_bmm=initial_bmm)
    for _ in range(2):
        with (
            pytest.raises(RuntimeError, match="scope failed")
            if raises
            else nullcontext()
        ):
            with ops.set_batch_invariant_mode(enabled):
                _assert_mode(
                    enabled,
                    enabled and (initial_bmm if was_enabled else True),
                    native_bmm,
                )
                if raises:
                    raise RuntimeError("scope failed")
        _assert_mode(was_enabled, bool(initial_bmm), native_bmm)


@pytest.mark.parametrize("enable_bmm", [False, True])
@pytest.mark.parametrize("inner_enabled", [False, True])
@pytest.mark.parametrize("raises", [False, True])
def test_nested_scope_preserves_outer_dispatch(
    native_bmm, enable_bmm, inner_enabled, raises
):
    ops.enable_batch_invariant_mode(enable_bmm=enable_bmm)
    with ops.set_batch_invariant_mode():
        with (
            pytest.raises(RuntimeError, match="scope failed")
            if raises
            else nullcontext()
        ):
            with ops.set_batch_invariant_mode(inner_enabled):
                _assert_mode(inner_enabled, inner_enabled and enable_bmm, native_bmm)
                if raises:
                    raise RuntimeError("scope failed")
        _assert_mode(True, enable_bmm, native_bmm)
    _assert_mode(True, enable_bmm, native_bmm)


@pytest.fixture
def fake_npu_ops(monkeypatch):
    was_enabled = ops.is_batch_invariant_mode_enabled()
    had_bmm = ops._original_torch_bmm is not None
    ops.disable_batch_invariant_mode()

    orig_ops_fia = object()
    orig_ext_fia = object()
    orig_ext_ws = object()
    orig_ext_norm = object()

    fake_ops_npu = types.SimpleNamespace(
        npu_fused_infer_attention_score=orig_ops_fia,
    )
    fake_torch_npu = types.SimpleNamespace(
        npu_fused_infer_attention_score=orig_ext_fia,
        _npu_fused_infer_attention_score_get_max_workspace=orig_ext_ws,
        npu_add_rms_norm=orig_ext_norm,
    )

    fake_npu_mod = types.ModuleType(
        "sglang.srt.hardware_backend.npu.batch_invariant_ops.npu_batch_invariant_ops"
    )
    fake_npu_mod.npu_mm_batch_invariant = lambda a, b: a + b
    fake_npu_mod.npu_matmul_batch_invariant = lambda a, b: a + b
    fake_npu_mod.npu_mean_batch_invariant = (
        lambda a, dim, keepdim=False, *, dtype=None: a
    )
    fake_npu_mod.npu_log_softmax_batch_invariant = lambda a, dim, half_to_float: a
    fake_npu_mod.npu_fused_infer_attention_score_batch_invariant = object()
    fake_npu_mod.npu_fia_batch_invariant_get_max_workspace = object()
    fake_npu_mod.npu_add_rms_norm_batch_invariant = object()

    try:
        with monkeypatch.context() as patch:
            patch.setattr(ops, "get_dispatch_device_backend", lambda: "CPU")
            patch.setattr(ops, "_is_npu", True)
            patch.setattr(ops, "torch_npu", fake_torch_npu, raising=False)
            patch.setitem(vars(torch.ops), "npu", fake_ops_npu)
            patch.setitem(sys.modules, fake_npu_mod.__name__, fake_npu_mod)
            try:
                yield types.SimpleNamespace(
                    ops_npu=fake_ops_npu,
                    torch_npu=fake_torch_npu,
                    patched=fake_npu_mod,
                    originals=(orig_ops_fia, orig_ext_fia, orig_ext_ws, orig_ext_norm),
                )
            finally:
                ops.disable_batch_invariant_mode()
    finally:
        if was_enabled:
            ops.enable_batch_invariant_mode(enable_bmm=had_bmm)


def _assert_npu_mode(enabled, env):
    assert ops.is_batch_invariant_mode_enabled() is enabled
    a = torch.tensor([[2.0]], device="cpu")
    b = torch.tensor([[3.0]], device="cpu")
    assert torch.mm(a, b).item() == (5.0 if enabled else 6.0)
    expected = (
        (
            env.patched.npu_fused_infer_attention_score_batch_invariant,
            env.patched.npu_fused_infer_attention_score_batch_invariant,
            env.patched.npu_fia_batch_invariant_get_max_workspace,
            env.patched.npu_add_rms_norm_batch_invariant,
        )
        if enabled
        else env.originals
    )
    actual = (
        env.ops_npu.npu_fused_infer_attention_score,
        env.torch_npu.npu_fused_infer_attention_score,
        env.torch_npu._npu_fused_infer_attention_score_get_max_workspace,
        env.torch_npu.npu_add_rms_norm,
    )
    assert actual == expected


@pytest.mark.parametrize("initial_enabled", [False, True])
@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("raises", [False, True])
def test_npu_scope_restores_patched_bindings(
    fake_npu_ops, initial_enabled, enabled, raises
):
    if initial_enabled:
        ops.enable_batch_invariant_mode()
    for _ in range(2):
        with (
            pytest.raises(RuntimeError, match="scope failed")
            if raises
            else nullcontext()
        ):
            with ops.set_batch_invariant_mode(enabled):
                _assert_npu_mode(enabled, fake_npu_ops)
                if raises:
                    raise RuntimeError("scope failed")
        _assert_npu_mode(initial_enabled, fake_npu_ops)
    ops.disable_batch_invariant_mode()
    _assert_npu_mode(False, fake_npu_ops)


def test_npu_disable_preserves_custom_and_missing_bindings(fake_npu_ops):
    custom_norm = object()
    fake_npu_ops.torch_npu.npu_add_rms_norm = custom_norm
    fake_npu_ops.torch_npu.npu_fused_infer_attention_score = None
    delattr(
        fake_npu_ops.torch_npu,
        "_npu_fused_infer_attention_score_get_max_workspace",
    )

    ops.enable_batch_invariant_mode()
    assert (
        fake_npu_ops.torch_npu.npu_add_rms_norm
        is fake_npu_ops.patched.npu_add_rms_norm_batch_invariant
    )
    assert (
        fake_npu_ops.torch_npu.npu_fused_infer_attention_score
        is fake_npu_ops.patched.npu_fused_infer_attention_score_batch_invariant
    )
    assert (
        fake_npu_ops.torch_npu._npu_fused_infer_attention_score_get_max_workspace
        is fake_npu_ops.patched.npu_fia_batch_invariant_get_max_workspace
    )

    ops.disable_batch_invariant_mode()
    assert fake_npu_ops.torch_npu.npu_add_rms_norm is custom_norm
    assert fake_npu_ops.torch_npu.npu_fused_infer_attention_score is None
    assert not hasattr(
        fake_npu_ops.torch_npu,
        "_npu_fused_infer_attention_score_get_max_workspace",
    )


def test_npu_enable_failure_rolls_back_partial_patches(fake_npu_ops, monkeypatch):
    class _FailingTorchNpu:
        def __init__(self, orig_fia, orig_ws, orig_norm):
            super().__setattr__("npu_fused_infer_attention_score", orig_fia)
            super().__setattr__(
                "_npu_fused_infer_attention_score_get_max_workspace", orig_ws
            )
            super().__setattr__("npu_add_rms_norm", orig_norm)

        def __setattr__(self, name, value):
            if name == "_npu_fused_infer_attention_score_get_max_workspace":
                raise RuntimeError("cannot patch workspace op")
            super().__setattr__(name, value)

    orig_ops_fia, orig_ext_fia, orig_ext_ws, orig_ext_norm = fake_npu_ops.originals
    failing_torch_npu = _FailingTorchNpu(orig_ext_fia, orig_ext_ws, orig_ext_norm)
    monkeypatch.setattr(ops, "torch_npu", failing_torch_npu, raising=False)

    with pytest.raises(RuntimeError, match="cannot patch workspace op"):
        ops.enable_batch_invariant_mode()

    assert not ops.is_batch_invariant_mode_enabled()
    assert ops._original_npu_ops == []
    a = torch.tensor([[2.0]], device="cpu")
    b = torch.tensor([[3.0]], device="cpu")
    assert torch.mm(a, b).item() == 6.0
    assert fake_npu_ops.ops_npu.npu_fused_infer_attention_score is orig_ops_fia
    assert failing_torch_npu.npu_fused_infer_attention_score is orig_ext_fia
    assert (
        failing_torch_npu._npu_fused_infer_attention_score_get_max_workspace
        is orig_ext_ws
    )
    assert failing_torch_npu.npu_add_rms_norm is orig_ext_norm


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
