# SPDX-License-Identifier: Apache-2.0
"""Tests for Ascend NPU bit-exact Wan2.2 fused_temb_table_slices Triton kernel."""

from __future__ import annotations

import types
from unittest import mock

import pytest
import torch

from sglang.kernels.ops.diffusion import (
    can_use_wan_temb_table_slices_npu,
    fused_temb_table_slices,
    fused_temb_table_slices_npu,
    try_fused_temb_table_slices_npu,
)
from sglang.kernels.ops.diffusion.modulate import (
    wan_temb_table_slices_npu_triton as npu_mod,
)

try:
    import torch_npu
except ImportError:
    torch_npu = None


def _has_npu() -> bool:
    return torch_npu is not None and hasattr(torch, "npu") and torch.npu.is_available()


def _eager_ref(table: torch.Tensor, temb: torch.Tensor) -> tuple[torch.Tensor, ...]:
    parts = (table.unsqueeze(0) + temb.float()).chunk(6, dim=2)
    return tuple(part.squeeze(2) for part in parts)


def test_cpu_rejection_and_registry_capability():
    table = torch.randn(1, 6, 128, dtype=torch.float32)
    temb = torch.randn(1, 8, 6, 128, dtype=torch.bfloat16)
    assert not can_use_wan_temb_table_slices_npu(table, temb)
    assert try_fused_temb_table_slices_npu(table, temb) is None
    with pytest.raises(RuntimeError):
        fused_temb_table_slices_npu(table, temb)

    from sglang.kernels.registry import registry
    from sglang.kernels.spec import CapabilityRequirement, KernelBackend

    spec = registry.get_backend("diffusion.temb_table_slices", KernelBackend.TRITON)
    assert spec is not None
    assert CapabilityRequirement.NPU in spec.capabilities
    assert CapabilityRequirement.CUDA in spec.capabilities


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
@pytest.mark.parametrize("temb_dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("table_dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(
    "batch,seq_len,hidden",
    [
        (1, 1, 64),
        (1, 31, 1536),
        (2, 65, 3072),
        (1, 129, 5120),
        (1, 77, 130),
    ],
)
def test_bitexact_parity_across_shapes_and_dtypes(
    batch: int,
    seq_len: int,
    hidden: int,
    table_dtype: torch.dtype,
    temb_dtype: torch.dtype,
):
    dev = torch.device("npu:0")
    torch.manual_seed(42)
    table = torch.randn(1, 6, hidden, device=dev, dtype=table_dtype)
    temb = torch.randn(batch, seq_len, 6, hidden, device=dev, dtype=temb_dtype)

    ref = _eager_ref(table, temb)
    buf = fused_temb_table_slices(table, temb)
    assert buf.shape == (6, batch, seq_len, hidden)
    assert buf.dtype == torch.float32
    assert buf.is_contiguous()
    got = tuple(buf[j] for j in range(6))

    for g, r in zip(got, ref):
        assert g.is_contiguous()
        assert torch.equal(g, r)


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
def test_large_rows_above_65535_grid_limit_bitexact():
    """Verify persistent int64 kernel handles rows > 65535 without grid overflow."""
    dev = torch.device("npu:0")
    torch.manual_seed(42)
    rows = 70000
    hidden = 128
    table = torch.randn(1, 6, hidden, device=dev, dtype=torch.float32)
    temb = torch.randn(1, rows, 6, hidden, device=dev, dtype=torch.bfloat16)

    ref = _eager_ref(table, temb)
    buf = fused_temb_table_slices_npu(table, temb)
    for j in range(6):
        assert buf[j].is_contiguous()
        assert torch.equal(buf[j], ref[j])


@pytest.mark.skipif(not _has_npu(), reason="Ascend NPU required")
def test_guards_and_wanvideo_integration():
    dev = torch.device("npu:0")
    torch.manual_seed(42)
    table = torch.randn(1, 6, 1536, device=dev, dtype=torch.float32)
    temb = torch.randn(1, 64, 6, 1536, device=dev, dtype=torch.bfloat16)

    assert can_use_wan_temb_table_slices_npu(table, temb)

    with torch.enable_grad():
        assert can_use_wan_temb_table_slices_npu(table, temb)
        assert not can_use_wan_temb_table_slices_npu(
            table, temb.clone().requires_grad_(True)
        )
        assert not can_use_wan_temb_table_slices_npu(
            table.clone().requires_grad_(True), temb
        )

    with mock.patch.object(torch.compiler, "is_compiling", return_value=True):
        assert not can_use_wan_temb_table_slices_npu(table, temb)
        assert try_fused_temb_table_slices_npu(table, temb) is None
        with pytest.raises(RuntimeError):
            fused_temb_table_slices(table, temb)

    with mock.patch.object(
        npu_mod, "_get_current_dispatch_mode", return_value=object()
    ):
        assert not can_use_wan_temb_table_slices_npu(table, temb)

    with mock.patch.object(torch_npu, "get_npu_format", return_value=29):
        assert not can_use_wan_temb_table_slices_npu(table, temb)

    npu_mod._has_npu_triton_backend.cache_clear()
    try:
        with mock.patch.object(
            npu_mod.triton.runtime.driver.active,
            "get_current_target",
            return_value=types.SimpleNamespace(backend="cuda"),
        ):
            assert not can_use_wan_temb_table_slices_npu(table, temb)
            assert try_fused_temb_table_slices_npu(table, temb) is None
    finally:
        npu_mod._has_npu_triton_backend.cache_clear()

    # Non-contiguous or wrong shape rejected.
    assert not can_use_wan_temb_table_slices_npu(table, temb.transpose(1, 2))
    assert not can_use_wan_temb_table_slices_npu(table[:, :, :-1].contiguous(), temb)
    assert not can_use_wan_temb_table_slices_npu(table, temb[:, :, :5, :].contiguous())

    # End-to-end _wan_temb_table_slices dispatch using nn.Parameter scale_shift_table
    # (matching WanTransformerBlock) for both 4D and 5D framewise temb.
    from sglang.multimodal_gen.runtime.models.dits import wanvideo

    table_param = torch.nn.Parameter(table.clone(), requires_grad=False)
    assert can_use_wan_temb_table_slices_npu(table_param, temb)

    orig_cuda, orig_npu = wanvideo._is_cuda, wanvideo._is_npu
    orig_fn = getattr(wanvideo, "can_use_wan_temb_table_slices_npu", None)
    try:
        wanvideo._is_cuda = False
        wanvideo._is_npu = True
        wanvideo.can_use_wan_temb_table_slices_npu = can_use_wan_temb_table_slices_npu
        with mock.patch.object(
            npu_mod,
            "fused_temb_table_slices_npu",
            wraps=npu_mod.fused_temb_table_slices_npu,
        ) as spy:
            out_4d = wanvideo._wan_temb_table_slices(table_param, temb)
            calls_after_4d = spy.call_count
            assert calls_after_4d >= 1
            ref_4d = wanvideo._eager_temb_table_slices(table_param, temb)
            for g, r in zip(out_4d, ref_4d):
                assert g.is_contiguous()
                assert torch.equal(g, r)

            temb_5d = torch.randn(1, 31, 1, 6, 1536, device=dev, dtype=torch.float32)
            out_5d = wanvideo._wan_temb_table_slices(table_param, temb_5d)
            assert spy.call_count > calls_after_4d
            ref_5d = tuple(
                p.unsqueeze(2)
                for p in wanvideo._eager_temb_table_slices(
                    table_param, temb_5d.squeeze(2)
                )
            )
            for g, r in zip(out_5d, ref_5d):
                assert g.shape == (1, 31, 1, 1536)
                assert torch.equal(g, r)
    finally:
        wanvideo._is_cuda = orig_cuda
        wanvideo._is_npu = orig_npu
        if orig_fn is None:
            delattr(wanvideo, "can_use_wan_temb_table_slices_npu")
        else:
            wanvideo.can_use_wan_temb_table_slices_npu = orig_fn


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
