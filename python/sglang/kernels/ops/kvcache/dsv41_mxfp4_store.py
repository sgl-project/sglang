"""DeepSeek-V4.1 MXFP4 KV store on gfx950: finished [rows, 512] values become
368-byte rows of E2M1 NoPE with UE8M0 scales and BF16 RoPE."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.kernels.ops.attention.dsv4.mxfp4_kv_cache.format import DSV41MXFP4Views

if TYPE_CHECKING:
    from tvm_ffi.module import Module


@cache_once
def _jit_dsv41_mxfp4_store_module() -> Module:
    """JIT module with the row store and the fused SWA norm/RoPE store."""
    return load_jit(
        "dsv41_mxfp4_store",
        cuda_files=["deepseek_v4/mxfp4_store.cuh"],
        cuda_wrappers=[
            ("norm_rope_store", "DSV41MXFP4StoreKernel::norm_rope_store"),
            ("store", "DSV41MXFP4StoreKernel::store"),
        ],
    )


@cache_once
def _is_gfx950(index: int) -> bool:
    return torch.cuda.get_device_properties(index).gcnArchName.startswith("gfx950")


def _check_gfx950(device: torch.device) -> None:
    if device.type != "cuda" or torch.version.hip is None:
        raise ValueError("V4.1 MXFP4 stores currently require gfx950 on ROCm")
    if not _is_gfx950(device.index if device.index is not None else 0):
        raise ValueError("V4.1 MXFP4 stores currently require gfx950")


def dsv41_mxfp4_store_kv(
    values: torch.Tensor,
    cache: DSV41MXFP4Views,
    *,
    locations: torch.Tensor | None = None,
    active_rows: torch.Tensor | None = None,
    paged_locations: bool = False,
) -> None:
    """Store finished [rows, 512] model values without changing model math.

    Inputs have already passed the checkpoint's norm/RoPE/intrinsic compressor
    rounding. FP32 preserves fused SWA's unrounded NoPE; BF16 serves finished
    compressed KV. RoPE is cast to BF16 once at the store, matching the V4
    baseline. Both launches honor the same device-side live-row mask;
    reserved alignment bytes remain untouched. No model/runtime fallback occurs.
    ``paged_locations`` treats location 0 as allocator padding (skipped)
    inside the kernel instead of masking the locations on the host.
    """
    if cache.layout_version != 4:
        raise ValueError(
            f"Unsupported V4.1 MXFP4 layout version {cache.layout_version}"
        )
    if values.ndim != 2 or values.shape[1] != 512 or values.stride(1) != 1:
        raise ValueError(
            "V4.1 MXFP4 store requires finished BF16/FP32 [rows, 512] values"
        )
    if values.untyped_storage().data_ptr() == cache.raw.untyped_storage().data_ptr():
        raise ValueError("V4.1 MXFP4 store source and cache must not alias")
    _check_gfx950(values.device)
    _jit_dsv41_mxfp4_store_module().store(
        values,
        cache.raw,
        locations,
        active_rows.reshape(1) if active_rows is not None else None,
        bool(paged_locations),
    )
