"""Memory / KV-slot allocation kernels (Triton).

The Triton kernels migrated here live in this package
(``sglang.kernels.ops.memory.<module>``); import them from there. Their
``KernelSpec`` metadata is registered below for inventory (backend = Triton).
"""

from sglang.kernels.registry import _register_op, register_kernel
from sglang.kernels.spec import CUDA_ONLY, KernelBackend, KernelSpec

# (module, public_fn) migrated from mem_cache/triton_ops.
_TRITON_KERNELS = [
    ("allocator", "alloc_extend_kernel"),
    ("allocator", "alloc_decode_kernel"),
    ("common", "write_req_to_token_pool_triton"),
    ("common", "get_last_loc_triton"),
    ("common", "get_last_loc_triton_safe"),
    ("virtual_slot", "alloc_bind_inplace"),
    ("virtual_slot", "free_unbind_inplace"),
    ("virtual_slot", "bind_inplace"),
    ("virtual_slot", "translate_token_ids"),
    ("page_pack", "pack_pairs"),
    ("page_pack", "remap_packed_pages"),
    ("scatter_ranges", "scatter_ranges"),
]
for _mod, _fn in _TRITON_KERNELS:
    _register_op(f"memory.{_fn}", KernelBackend.TRITON, module=_mod)
del _mod, _fn

__all__ = []


# Migrated from srt/layers (RFC #29630, Phase 2.5).
_register_op(
    "memory.gpu_tensor_blake3",
    KernelBackend.TRITON,
    module="gpu_tensor_hash_blake3",
    capabilities=CUDA_ONLY,
)
_register_op("memory.memcpy_triton", KernelBackend.TRITON)


# Public entry points inventoried by logical operator group (RFC #29630).
_register_op(
    "memory.gpu_tensors_blake3",
    KernelBackend.TRITON,
    module="gpu_tensor_hash_blake3",
    capabilities=CUDA_ONLY,
)
for _op in ("memory.adler32_strided_checksum", "memory.adler32_items_checksum"):
    _register_op(_op, KernelBackend.JIT, module="adler32", capabilities=CUDA_ONLY)
del _op
register_kernel(
    KernelSpec(
        op="memory.small_field_copy",
        backend=KernelBackend.JIT,
        target="sglang.kernels.ops.memory.small_field_copy:SmallFieldCopyPlan",
        capabilities=CUDA_ONLY,
    )
)
_register_op(
    "memory.row_compact_bf16",
    KernelBackend.JIT,
    module="row_compact",
    capabilities=CUDA_ONLY,
)
_register_op("memory.interleave_rows", KernelBackend.TRITON)
