"""Memory / KV-slot allocation kernels (Triton).

The Triton kernels migrated here live in this package
(``sglang.kernels.ops.memory.<module>``); import them from there. Their
``KernelSpec`` metadata is registered below for inventory (backend = Triton).
"""

from sglang.kernels import spec
from sglang.kernels.registry import register_op
from sglang.kernels.spec import KernelBackend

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
    register_op(f"memory.{_fn}", KernelBackend.TRITON, module=_mod)
del _mod, _fn

__all__ = []


# Migrated from srt/layers (RFC #29630, Phase 2.5).
register_op(
    "memory.gpu_tensor_blake3",
    KernelBackend.TRITON,
    spec.CUDA_ONLY,
    module="gpu_tensor_hash_blake3",
)
register_op("memory.memcpy_triton", KernelBackend.TRITON)
register_op(
    "memory.memcpy_triton_with_zero_fill", KernelBackend.TRITON, module="memcpy_triton"
)


# Public entry points inventoried by logical operator group (RFC #29630).
register_op(
    "memory.gpu_tensors_blake3",
    KernelBackend.TRITON,
    spec.CUDA_ONLY,
    module="gpu_tensor_hash_blake3",
)
for _op in ("memory.adler32_strided_checksum", "memory.adler32_items_checksum"):
    register_op(_op, KernelBackend.JIT, spec.CUDA_ONLY, module="adler32")
del _op
register_op(
    "memory.small_field_copy",
    KernelBackend.JIT,
    spec.CUDA_ONLY,
    target="sglang.kernels.ops.memory.small_field_copy:SmallFieldCopyPlan",
)
register_op(
    "memory.row_compact_bf16", KernelBackend.JIT, spec.CUDA_ONLY, module="row_compact"
)
register_op("memory.interleave_rows", KernelBackend.TRITON)
