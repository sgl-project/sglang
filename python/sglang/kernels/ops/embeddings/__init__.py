"""Embedding kernels."""

from sglang.kernels import spec
from sglang.kernels.registry import register_op
from sglang.kernels.spec import CapabilityRequirement, KernelBackend

register_op("embeddings.vocab_parallel_embedding", KernelBackend.TRITON)
register_op("embeddings.engram_gather", KernelBackend.TRITON)
register_op(
    "embeddings.engram_gather_host_int8",
    KernelBackend.TRITON,
    capabilities=frozenset({CapabilityRequirement.NPU}),
)
register_op(
    "embeddings.engram_rows_to_token_major",
    KernelBackend.TRITON,
    module="engram_gather",
)
register_op("embeddings.engram_hash_ids", KernelBackend.TRITON, module="engram_hash")
register_op(
    "embeddings.engram_hash_ids_and_commit", KernelBackend.TRITON, module="engram_hash"
)
register_op(
    "embeddings.engram_commit_history", KernelBackend.TRITON, module="engram_hash"
)
register_op("embeddings.fused_engram_gate", KernelBackend.TRITON, module="engram_gate")

register_kernel(
    KernelSpec(
        op="embeddings.nvfp4_embedding",
        backend=KernelBackend.TRITON,
        target="sglang.kernels.ops.embeddings.nvfp4_embedding:nvfp4_embedding",
        # Triton enables the E4M3 scale dtype on NVIDIA SM 8.9 and newer only.
        capabilities=frozenset({CapabilityRequirement.cuda(min_sm=(8, 9))}),
    )
)

__all__ = []


# Public entry points inventoried by logical operator group (RFC #29630).
register_op(
    "embeddings.fused_qwen4_ngram_hash",
    KernelBackend.TRITON,
    spec.CUDA_ONLY,
    module="qwen4_ngram",
)
register_op(
    "embeddings.packed_mean_pool",
    KernelBackend.TRITON,
    spec.CUDA_ONLY,
    module="mean_pool",
)
register_op(
    "embeddings.weighted_position_embedding", KernelBackend.TRITON, spec.CUDA_ONLY
)
