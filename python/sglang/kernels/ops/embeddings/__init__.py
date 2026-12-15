"""Embedding kernels."""

from sglang.kernels.registry import _register_op
from sglang.kernels.spec import CUDA_ONLY, CapabilityRequirement, KernelBackend

_register_op("embeddings.mean_pool", KernelBackend.TRITON, capabilities=CUDA_ONLY)
_register_op("embeddings.vocab_parallel_embedding", KernelBackend.TRITON)
_register_op("embeddings.engram_gather", KernelBackend.TRITON)
_register_op(
    "embeddings.engram_gather_host_int8",
    KernelBackend.TRITON,
    capabilities=frozenset({CapabilityRequirement.NPU}),
)
_register_op(
    "embeddings.engram_rows_to_token_major",
    KernelBackend.TRITON,
    module="engram_gather",
)
_register_op("embeddings.engram_hash_ids", KernelBackend.TRITON, module="engram_hash")
_register_op(
    "embeddings.engram_hash_ids_and_commit", KernelBackend.TRITON, module="engram_hash"
)
_register_op(
    "embeddings.engram_commit_history", KernelBackend.TRITON, module="engram_hash"
)
_register_op("embeddings.fused_engram_gate", KernelBackend.TRITON, module="engram_gate")

__all__ = []


# Public entry points inventoried by logical operator group (RFC #29630).
_register_op(
    "embeddings.fused_qwen4_ngram_hash",
    KernelBackend.TRITON,
    module="qwen4_ngram",
    capabilities=CUDA_ONLY,
)
