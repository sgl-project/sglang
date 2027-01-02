# Copied and adapted from: https://github.com/hao-ai-lab/FastVideo

# SPDX-License-Identifier: Apache-2.0
# Adapted from vllm: https://github.com/vllm-project/vllm/blob/v0.7.3/vllm/attention/backends/abstract.py

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Generic, TypeVar

import torch

from sglang.kernels.kernel_api_logging import wrap_method_with_debug_kernel_once
from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum


@dataclass(frozen=True)
class AttentionRequirements:
    """Semantic attention operations required by a caller."""

    packed_varlen: bool = False


def trailing_padding_used_len(
    total_tokens: int,
    max_seqlen: int,
    bounds: tuple[int, ...],
) -> int | None:
    """Return the live prefix length for a packed, padded single sequence."""
    if len(bounds) != 3:
        return None
    start, used, total = bounds
    if start != 0 or used >= total or total != total_tokens or used != max_seqlen:
        return None
    return used


class AttentionBackend(ABC):
    """Abstract class for attention backends."""

    @staticmethod
    @abstractmethod
    def get_enum() -> AttentionBackendEnum:
        raise NotImplementedError

    @staticmethod
    @abstractmethod
    def get_impl_cls() -> type["AttentionImpl"]:
        raise NotImplementedError

    @classmethod
    def supports_packed_varlen(cls) -> bool:
        return cls.get_impl_cls().forward_varlen is not AttentionImpl.forward_varlen

    @classmethod
    def supports_ring_rotation(cls) -> bool:
        """Whether this backend can serve as the ring-attention kernel; the
        per-hop online-softmax merge needs the kernel's softmax LSE."""
        return False

    @classmethod
    def unsupported_requirements(
        cls, requirements: AttentionRequirements
    ) -> tuple[str, ...]:
        if requirements.packed_varlen and not cls.supports_packed_varlen():
            return ("packed varlen attention",)
        return ()

    @staticmethod
    @abstractmethod
    def get_builder_cls() -> type["AttentionMetadataBuilder"]:
        return None


@dataclass
class AttentionMetadata:
    """Attention metadata for prefill and decode batched together."""

    # Current step of diffusion process
    current_timestep: int


T = TypeVar("T", bound=AttentionMetadata)


class AttentionMetadataBuilder(ABC, Generic[T]):
    """Abstract class for attention metadata builders."""

    @abstractmethod
    def build(
        self,
        **kwargs: dict[str, Any],
    ) -> AttentionMetadata:
        """Build attention metadata with on-device tensors."""
        raise NotImplementedError


class UlyssesQKVFormat(ABC):
    """The format an attention consumer takes its Ulysses-exchanged Q/K/V in.

    A quantized kernel converts Q/K/V to its own operands right after the input
    all-to-all. When that conversion can run on each rank's sequence shard and
    give the same bytes, the exchange can carry the converted operands instead
    of BF16. Contract: ``attend`` over the exchanged ``encode`` records returns
    the bytes the impl's ``forward`` returns on the BF16 exchange. An
    ``encode`` that needs statistics of the whole sequence (a max, which any
    reduction order gives exactly) reduces them over ``group`` itself.
    """

    # bytes of one (token, head) record
    record_bytes: int

    @abstractmethod
    def encode(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, out: torch.Tensor
    ) -> None:
        """Write the [B, S_local, H, D] shards into ``out``.

        ``out`` is uint8 [world, B * S_local, H / world, record_bytes]: block p
        holds the heads rank p attends over.
        """

    @abstractmethod
    def attend(self, received: torch.Tensor) -> torch.Tensor:
        """Attend over uint8 [B, S, H / world, record_bytes] received records.

        Returns the [B, S, H / world, D] output ``forward`` would return.
        """

    def exchange_output(self, output: torch.Tensor) -> torch.Tensor | None:
        """Return ``attend``'s output to the sequence shards, [B, S / world, H, D].

        None takes the BF16 output all-to-all.
        """
        return None


class AttentionImpl(ABC, Generic[T]):
    @abstractmethod
    def __init__(
        self,
        num_heads: int,
        head_size: int,
        softmax_scale: float,
        causal: bool = False,
        num_kv_heads: int | None = None,
        prefix: str = "",
        **extra_impl_args,
    ) -> None:
        raise NotImplementedError

    def preprocess_qkv(self, qkv: torch.Tensor, attn_metadata: T) -> torch.Tensor:
        """Preprocess QKV tensor before performing attention operation.

        Default implementation returns the tensor unchanged.
        Subclasses can override this to implement custom preprocessing
        like reshaping, tiling, scaling, or other transformations.

        Called AFTER all_to_all for distributed attention

        """
        return qkv

    def postprocess_output(
        self,
        output: torch.Tensor,
        attn_metadata: T,
    ) -> torch.Tensor:
        """Postprocess the output tensor after the attention operation.

        Default implementation returns the tensor unchanged.
        Subclasses can override this to implement custom postprocessing
        like untiling, scaling, or other transformations.

        Called BEFORE all_to_all for distributed attention

        """

        return output

    @abstractmethod
    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        attn_metadata: T,
    ) -> torch.Tensor:
        raise NotImplementedError

    def forward_into(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        out: torch.Tensor | None,
        attn_metadata: T,
    ) -> bool:
        """Write what ``forward`` returns into ``out`` (any token stride), or with
        ``out=None`` only answer; False, having written nothing, when this
        backend cannot serve these inputs that way."""
        return False

    def forward_masked(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        *,
        blocked_mask: torch.Tensor,
        attn_metadata: T | None = None,
    ) -> torch.Tensor | None:
        """Attend under an explicit boolean mask, or None when unsupported.

        ``blocked_mask`` is ``True`` where a query/key pair must not attend --
        the inverse of a boolean SDPA mask -- and broadcasts to
        ``[batch, num_heads, query_len, key_len]``. Q/K/V keep ``forward``'s
        ``[batch, seq, heads, head_dim]`` layout, and grouped-query inputs stay
        unexpanded.

        Returns None, having computed nothing, when this backend cannot serve
        these inputs, so the caller falls back to SDPA. A query row that blocks
        every key has no defined output here; pass such a mask only when those
        rows are dropped or ignored downstream.
        """
        return None

    def ulysses_qkv_format(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        group,
    ) -> UlyssesQKVFormat | None:
        """The format to exchange these [B, S_local, H, D] shards in, or None for BF16.

        Called on every rank with rank-consistent shapes; the answer must agree
        across ``group``, since a format's ``encode`` may enter collectives.
        """
        return None

    supports_asymmetric_varlen: bool = False

    def forward_varlen(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        *,
        cu_seqlens: torch.Tensor,
        max_seqlen: int,
        cu_seqlens_host: tuple[int, ...] | None = None,
        cu_seqlens_k: torch.Tensor | None = None,
        max_seqlen_k: int | None = None,
        cu_seqlens_k_host: tuple[int, ...] | None = None,
    ) -> torch.Tensor:
        raise NotImplementedError(
            f"{type(self).__name__} does not implement packed varlen attention"
        )

    def forward_ring_kv_chunk(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Attend local queries to one rotated KV chunk for ring merging.

        Inputs use packed ``[T, H, D]`` layout. The returned attention output
        has the query shape and softmax LSE uses ``[H, Tq]`` layout.
        """
        raise NotImplementedError(
            f"{type(self).__name__} does not implement ring KV-chunk attention"
        )


def wrap_attention_impl_forward(attn_impl: AttentionImpl) -> AttentionImpl:
    return wrap_method_with_debug_kernel_once(
        attn_impl,
        "forward",
        op_name=f"diffusion.attn_impl.{attn_impl.__class__.__name__}.forward",
    )
