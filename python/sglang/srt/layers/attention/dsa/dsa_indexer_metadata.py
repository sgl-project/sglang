from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, List, Optional, Tuple

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.attention.dsa.dsa_backend_mtp_precompute import (
    compute_cu_seqlens,
)
from sglang.srt.layers.attention.dsa.dsa_topk_backend import (
    DSATopKBackend,
    TopkTransformMethod,
)
from sglang.srt.utils import is_cuda

if TYPE_CHECKING:
    from sglang.srt.layers.attention.dsa_backend import DSAMetadata


class BaseIndexerMetadata(ABC):
    @abstractmethod
    def get_seqlens_int32(self) -> torch.Tensor:
        """
        Return: (batch_size,) int32 tensor
        """

    @abstractmethod
    def get_page_table_64(self) -> torch.Tensor:
        """
        Return: (batch_size, num_blocks) int32, page table.
                The page size of the table is 64.
        """

    def get_logical_page_table(self) -> torch.Tensor:
        """Page IDs for pool-managed reads, before any pool address translation."""
        return self.get_page_table_64()

    @abstractmethod
    def get_page_table_1(self) -> torch.Tensor:
        """
        Return: (batch_size, num_blocks) int32, page table.
                The page size of the table is 1.
        """

    @abstractmethod
    def get_seqlens_expanded(self) -> torch.Tensor:
        """
        Return: (sum_extend_seq_len,) int32 tensor
        """

    def get_indexer_kvcache_range(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Return: (tokens, ), (tokens, ) int32, k_start and k_end in kv cache(token,xxx) for each token.
        """

    def get_indexer_kvcache_start_cpu(self) -> Optional[torch.Tensor]:
        """k_start of get_indexer_kvcache_range on the host, or None to have it read back."""
        return None

    def get_indexer_seq_len_cpu(self) -> torch.Tensor:
        """
        Return: seq lens for each batch.
        """

    def get_indexer_seq_len(self) -> torch.Tensor:
        """
        Return: seq lens for each batch.
        """

    def get_dsa_extend_len_cpu(self) -> List[int]:
        """
        Return: extend seq lens for each batch.
        """

    def get_token_to_batch_idx(self) -> torch.Tensor:
        """
        Return: batch idx for each token.
        """

    @abstractmethod
    def topk_transform(
        self,
        logits: torch.Tensor,
        topk: int,
        **kwargs,
    ) -> torch.Tensor:
        """
        Perform topk selection on the logits and possibly transform the result.

        NOTE that attention backend may override this function to do some
        transformation, which means the result of this topk_transform may not
        be the topk indices of the input logits.

        Return: Anything, since it will be passed to the attention backend
                for further processing on sparse attention computation.
                Don't assume it is the topk indices of the input logits.
        """

    def trivial_topk(self, topk: int) -> torch.Tensor:
        """``topk_transform`` of rows that all fit ``topk`` (every key selected),
        for callers that skip the scores."""
        lengths = self.get_seqlens_expanded()
        dummy_logits = torch.zeros(
            (lengths.shape[0], topk), dtype=torch.float32, device=lengths.device
        )
        return self.topk_transform(dummy_logits, topk)


@dataclass(frozen=True)
class DSAIndexerMetadata(BaseIndexerMetadata):
    attn_metadata: DSAMetadata
    topk_transform_method: TopkTransformMethod
    topk_backend: DSATopKBackend = DSATopKBackend.SGL_KERNEL
    paged_mqa_schedule_metadata: Optional[torch.Tensor] = None
    paged_mqa_ctx_lens_2d: Optional[torch.Tensor] = None
    force_unfused_topk: bool = False
    dcp_size: int = 1
    indexer_page_table: Optional[torch.Tensor] = None

    def get_seqlens_int32(self) -> torch.Tensor:
        return self.attn_metadata.cache_seqlens_int32

    def get_page_table_64(self) -> torch.Tensor:
        if self.indexer_page_table is not None:
            return self.indexer_page_table
        return self.attn_metadata.real_page_table

    def get_logical_page_table(self) -> torch.Tensor:
        logical = self.attn_metadata.indexer_logical_page_table
        return self.get_page_table_64() if logical is None else logical

    def get_page_table_1(self) -> torch.Tensor:
        return self.attn_metadata.page_table_1

    def get_seqlens_expanded(self) -> torch.Tensor:
        return self.attn_metadata.dsa_seqlens_expanded

    def get_indexer_kvcache_range(self) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.attn_metadata.indexer_k_start_end

    def get_indexer_kvcache_start_cpu(self) -> Optional[torch.Tensor]:
        return self.attn_metadata.indexer_k_start_cpu

    def get_indexer_seq_len(self) -> torch.Tensor:
        return self.attn_metadata.indexer_seq_lens

    def get_indexer_seq_len_cpu(self) -> torch.Tensor:
        return self.attn_metadata.indexer_seq_lens_cpu

    def get_dsa_extend_len_cpu(self) -> List[int]:
        return self.attn_metadata.dsa_extend_seq_lens_list

    def get_token_to_batch_idx(self) -> torch.Tensor:
        return self.attn_metadata.token_to_batch_idx

    def trivial_topk(self, topk: int) -> torch.Tensor:
        if not (self.topk_backend.is_sgl_kernel() and is_cuda()):
            return super().trivial_topk(topk)

        from sglang.kernels.ops.attention.dsa.trivial_topk import trivial_topk_transform

        lengths = self.get_seqlens_expanded().to(torch.int32)
        if not envs.SGLANG_DSA_FUSE_TOPK.get() or self.force_unfused_topk:
            return trivial_topk_transform(lengths, topk)
        if self.topk_transform_method == TopkTransformMethod.RAGGED:
            offsets = self.attn_metadata.topk_indices_offset.to(torch.int32)
            return trivial_topk_transform(lengths, topk, offsets=offsets)

        # Decode, verify and draft extend already have one page-table row per
        # score row. Extend maps its token rows to requests.
        page_table = self.attn_metadata.real_page_table
        row_batch = None
        if page_table.shape[0] != lengths.shape[0]:
            row_batch = self.get_token_to_batch_idx().to(torch.int32)
        return trivial_topk_transform(
            lengths,
            topk,
            page_table=page_table,
            row_batch=row_batch,
            page_size=self.attn_metadata.page_size,
        )

    def topk_transform(
        self,
        logits: torch.Tensor,
        topk: int,
        ks: Optional[torch.Tensor] = None,
        cu_seqlens_q: Optional[torch.Tensor] = None,
        ke_offset: Optional[torch.Tensor] = None,
        batch_idx_list: Optional[List[int]] = None,
        topk_indices_offset_override: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        return self.topk_transform_with_positions(
            logits,
            topk,
            ks=ks,
            cu_seqlens_q=cu_seqlens_q,
            ke_offset=ke_offset,
            batch_idx_list=batch_idx_list,
            topk_indices_offset_override=topk_indices_offset_override,
            want_positions=False,
        )[0]

    def topk_transform_with_positions(
        self,
        logits: torch.Tensor,
        topk: int,
        ks: Optional[torch.Tensor] = None,
        cu_seqlens_q: Optional[torch.Tensor] = None,
        ke_offset: Optional[torch.Tensor] = None,
        batch_idx_list: Optional[List[int]] = None,
        topk_indices_offset_override: Optional[torch.Tensor] = None,
        want_positions: bool = True,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """topk_transform, plus the same selection as positions in each row's own
        sequence: what a replay consumer needs, where attention reads KV indices."""
        if topk_indices_offset_override is not None:
            cu_topk_indices_offset = topk_indices_offset_override
            cu_seqlens_q_topk = None
        elif cu_seqlens_q is not None:
            cu_seqlens_q = cu_seqlens_q.to(torch.int32)
            cu_seqlens_q_topk = compute_cu_seqlens(cu_seqlens_q)
            cu_topk_indices_offset = torch.repeat_interleave(
                cu_seqlens_q_topk[:-1],
                cu_seqlens_q,
                # Avoid reading sum(cu_seqlens_q) back to the host.
                output_size=logits.shape[0],
            )
        else:
            cu_seqlens_q_topk = self.attn_metadata.cu_seqlens_q
            cu_topk_indices_offset = self.attn_metadata.topk_indices_offset
        if ke_offset is not None:
            seq_lens_topk = ke_offset
        else:
            seq_lens_topk = self.get_seqlens_expanded()
        return self.topk_backend.topk_transform_with_positions(
            logits=logits,
            lengths=seq_lens_topk,
            topk=topk,
            topk_transform_method=self.topk_transform_method,
            attn_metadata=self.attn_metadata,
            cu_seqlens_q_topk=cu_seqlens_q_topk,
            topk_indices_offset=cu_topk_indices_offset,
            row_starts=ks,
            batch_idx_list=batch_idx_list,
            force_unfused_topk=self.force_unfused_topk,
            want_positions=want_positions,
        )
