from __future__ import annotations

import os
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import TYPE_CHECKING, List, Optional, Tuple

import torch

from sglang.srt.layers.attention.dsa.dsa_backend_mtp_precompute import (
    compute_cu_seqlens,
)
from sglang.srt.layers.attention.dsa.dsa_topk_backend import (
    DSATopKBackend,
    TopkTransformMethod,
)

if TYPE_CHECKING:
    from sglang.srt.layers.attention.dsa_backend import DSAMetadata


_SKIP_DEAD_CU = os.environ.get("SGLANG_DSA_SKIP_DEAD_CU", "0")
_SKIP_DEAD_CU_STATS = {"calls": 0, "bad": 0}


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


@dataclass(frozen=True)
class DSAIndexerMetadata(BaseIndexerMetadata):
    attn_metadata: DSAMetadata
    topk_transform_method: TopkTransformMethod
    topk_backend: DSATopKBackend = DSATopKBackend.SGL_KERNEL
    paged_mqa_schedule_metadata: Optional[torch.Tensor] = None
    paged_mqa_ctx_lens_2d: Optional[torch.Tensor] = None
    force_unfused_topk: bool = False
    dcp_size: int = 1
    # the PAGED extend runs the exact v2 packed top-k (see DSATopKBackend)
    packed_extend_topk: bool = False

    def get_seqlens_int32(self) -> torch.Tensor:
        return self.attn_metadata.cache_seqlens_int32

    def get_page_table_64(self) -> torch.Tensor:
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

    def get_indexer_seq_len(self) -> torch.Tensor:
        return self.attn_metadata.indexer_seq_lens

    def get_indexer_seq_len_cpu(self) -> torch.Tensor:
        return self.attn_metadata.indexer_seq_lens_cpu

    def get_dsa_extend_len_cpu(self) -> List[int]:
        return self.attn_metadata.dsa_extend_seq_lens_list

    def get_token_to_batch_idx(self) -> torch.Tensor:
        return self.attn_metadata.token_to_batch_idx

    def topk_transform(
        self,
        logits: torch.Tensor,
        topk: int,
        ks: Optional[torch.Tensor] = None,
        cu_seqlens_q: Optional[torch.Tensor] = None,
        ke_offset: Optional[torch.Tensor] = None,
        batch_idx_list: Optional[List[int]] = None,
        topk_indices_offset_override: Optional[torch.Tensor] = None,
        out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        # SGLANG_DSA_SKIP_DEAD_CU: 0 (default) | 1 skip | shadow. When the hcb prefill port handles a PAGED call, the cu_seqlens /
        # repeat_interleave tensors below are never read (the port's variant-2 selector ignores its cu view and the topk offset is
        # not forwarded), so skip computing them. "shadow" serves the original result and compares the skipped one.
        mode = _SKIP_DEAD_CU
        if (
            mode != "0"
            and cu_seqlens_q is not None
            and topk_indices_offset_override is None
            and self.topk_backend.hcb_port_handles(
                logits,
                topk,
                self.topk_transform_method,
                ks,
                batch_idx_list,
                self.force_unfused_topk,
            )
        ):
            seq_lens_topk = (
                ke_offset if ke_offset is not None else self.get_seqlens_expanded()
            )

            def _skipped(dst):
                return self.topk_backend.topk_transform(
                    logits=logits,
                    lengths=seq_lens_topk,
                    topk=topk,
                    topk_transform_method=self.topk_transform_method,
                    attn_metadata=self.attn_metadata,
                    cu_seqlens_q_topk=None,
                    topk_indices_offset=None,
                    row_starts=ks,
                    batch_idx_list=batch_idx_list,
                    force_unfused_topk=self.force_unfused_topk,
                    packed_extend_topk=self.packed_extend_topk,
                    out=dst,
                )

            if mode == "1":
                return _skipped(out)
            ref = self._topk_transform_compute(
                logits,
                topk,
                ks,
                cu_seqlens_q,
                ke_offset,
                batch_idx_list,
                topk_indices_offset_override,
            )
            got = _skipped(None)
            ok = torch.equal(ref, got)
            _SKIP_DEAD_CU_STATS["calls"] += 1
            _SKIP_DEAD_CU_STATS["bad"] += 0 if ok else 1
            if not ok or _SKIP_DEAD_CU_STATS["calls"] % 200 == 1:
                print(
                    f"[dsa_skip_cu shadow] rows={logits.shape[0]} equal={ok} "
                    f"calls={_SKIP_DEAD_CU_STATS['calls']} bad={_SKIP_DEAD_CU_STATS['bad']}",
                    flush=True,
                )
            return ref
        return self._topk_transform_compute(
            logits,
            topk,
            ks,
            cu_seqlens_q,
            ke_offset,
            batch_idx_list,
            topk_indices_offset_override,
        )

    def _topk_transform_compute(
        self,
        logits: torch.Tensor,
        topk: int,
        ks: Optional[torch.Tensor],
        cu_seqlens_q: Optional[torch.Tensor],
        ke_offset: Optional[torch.Tensor],
        batch_idx_list: Optional[List[int]],
        topk_indices_offset_override: Optional[torch.Tensor],
    ) -> torch.Tensor:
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
        return self.topk_backend.topk_transform(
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
            packed_extend_topk=self.packed_extend_topk,
        )
