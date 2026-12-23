"""Shared forward metadata for MLU attention backends."""

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, TypeVar, overload

import torch

if TYPE_CHECKING:
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch


@dataclass
class ForwardMetadata:
    """Per-forward attention state shared across decoder layers.

    Keep one metadata class per backend as it grows, with optional or defaulted
    fields for new execution modes and kernel scheduling needs. Specialized
    backends can extend this class with cache-layout-specific fields.
    Prepare batch-dependent state once and reuse it across layers.
    """

    # Physical KV page indices, shape [num_rows, max_num_blocks_per_seq].
    block_tables: torch.Tensor

    # Total KV lengths including cached prefixes, shape [num_rows].
    seq_lens: torch.Tensor

    # Cumulative prefill query lengths, shape [num_prefill_reqs + 1].
    # Used for extend/mixed batches; None for decode.
    cu_seqlens_q: torch.Tensor | None = None

    # Cumulative prefill KV lengths, shape [num_prefill_reqs + 1].
    # Includes cached prefixes; used for extend/mixed batches, None for decode.
    cu_seqlens_kv: torch.Tensor | None = None

    # Maximum prefill query length; only consumed by extend/mixed attention.
    max_seq_len_q: int = 1

    # Maximum prefill KV length including cached prefixes.
    # Decode/speculative metadata uses the request-table capacity as an upper bound.
    max_seq_len_kv: int = 0

    # Total KV tokens in the prefill requests, including cached prefixes.
    num_prefill_kv_tokens: int = 0

    # Whether all prefill requests have zero prefix length.
    is_uncached_prefill: bool = False

    # Whether KV metadata is expanded to one row per query token.
    uses_expanded_kv_rows: bool = False

    mixed_prefill_reqs: int = -1
    mixed_prefill_tokens: int = 0

    # Query slices and per-group metadata when prefill KV exceeds the workspace.
    prefill_groups: list[tuple[slice, "ForwardMetadata"]] | None = None

    @property
    def prefill_block_tables(self) -> torch.Tensor:
        return self.block_tables[: self.cu_seqlens_q.numel() - 1]

    def _prepare_prefill_groups(
        self, query_lens: list[int], kv_lens: list[int], workspace_size: int
    ) -> None:
        """Pack whole requests into groups that fit the dequantization workspace."""
        if self.num_prefill_kv_tokens <= workspace_size:
            return
        self.prefill_groups = []
        req_start = q_start = kv_start = 0
        while req_start < len(kv_lens):
            req_end = req_start + 1
            num_kv_tokens = kv_lens[req_start]
            while (
                req_end < len(kv_lens)
                and num_kv_tokens + kv_lens[req_end] <= workspace_size
            ):
                num_kv_tokens += kv_lens[req_end]
                req_end += 1
            req_slice = slice(req_start, req_end)
            cu_slice = slice(req_start, req_end + 1)
            q_end = q_start + sum(query_lens[req_slice])
            group = type(self)(
                block_tables=self.block_tables[req_slice],
                seq_lens=self.seq_lens[req_slice],
                cu_seqlens_q=self.cu_seqlens_q[cu_slice] - q_start,
                cu_seqlens_kv=self.cu_seqlens_kv[cu_slice] - kv_start,
                max_seq_len_q=max(query_lens[req_slice]),
                max_seq_len_kv=max(kv_lens[req_slice]),
                num_prefill_kv_tokens=num_kv_tokens,
                is_uncached_prefill=num_kv_tokens == q_end - q_start,
            )
            self.prefill_groups.append((slice(q_start, q_end), group))
            req_start = req_end
            q_start = q_end
            kv_start += num_kv_tokens


def get_graph_page_table_builder(
    req_to_token: torch.Tensor, page_size: int
) -> Callable[[torch.Tensor, torch.Tensor, torch.Tensor], None]:
    """Choose the in-place page-table update once for all captured batch sizes."""
    from sglang.kernels.ops.attention.trtllm_mha_page_table import (
        build_trtllm_mha_page_table,
        supports_mha_page_table_page_size,
    )

    if supports_mha_page_table_page_size(page_size):
        return partial(build_trtllm_mha_page_table, req_to_token, page_size=page_size)

    page_starts = req_to_token[:, ::page_size]

    def build_torch_page_table(req_pool_indices, _cache_seqlens, page_table):
        torch.index_select(page_starts, 0, req_pool_indices, out=page_table)
        page_table.div_(page_size, rounding_mode="floor")

    return build_torch_page_table


_MetadataT = TypeVar("_MetadataT", bound=ForwardMetadata)


@overload
def build_forward_metadata(
    forward_batch: "ForwardBatch",
    req_to_token: torch.Tensor,
    page_size: int,
    *,
    grouped_verify: bool = False,
    dequant_workspace_size: int | None = None,
) -> ForwardMetadata: ...


@overload
def build_forward_metadata(
    forward_batch: "ForwardBatch",
    req_to_token: torch.Tensor,
    page_size: int,
    *,
    metadata_cls: type[_MetadataT],
    grouped_verify: bool = False,
    dequant_workspace_size: int | None = None,
) -> _MetadataT: ...


def build_forward_metadata(
    forward_batch: "ForwardBatch",
    req_to_token: torch.Tensor,
    page_size: int,
    *,
    metadata_cls: type[ForwardMetadata] = ForwardMetadata,
    grouped_verify: bool = False,
    dequant_workspace_size: int | None = None,
) -> ForwardMetadata:
    """Build shared metadata for a non-idle MLU attention batch."""
    forward_mode = forward_batch.forward_mode
    # Use the full request row, including the slots reserved for speculative decode.
    block_tables = (
        req_to_token[forward_batch.req_pool_indices, ::page_size] // page_size
    )
    seq_lens = forward_batch.seq_lens.to(torch.int32)
    if forward_mode.is_decode():
        return metadata_cls(
            block_tables=block_tables,
            seq_lens=seq_lens,
            max_seq_len_kv=req_to_token.shape[1],
        )
    if forward_mode.is_target_verify() or forward_mode.is_draft_extend_v2():
        return _build_speculative_metadata(
            forward_batch,
            block_tables,
            seq_lens,
            max_kv_len=req_to_token.shape[1],
            grouped_verify=grouped_verify,
            metadata_cls=metadata_cls,
        )
    if forward_mode.is_extend_or_draft_extend_or_mixed():
        return _build_prefill_metadata(
            forward_batch,
            block_tables,
            seq_lens,
            metadata_cls=metadata_cls,
            dequant_workspace_size=dequant_workspace_size,
        )
    raise NotImplementedError(f"Unsupported MLU attention forward mode: {forward_mode}")


def _build_speculative_metadata(
    forward_batch: "ForwardBatch",
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    *,
    max_kv_len: int,
    grouped_verify: bool,
    metadata_cls: type[_MetadataT],
) -> _MetadataT:
    num_tokens_per_req = forward_batch.spec_info.num_tokens_per_req
    if grouped_verify:
        seq_lens = seq_lens + num_tokens_per_req
    else:
        # Only draft extend includes the query window in the input KV length.
        first_token_offset = (
            1
            if forward_batch.forward_mode.is_target_verify()
            else 1 - num_tokens_per_req
        )
        token_offsets = torch.arange(
            first_token_offset,
            first_token_offset + num_tokens_per_req,
            device=seq_lens.device,
            dtype=seq_lens.dtype,
        )
        seq_lens = (seq_lens[:, None] + token_offsets).flatten()
        block_tables = block_tables.repeat_interleave(num_tokens_per_req, dim=0)
    return metadata_cls(
        block_tables=block_tables,
        seq_lens=seq_lens,
        max_seq_len_kv=max_kv_len,
        uses_expanded_kv_rows=not grouped_verify,
    )


def _build_prefill_metadata(
    forward_batch: "ForwardBatch",
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    *,
    metadata_cls: type[_MetadataT],
    dequant_workspace_size: int | None,
) -> _MetadataT:
    is_mixed = forward_batch.forward_mode.is_mixed()
    num_prefill_reqs = forward_batch.batch_size
    if is_mixed:
        num_prefill_reqs = forward_batch.mixed_prefill_reqs
        if (
            num_prefill_reqs is None
            or not 0 <= num_prefill_reqs <= forward_batch.batch_size
        ):
            raise ValueError("MLU mixed attention requires a valid mixed_prefill_reqs.")
        if any(n != 1 for n in forward_batch.extend_seq_lens_cpu[num_prefill_reqs:]):
            raise NotImplementedError(
                "MLU mixed attention currently requires one query token per decode request."
            )
    query_lens_cpu = forward_batch.extend_seq_lens_cpu[:num_prefill_reqs]
    prefix_lens_cpu = forward_batch.extend_prefix_lens_cpu[:num_prefill_reqs]
    kv_lens_cpu = [
        prefix + query for prefix, query in zip(prefix_lens_cpu, query_lens_cpu)
    ]
    metadata = metadata_cls(
        block_tables=block_tables,
        seq_lens=seq_lens,
        cu_seqlens_q=torch.nn.functional.pad(
            torch.cumsum(
                forward_batch.extend_seq_lens[:num_prefill_reqs],
                dim=0,
                dtype=torch.int32,
            ),
            (1, 0),
        ),
        cu_seqlens_kv=torch.nn.functional.pad(
            torch.cumsum(seq_lens[:num_prefill_reqs], dim=0, dtype=torch.int32),
            (1, 0),
        ),
        max_seq_len_q=max(query_lens_cpu, default=0),
        max_seq_len_kv=max(kv_lens_cpu, default=0),
        num_prefill_kv_tokens=(
            sum(kv_lens_cpu) if is_mixed else forward_batch.seq_lens_sum
        ),
        is_uncached_prefill=not any(prefix_lens_cpu),
    )
    if dequant_workspace_size is not None:
        metadata._prepare_prefill_groups(
            query_lens_cpu, kv_lens_cpu, dequant_workspace_size
        )
    if is_mixed:
        metadata.mixed_prefill_reqs = num_prefill_reqs
        metadata.mixed_prefill_tokens = sum(query_lens_cpu)
    return metadata
