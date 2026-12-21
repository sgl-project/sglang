"""Shared decode graph metadata lifecycle for MLU attention backends."""

from typing import TYPE_CHECKING

import torch

from sglang.srt.hardware_backend.mlu.attention.metadata import ForwardMetadata
from sglang.srt.layers.attention.base_attn_backend import AttentionBackend

if TYPE_CHECKING:
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch


class MLUAttentionBackend(AttentionBackend):
    metadata_cls: type[ForwardMetadata] = ForwardMetadata

    def init_cuda_graph_state(self, max_bs: int, max_num_tokens: int) -> None:
        # Decode graphs run serially and can share these buffers across sizes.
        # Allocate outside capture; recapture replaces buffers and their views.
        self.decode_cuda_graph_metadata = {
            "block_tables": torch.empty(
                (max_bs, (self.max_context_len + self.page_size - 1) // self.page_size),
                dtype=self.req_to_token.dtype,
                device=self.device,
            ),
            "seq_lens": torch.empty(max_bs, dtype=torch.int32, device=self.device),
        }

    def get_cuda_graph_seq_len_fill_value(self) -> int:
        # Eager DP attention also uses this value when padding requests.
        return 1

    def init_forward_metadata_out_graph(
        self,
        forward_batch: "ForwardBatch",
        in_capture: bool = False,
    ) -> None:
        """Bind persistent metadata for full decode graph capture/replay."""
        mode = forward_batch.forward_mode
        if mode.is_idle():
            return
        if not mode.is_decode():
            raise NotImplementedError(
                f"MLU full graph attention only supports decode, got {mode}"
            )
        bs = forward_batch.batch_size
        if in_capture and bs not in self.decode_cuda_graph_metadata:
            # Capture-time binding: cache views of the persistent graph buffers.
            self.decode_cuda_graph_metadata[bs] = self.metadata_cls(
                block_tables=self.decode_cuda_graph_metadata["block_tables"][:bs],
                seq_lens=self.decode_cuda_graph_metadata["seq_lens"][:bs],
                max_seq_len_kv=self.max_context_len,
            )
        self.forward_metadata = self.decode_cuda_graph_metadata[bs]

    def init_forward_metadata_in_graph(self, forward_batch: "ForwardBatch") -> None:
        """Record fixed-shape metadata updates before attention."""
        if forward_batch.forward_mode.is_idle():
            return

        meta = self.forward_metadata
        torch.index_select(
            self.req_to_token[:, : self.max_context_len : self.page_size],
            0,
            forward_batch.req_pool_indices,
            out=meta.block_tables,
        )
        meta.block_tables.div_(self.page_size, rounding_mode="floor")
        meta.seq_lens.copy_(forward_batch.seq_lens)
