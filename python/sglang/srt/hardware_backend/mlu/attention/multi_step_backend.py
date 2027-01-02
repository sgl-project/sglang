"""MLU attention backend wrapper for multi-step draft decoding."""

from typing import TYPE_CHECKING

import torch

from sglang.srt.hardware_backend.mlu.attention.metadata import (
    get_graph_page_table_builder,
)
from sglang.srt.layers.attention.attention_registry import create_mlu_backend

if TYPE_CHECKING:
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch


class MLUMultiStepDraftBackend:
    """Manage per-step MLU attention metadata for top-k=1 draft decoding."""

    needs_cpu_seq_lens: bool = False

    def __init__(self, model_runner, topk: int, speculative_num_steps: int):
        self.attn_backends = [
            create_mlu_backend(model_runner) for _ in range(speculative_num_steps - 1)
        ]
        self.page_size = model_runner.page_size
        self.req_to_token = model_runner.req_to_token_pool.req_to_token
        self.max_kv_len = model_runner.req_to_token_pool.row_width
        self.page_starts = self.req_to_token[:, :: self.page_size]
        self.step_offsets = torch.arange(
            1, speculative_num_steps, dtype=torch.int32, device=self.req_to_token.device
        )[:, None]

    def init_forward_metadata(self, forward_batch: "ForwardBatch") -> None:
        if forward_batch.forward_mode.is_idle():
            return
        block_tables = self.page_starts[forward_batch.req_pool_indices]
        block_tables.div_(self.page_size, rounding_mode="floor")
        step_seq_lens = self.step_offsets + forward_batch.seq_lens.to(torch.int32)
        metadata = self._create_multi_step_metadata(block_tables, step_seq_lens)
        for backend, step_metadata in zip(self.attn_backends, metadata):
            backend.forward_metadata = step_metadata

    def init_cuda_graph_state(self, max_bs: int, max_num_tokens: int):
        self._build_graph_page_table = get_graph_page_table_builder(
            self.req_to_token, self.page_size
        )
        self.graph_block_tables = self.page_starts.new_zeros(
            (max_bs, self.page_starts.shape[1])
        )
        self.graph_seq_lens = self.step_offsets.new_empty(
            max_bs * len(self.attn_backends)
        )
        self.graph_metadata = {}

    def init_forward_metadata_out_graph(
        self,
        forward_batch: "ForwardBatch",
        in_capture: bool = False,
    ) -> None:
        if forward_batch.forward_mode.is_idle():
            return
        bs = forward_batch.batch_size
        if in_capture:
            self.graph_metadata[bs] = self._create_multi_step_metadata(
                self.graph_block_tables[:bs], self._get_graph_step_seq_lens(bs)
            )
        for backend, metadata in zip(self.attn_backends, self.graph_metadata[bs]):
            backend.forward_metadata = metadata

    def init_forward_metadata_in_graph(self, forward_batch: "ForwardBatch") -> None:
        if forward_batch.forward_mode.is_idle():
            return
        bs = forward_batch.batch_size
        step_seq_lens = self._get_graph_step_seq_lens(bs)
        torch.add(
            self.step_offsets,
            forward_batch.seq_lens.to(torch.int32),
            out=step_seq_lens,
        )
        self._build_graph_page_table(
            forward_batch.req_pool_indices,
            step_seq_lens[-1],
            self.graph_block_tables[:bs],
        )

    def _create_multi_step_metadata(self, block_tables, step_seq_lens):
        """Create metadata for all draft decoding steps."""
        # Draft KV writes use slots already assigned for the whole round. All
        # steps read the same physical pages at different causal lengths.
        return [
            backend.metadata_cls(
                block_tables=block_tables,
                seq_lens=seq_lens,
                max_seq_len_kv=self.max_kv_len,
            )
            for backend, seq_lens in zip(self.attn_backends, step_seq_lens.unbind())
        ]

    def _get_graph_step_seq_lens(self, bs):
        """Return a [num_steps, batch_size] view of the graph sequence-length buffer."""
        # Pack the active shape so even small capture buckets have a contiguous
        # output for the broadcast add and a contiguous length vector per step.
        steps = len(self.attn_backends)
        return self.graph_seq_lens[: steps * bs].view(steps, bs)
