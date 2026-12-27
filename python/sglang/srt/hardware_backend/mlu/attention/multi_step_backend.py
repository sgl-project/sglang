"""MLU attention backend wrapper for multi-step draft decoding."""

from typing import TYPE_CHECKING, cast

import torch

from sglang.srt.configs.model_config import is_deepseek_dsa
from sglang.srt.hardware_backend.mlu.attention.metadata import (
    get_graph_page_table_builder,
)
from sglang.srt.layers.attention.attention_registry import create_mlu_backend

if TYPE_CHECKING:
    from sglang.srt.hardware_backend.mlu.attention.metadata import ForwardMetadata
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang.srt.speculative.eagle_info import EagleDraftInput


class MLUMultiStepDraftBackend:
    """Manage per-step MLU attention metadata for top-k=1 draft decoding."""

    needs_cpu_seq_lens: bool = False

    def __init__(
        self, model_runner: "ModelRunner", topk: int, speculative_num_steps: int
    ) -> None:
        self.attn_backends = [
            create_mlu_backend(model_runner) for _ in range(speculative_num_steps - 1)
        ]
        self.page_size = model_runner.page_size
        assert model_runner.req_to_token_pool is not None
        self.req_to_token = model_runner.req_to_token_pool.req_to_token
        self.max_kv_len = model_runner.req_to_token_pool.row_width
        self.page_starts = self.req_to_token[:, :: self.page_size]
        self.step_offsets = torch.arange(
            1, speculative_num_steps, dtype=torch.int32, device=self.req_to_token.device
        )[:, None]

        self.is_dsa = model_runner.use_mla_backend and is_deepseek_dsa(
            model_runner.model_config.hf_config
        )
        self.attends_to_own_chain = not self.is_dsa or getattr(
            model_runner.model_config.hf_config, "dsa_draft_attends_to_own_chain", False
        )
        if not self.attends_to_own_chain:
            # Each step writes its own slot but sees only the committed prefix.
            self.step_offsets.zero_()

    def init_forward_metadata(self, forward_batch: "ForwardBatch") -> None:
        if forward_batch.forward_mode.is_idle():
            return
        # Bound eager DSA indexer logits without reading lengths back from the device.
        max_prefix_len = None
        if self.is_dsa:
            seq_lens_cpu = forward_batch.seq_lens_cpu
            if seq_lens_cpu is not None and seq_lens_cpu.numel():
                max_prefix_len = int(seq_lens_cpu.max())

        step_seq_lens = self.step_offsets + forward_batch.seq_lens.to(torch.int32)
        block_tables = None
        for step, (backend, seq_lens) in enumerate(
            zip(self.attn_backends, step_seq_lens.unbind()), start=1
        ):
            max_kv_len = self.max_kv_len
            if max_prefix_len is not None:
                max_kv_len = max_prefix_len + (step if self.attends_to_own_chain else 0)
            # Reuse the table until the longest sequence crosses a page boundary.
            if (
                block_tables is None
                or max_kv_len > block_tables.shape[1] * self.page_size
            ):
                block_tables = self.req_to_token[
                    forward_batch.req_pool_indices, : max_kv_len : self.page_size
                ]
                block_tables.div_(self.page_size, rounding_mode="floor")
            step_metadata = backend.metadata_cls(
                block_tables=block_tables, seq_lens=seq_lens, max_seq_len_kv=max_kv_len
            )
            if self.is_dsa:
                step_metadata.page_size = self.page_size
                step_metadata.extend_lens_cpu = [1] * seq_lens.numel()
            backend.forward_metadata = step_metadata

    def init_cuda_graph_state(self, max_bs: int, max_num_tokens: int) -> None:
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
            if self.is_dsa and in_capture:
                # The capture batch carries a seed only when draft extend supplies it.
                spec_info = cast("EagleDraftInput", forward_batch.spec_info)
                backend.bind_dsa_graph_metadata(
                    bs, reuse_topk=spec_info.dsa_topk_indices is not None
                )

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
        if self.is_dsa:
            for backend in self.attn_backends:
                backend.refresh_dsa_graph_metadata()

    def _create_multi_step_metadata(
        self, block_tables: torch.Tensor, step_seq_lens: torch.Tensor
    ) -> list["ForwardMetadata"]:
        # Captured steps share a fixed-width page table across replays.
        return [
            backend.metadata_cls(
                block_tables=block_tables,
                seq_lens=seq_lens,
                max_seq_len_kv=self.max_kv_len,
            )
            for backend, seq_lens in zip(self.attn_backends, step_seq_lens.unbind())
        ]

    def _get_graph_step_seq_lens(self, bs: int) -> torch.Tensor:
        # Pack the active shape so even small capture buckets have a contiguous
        # output for the broadcast add and a contiguous length vector per step.
        steps = len(self.attn_backends)
        return self.graph_seq_lens[: steps * bs].view(steps, bs)
