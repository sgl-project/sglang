"""MLU attention backend wrapper for multi-step draft decoding."""

from typing import TYPE_CHECKING, cast

import torch

from sglang.kernels.ops.attention.topk_page_table_mlu import remap_dsa_seed_
from sglang.srt.configs.model_config import is_deepseek_dsa
from sglang.srt.hardware_backend.mlu.attention.metadata import (
    get_graph_page_table_builder,
)
from sglang.srt.layers.attention.attention_registry import create_mlu_backend
from sglang.srt.utils.device import async_h2d

if TYPE_CHECKING:
    from sglang.srt.hardware_backend.mlu.attention.metadata import ForwardMetadata
    from sglang.srt.managers.req import Req
    from sglang.srt.managers.schedule_batch import ScheduleBatch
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

    def save_dsa_prefill_slots(self, batch: "ScheduleBatch") -> None:
        """Remember one slot per unprotected full page until radix insertion."""
        page_size = self.page_size
        session = batch.tree_cache.session
        offset = 0
        for req, prefix, length in zip(
            batch.reqs, batch.prefix_lens, batch.extend_lens
        ):
            begin = offset
            offset += length
            if req is batch.chunked_req or req.skip_radix_cache_insert:
                continue
            if session is not None and not session.checkpoints_into_tree(req):
                continue
            kv = req.kv
            first = kv.cache_protected_len // page_size
            end = (prefix + length) // page_size
            if first >= end:
                continue
            if first < prefix // page_size:
                # A bigram key can leave the previous chunk's last full page
                # unpublished. It is absent from this chunk's out_cache_loc.
                slots = self.page_starts[kv.req_pool_idx, first:end].clone()
                start = None
            else:
                # The last slot of every completed page belongs to this extend.
                start = begin + (first + 1) * page_size - prefix - 1
                slots = batch.out_cache_loc
            kv.row_rebound = None
            kv.dsa_prefill_slots = (first, slots, start, end - first)

    def remap_dsa_seed(self, reqs: list["Req"], seed: torch.Tensor) -> None:
        """Refresh the IndexShare seed for all rebound requests in one batch."""
        rows = []
        snapshots = []
        for i, req in enumerate(reqs):
            kv = req.kv
            # With overlap the first draft can precede the prefill checkpoint.
            if kv.dsa_prefill_slots is None or kv.row_rebound is None:
                continue
            first_page, slots, start, count = kv.dsa_prefill_slots
            kv.dsa_prefill_slots = None
            if not kv.row_rebound:
                continue
            kv.row_rebound = False
            rows.append((i, kv.req_pool_idx, first_page, start, count))
            snapshots.append(slots)

        if not rows:
            return
        # Prefill allocated the original slots on the scheduler stream.
        stream = torch.mlu.current_stream()
        page_size = self.page_size
        source = snapshots[0]
        if (
            len(rows) > 1
            and source.is_contiguous()
            and all(s is source for s in snapshots)
        ):
            # The same prefill batch shares out_cache_loc. Read the strided
            # snapshots directly instead of materializing one copy per request.
            source.record_stream(stream)
            stride = page_size
        else:
            # A draft batch may combine several prefills and bigram snapshots.
            offset = 0
            for j, (i, req, first, start, count) in enumerate(rows):
                slots = snapshots[j]
                slots.record_stream(stream)
                if start is not None:
                    slots = slots[start : start + count * page_size : page_size]
                    snapshots[j] = slots
                if len(rows) == 1:
                    self._remap_dsa_seed_row(seed[i], req, first, slots)
                    return
                rows[j] = (i, req, first, offset, count)
                offset += count
            source = torch.cat(snapshots)
            stride = 1

        remap_dsa_seed_(
            seed,
            self.req_to_token,
            source,
            page_size,
            rows=async_h2d(rows, dtype=torch.int32, device=seed.device),
            old_stride=stride,
        )

    def _remap_dsa_seed_row(
        self, row: torch.Tensor, req: int, first: int, slots: torch.Tensor
    ) -> None:
        """Use direct views for a single request, avoiding a metadata transfer."""
        if slots.numel() <= 4096:
            remap_dsa_seed_(
                row.unsqueeze(0),
                self.req_to_token[req, first * self.page_size :],
                slots,
                self.page_size,
            )
            return

        # For very long prefixes binary search costs less than a full scan.
        pages, order = (slots // self.page_size).sort()
        old_page = row // self.page_size
        idx = torch.searchsorted(pages, old_page).clamp_max_(pages.numel() - 1)
        base = self.page_starts[req, first + order[idx]]
        updated = base + row % self.page_size
        row.copy_(torch.where(pages[idx] == old_page, updated, row))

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
