"""Fixed GR page/ancestry inputs for the native beam graph input contract."""

import logging

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)


@triton.jit(
    do_not_specialize=[
        "context_len",
        "history_len",
        "persist_current",
        "context_stride",
        "beam_step_stride",
        "beam_page_stride",
        "ancestor_beam_stride",
        "ancestor_step_stride",
    ]
)
def _load_gr_graph_inputs(
    Context,
    BeamPages,
    Ancestors,
    Packed,
    context_len,
    history_len,
    persist_current,
    context_stride,
    beam_step_stride,
    beam_page_stride,
    ancestor_beam_stride,
    ancestor_step_stride,
    PAGE: tl.constexpr,
    WIDTH: tl.constexpr,
    CONTEXT_PAGES: tl.constexpr,
    HISTORY_CAPACITY: tl.constexpr,
    PAGES_PER_STEP: tl.constexpr,
    ADDRESS_COUNT: tl.constexpr,
    BLOCK: tl.constexpr,
):
    index = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    in_context = index < CONTEXT_PAGES
    context = tl.load(
        Context + index * context_stride,
        mask=in_context & (index < tl.cdiv(context_len, PAGE)),
        other=0,
    ).to(tl.int64)

    beam_index = index - CONTEXT_PAGES
    beam_step = beam_index // PAGES_PER_STEP
    beam_page = beam_index % PAGES_PER_STEP
    in_beam = (beam_index >= 0) & (beam_index < HISTORY_CAPACITY * PAGES_PER_STEP)
    page = tl.load(
        BeamPages + beam_step * beam_step_stride + beam_page * beam_page_stride,
        mask=in_beam & (beam_step < history_len),
        other=0,
    ).to(tl.int64)

    ancestor_index = beam_index - HISTORY_CAPACITY * PAGES_PER_STEP
    step = ancestor_index // WIDTH
    beam = ancestor_index % WIDTH
    in_ancestry = (ancestor_index >= 0) & (index < ADDRESS_COUNT)
    ancestor = tl.load(
        Ancestors + beam * ancestor_beam_stride + step * ancestor_step_stride,
        mask=in_ancestry & (step < history_len),
        other=0,
    ).to(tl.int64)

    addresses = Packed.to(tl.pointer_type(tl.int64))
    value = tl.where(in_context, context, tl.where(in_beam, page, ancestor))
    tl.store(addresses + index, value, mask=index < ADDRESS_COUNT)
    if tl.program_id(0) == 0:
        lengths = (Packed + ADDRESS_COUNT * 8).to(tl.pointer_type(tl.int32))
        component = tl.arange(0, 4)
        tl.store(
            lengths + component,
            tl.where(
                component == 0,
                context_len,
                tl.where(
                    component == 1,
                    history_len,
                    tl.where(component == 2, persist_current, WIDTH),
                ),
            ),
        )


class GRPagedBeamGraphInputs:
    """Fixed-width groups; only integer addressing metadata is copied at replay.

    Page IDs and ancestry columns retain the production GR kernel protocol.
    Each group record contains int64 context pages, beam pages and beam-coalesced
    ancestry, followed by int32 lengths, persistence and valid width. Actual K/V
    is never moved here.
    """

    @classmethod
    def create(cls, model_runner, *, max_rows):
        from sglang.srt.beam_search.beam_decode_cuda_graph_runner import (
            BeamDecodeCudaGraphRunner,
            FixedWidthSharedContextInput,
        )
        from sglang.srt.model_executor.runner.base_cuda_graph_runner import (
            get_batch_sizes_to_capture,
        )

        width = FixedWidthSharedContextInput._read_beam_width()
        capacity = FixedWidthSharedContextInput._read_new_token_capacity(
            model_runner.model_config
        )
        if width is None or capacity is None:
            logger.warning(
                "GR beam graphs require fixed width and new-token capacity; "
                "GR beam requests run eagerly with this runner."
            )
            return None
        capture_bs, _ = get_batch_sizes_to_capture(
            model_runner,
            1,
            gathered_buffer_required=any(
                BeamDecodeCudaGraphRunner.decode_graph_gather_requirements(model_runner)
            ),
        )
        group_sizes = [
            size for size in capture_bs if size <= max_rows and size % width == 0
        ]
        if not group_sizes:
            logger.warning(
                "GR beam width %d is not in decode capture sizes %s; "
                "GR beam requests run eagerly with this runner.",
                width,
                capture_bs,
            )
            return None
        return cls(
            model_runner.attn_backend,
            width,
            capacity - 1,
            max_groups=max(group_sizes) // width,
        )

    def __init__(self, backend, beam_width, max_history_len, *, max_groups=1):
        self.backend = backend
        self.beam_width = beam_width
        self.max_history_len = max_history_len
        self.max_groups = max_groups
        self.page_size = backend.page_size
        self.max_context_len = backend.req_to_token_pool.row_width
        if (
            min(
                beam_width,
                max_history_len,
                max_groups,
                self.page_size,
                self.max_context_len,
            )
            <= 0
        ):
            raise ValueError("GR beam graph dimensions must be positive")
        self.context_capacity = triton.cdiv(self.max_context_len, self.page_size)
        self.pages_per_step = triton.cdiv(beam_width, self.page_size)
        beam_count = max_history_len * self.pages_per_step
        ancestor_count = beam_width * max_history_len
        self.address_count = self.context_capacity + beam_count + ancestor_count
        self.group_bytes = self.address_count * 8 + 16
        self.buffer = torch.empty(
            max_groups * self.group_bytes,
            dtype=torch.uint8,
            device=backend.req_to_token_pool.req_to_token.device,
        )
        self._row_indices = torch.arange(
            max_groups * beam_width, device=self.buffer.device
        ).view(max_groups, beam_width)
        self._snapshots = {}
        self.snapshot = self._snapshot(1)

    def _snapshot(self, num_groups):
        from sglang.srt.layers.attention.gr_paged_backend import _DecodeMetadata

        if num_groups in self._snapshots:
            return self._snapshots[num_groups]
        records = self.buffer[: num_groups * self.group_bytes].view(
            num_groups, self.group_bytes
        )
        addresses = records[:, : self.address_count * 8].view(torch.int64)
        pages = addresses[:, : self.context_capacity]
        beam_count = self.max_history_len * self.pages_per_step
        beam_end = self.context_capacity + beam_count
        beam_pages = addresses[:, self.context_capacity : beam_end].view(
            num_groups, self.max_history_len, self.pages_per_step
        )
        ancestors = addresses[:, beam_end:].as_strided(
            (num_groups, self.beam_width, self.max_history_len),
            (self.group_bytes // 8, 1, self.beam_width),
        )
        lengths = records[:, self.address_count * 8 :].view(torch.int32)
        snapshot = _DecodeMetadata(
            page_size=self.page_size,
            beam_width=self.beam_width,
            decode_views=(pages, beam_pages, ancestors),
            context_lens=lengths[:, 0],
            history_lens=lengths[:, 1],
            persist_current=lengths[:, 2],
            beam_widths=lengths[:, 3],
            row_indices=None if num_groups == 1 else self._row_indices[:num_groups],
        )
        self._snapshots[num_groups] = snapshot
        return snapshot

    def can_capture(self, size):
        return (
            0 < size <= self.max_groups * self.beam_width
            and size % self.beam_width == 0
        )

    def prepare_capture_inputs(self, size):
        if not self.can_capture(size):
            raise ValueError("GR beam graph requires complete fixed-width groups")
        snapshot = self._snapshot(size // self.beam_width)
        self.buffer.zero_()
        snapshot.context_lens.fill_(1)
        snapshot.beam_widths.fill_(self.beam_width)
        if snapshot.row_indices is not None:
            torch.arange(size, out=snapshot.row_indices.view(-1))
        return snapshot

    def can_replay(self, meta, *, graph_size):
        if (
            meta is None
            or not self.can_capture(graph_size)
            or graph_size != meta.batch_size * self.beam_width
        ):
            return False
        for group in meta.groups:
            history_len = group.step + 1
            if not (
                group.page_size == self.page_size
                and group.beam_width == self.beam_width
                and 0 < group.context_len <= self.max_context_len
                and 0 < history_len <= self.max_history_len
                and group.context_pages.ndim == 1
                and group.context_pages.numel()
                >= triton.cdiv(group.context_len, self.page_size)
                and group.beam_pages.ndim == 2
                and group.beam_pages.shape[0] >= history_len
                and group.beam_pages.shape[1] >= self.pages_per_step
                and group.topk_indices.ndim == 2
                and group.topk_indices.shape[0] == self.beam_width
                and group.topk_indices.shape[1] >= history_len
            ):
                return False
        return True

    def load_replay_inputs(self, meta):
        if not self.can_replay(meta, graph_size=meta.batch_size * self.beam_width):
            raise ValueError("GR metadata exceeds the fixed beam graph input capacity")
        snapshot = self._snapshot(meta.batch_size)
        for index, group in enumerate(meta.groups):
            _load_gr_graph_inputs[(triton.cdiv(self.address_count, 256),)](
                group.context_pages,
                group.beam_pages,
                group.topk_indices,
                self.buffer[index * self.group_bytes : (index + 1) * self.group_bytes],
                group.context_len,
                group.step + 1,
                int(group.persist_current),
                group.context_pages.stride(0),
                *group.beam_pages.stride(),
                *group.topk_indices.stride(),
                self.page_size,
                self.beam_width,
                self.context_capacity,
                self.max_history_len,
                self.pages_per_step,
                self.address_count,
                256,
                num_warps=4,
            )
        if snapshot.row_indices is not None:
            snapshot.row_indices.copy_(meta.row_indices)
        self.backend.bind_beam_graph_inputs(snapshot, source=meta)
        return snapshot
