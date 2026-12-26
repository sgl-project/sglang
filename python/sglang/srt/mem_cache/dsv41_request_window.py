from typing import Optional

import msgspec
import numpy as np
import torch

from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
from sglang.kernels.ops.kvcache.dsv4_request_window_copy import (
    commit_packed_rows,
    copy_packed_rows,
)
from sglang.srt.environ import InvariantCheckLevel
from sglang.srt.model_executor.runner_utils.capture_mode import get_is_capture_mode
from sglang.srt.utils import is_hip
from sglang.srt.utils.device import is_device_stream_capturing
from sglang.srt.utils.invariants import Bucket, Invariant, IsTrue, expect, resolve_level

_is_hip = is_hip()

# A window row the replay expects but no longer holds; that request's attention
# would read the wrong rows.
_SWA_HISTORY_PRESENT = Invariant(
    "dsv41.swa_history_present", Bucket.FATAL_CONTAINABLE, IsTrue()
)
# More contiguous request runs than num_groups: the runs past it get no history.
_WINDOW_GROUPS_FIT = Invariant(
    "dsv41.window_groups_fit", Bucket.FATAL_CONTAINABLE, IsTrue()
)


class WindowLayout(msgspec.Struct, frozen=True):
    req: torch.Tensor
    pos: torch.Tensor
    write_loc: torch.Tensor
    indices: torch.Tensor
    lengths: torch.Tensor
    history_req: torch.Tensor
    history_pos: torch.Tensor
    history_loc: torch.Tensor
    history_valid: torch.Tensor
    # Window row each history slot copies from (zero_row when invalid); every
    # layer reads the same rows, so the layout computes them once.
    history_src: torch.Tensor
    commit_mask: torch.Tensor
    size: int
    # Rows address the ring itself (indices / write_loc are ring rows); no workspace.
    direct: bool = False

    def leading_rows(self, num_rows: int) -> "WindowLayout":
        """The layout of the live queries; a prefill CUDA graph pads the rest."""
        if num_rows == self.pos.numel():
            return self
        return msgspec.structs.replace(
            self,
            req=self.req[:num_rows],
            pos=self.pos[:num_rows],
            write_loc=self.write_loc[:num_rows],
            indices=self.indices[:num_rows],
            lengths=self.lengths[:num_rows],
            commit_mask=self.commit_mask[:num_rows],
        )

    def copy_(self, other: "WindowLayout") -> None:
        # Captured copy kernels read these tensors by address, so a graph replay
        # must refresh their contents in place, not rebind the object.
        assert self.size == other.size, (self.size, other.size)
        self.req.copy_(other.req)
        self.pos.copy_(other.pos)
        self.write_loc.copy_(other.write_loc)
        self.indices.copy_(other.indices)
        self.lengths.copy_(other.lengths)
        self.history_req.copy_(other.history_req)
        self.history_pos.copy_(other.history_pos)
        self.history_loc.copy_(other.history_loc)
        self.history_valid.copy_(other.history_valid)
        self.history_src.copy_(other.history_src)
        self.commit_mask.copy_(other.commit_mask)


def _first_row_offsets(
    req: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    n = req.numel()
    offset = torch.arange(n, device=req.device)
    starts = torch.ones(n, dtype=torch.bool, device=req.device)
    starts[1:] = req[1:] != req[:-1]
    group = starts.cumsum(0) - 1
    group_first = torch.cummax(torch.where(starts, offset, 0), dim=0).values
    ends = torch.ones(n, dtype=torch.bool, device=req.device)
    ends[:-1] = starts[1:]
    group_last = torch.cummin(
        torch.where(ends, offset, n - 1).flip(0), dim=0
    ).values.flip(0)
    return group, group_first, group_last


def window_layout(
    req,
    pos,
    *,
    zero_row: int,
    window: int = 128,
    capacity: int = 256,
    floor: Optional[torch.Tensor] = None,
    num_groups: Optional[int] = None,
    padded_rows: Optional[int] = None,
):
    """padded_rows is set for the prefill CUDA graph, which pads the layout to that
    many query rows past the live ones in req and pos."""
    n = pos.numel()
    if n == 0:
        raise ValueError("request-window layout needs at least one query")
    if not _is_hip and req.device.type in ("cuda", "npu"):
        from sglang.kernels.ops.kvcache.dsv41_window_layout import build_window_layout

        group, first, last = _first_row_offsets(req)
        if (
            num_groups is not None
            and resolve_level() >= InvariantCheckLevel.WARN
            and not is_device_stream_capturing(req.device)
        ):
            expect(_WINDOW_GROUPS_FIT, group[-1:] < num_groups, msg="request runs")
        return WindowLayout(
            **build_window_layout(
                req,
                pos,
                group,
                first,
                last,
                zero_row=zero_row,
                window=window,
                capacity=capacity,
                floor=floor,
                num_groups=num_groups,
                padded_rows=padded_rows,
            )
        )
    req = req.to(torch.int64)
    pos = pos.to(torch.int64)
    device = pos.device
    groups = n if num_groups is None else int(num_groups)
    offset = torch.arange(n, device=device)
    group, group_first, group_last = _first_row_offsets(req)
    first_pos = pos - (offset - group_first)
    history_rows = groups * window

    write_loc = (history_rows + offset).to(torch.int32)
    lookback = torch.arange(window, device=device)
    seen_pos = pos[:, None] - lookback
    old = seen_pos < first_pos[:, None]
    old_loc = group[:, None] * window + (seen_pos - (first_pos[:, None] - window))
    new_loc = history_rows + group_first[:, None] + seen_pos - first_pos[:, None]
    valid = seen_pos >= 0
    if floor is not None:
        floor = floor.to(torch.int64)
        valid &= seen_pos >= floor[:, None]
    indices = torch.where(valid, torch.where(old, old_loc, new_loc), -1).to(torch.int32)
    lengths = valid.sum(-1).to(torch.int32)

    g_req = torch.zeros(groups, dtype=torch.int64, device=device).scatter_(
        0, group, req
    )
    g_first = torch.zeros(groups, dtype=torch.int64, device=device).scatter_(
        0, group, first_pos
    )
    g_live = torch.zeros(groups, dtype=torch.bool, device=device).scatter_(
        0, group, torch.ones_like(group, dtype=torch.bool)
    )
    history_pos = (g_first[:, None] - window + lookback[None, :]).flatten()
    history_valid = (history_pos >= 0) & g_live.repeat_interleave(window)
    if floor is not None:
        g_floor = torch.zeros(groups, dtype=torch.int64, device=device).scatter_(
            0, group, floor
        )
        history_valid &= history_pos >= g_floor.repeat_interleave(window)
    history_req = g_req.repeat_interleave(window)
    history_loc = torch.arange(history_rows, device=device)
    history_src = torch.where(
        history_valid, history_req * capacity + history_pos % capacity, zero_row
    )

    commit_mask = (group_last - offset) < capacity
    if padded_rows is not None and padded_rows > n:
        # Padding rows write the workspace past the live rows and commit nowhere.
        padding = padded_rows - n
        zeros = req.new_zeros(padding)
        req, pos = torch.cat([req, zeros]), torch.cat([pos, zeros])
        write_loc = torch.cat(
            [
                write_loc,
                torch.arange(
                    history_rows + n,
                    history_rows + padded_rows,
                    dtype=torch.int32,
                    device=device,
                ),
            ]
        )
        indices = torch.cat([indices, indices.new_full((padding, window), -1)])
        lengths = torch.cat([lengths, lengths.new_zeros(padding)])
        commit_mask = torch.cat([commit_mask, commit_mask.new_zeros(padding)])
        n = padded_rows
    return WindowLayout(
        req,
        pos,
        write_loc,
        indices,
        lengths,
        history_req,
        history_pos,
        history_loc,
        history_valid,
        history_src,
        commit_mask,
        history_rows + n,
    )


def direct_window_layout(
    req,
    pos,
    *,
    capacity: int,
    window: int = 128,
    floor: Optional[torch.Tensor] = None,
):
    """Window layout over the per-request ring (row ``req * capacity + pos % capacity``).

    Only for forwards whose rows are each request's newest positions (decode,
    target-verify): with ``capacity >= window + rows_per_request - 1`` a row this
    forward writes never aliases a row another of its queries still reads, so the
    store can land in the ring before attention."""
    n = pos.numel()
    if n == 0:
        raise ValueError("request-window layout needs at least one query")
    req = req.to(torch.int64)
    pos = pos.to(torch.int64)
    device = pos.device
    seen_pos = pos[:, None] - torch.arange(window, device=device)
    valid = seen_pos >= 0
    if floor is not None:
        valid &= seen_pos >= floor.to(torch.int64)[:, None]
    indices = torch.where(valid, req[:, None] * capacity + seen_pos % capacity, -1).to(
        torch.int32
    )
    lengths = valid.sum(-1).to(torch.int32)
    write_loc = (req * capacity + pos % capacity).to(torch.int32)
    empty = torch.empty(0, dtype=torch.int64, device=device)
    no_rows = torch.empty(0, dtype=torch.bool, device=device)
    return WindowLayout(
        req,
        pos,
        write_loc,
        indices,
        lengths,
        empty,
        empty,
        empty,
        no_rows,
        empty,
        no_rows,
        0,
        direct=True,
    )


def copy_packed_tokens(src, dst, src_loc, dst_loc, *, page_size, layout=KVLayout.V4):
    """Move tokens between paged buffers of ``layout``: a data row and a scale row."""
    if not src_loc.numel():
        return
    copy_packed_rows(src, dst, src_loc, dst_loc, page_size=page_size, layout=layout)


class PackedWindowView(msgspec.Struct, frozen=True, kw_only=True):
    """Nonallocating view of packed pages consumed by attention and PD."""

    size: int
    page_size: int
    kv_layout: KVLayout
    dtype: torch.dtype
    kv_buffer: tuple[torch.Tensor, ...]
    flat_row_bytes: Optional[int] = None

    @property
    def kv_cache_total_dim(self) -> int:
        """Packed bytes per token in the attention kernel's paged view."""
        return self.flat_row_bytes or self.kv_layout.bytes_per_token


class RequestWindowSpec(msgspec.Struct, frozen=True, kw_only=True):
    """Request-owned ring and fixed workspace extents, including padding pages."""

    num_slots: int
    layers: int
    page_size: int
    capacity: int
    workspace_rows: int
    kv_layout: KVLayout
    # Flat pages have model-dependent row widths and no padding between pages.
    flat_row_bytes: Optional[int] = None

    @property
    def page_bytes(self) -> int:
        if self.flat_row_bytes is not None:
            return self.flat_row_bytes * self.page_size
        return self.kv_layout.page_bytes(self.page_size)

    def __post_init__(self):
        if (
            min(
                self.num_slots,
                self.layers,
                self.page_size,
                self.capacity,
                self.workspace_rows,
            )
            < 1
        ):
            raise ValueError("request-window extents must be positive")
        if self.flat_row_bytes is not None and self.flat_row_bytes < 1:
            raise ValueError("flat row width must be positive")
        if self.capacity % self.page_size or self.workspace_rows % self.page_size:
            raise ValueError("request-window extents must contain whole pages")

    @property
    def state_pages(self):
        # The historical state pool reserves a dummy page in its requested size
        # and another in the backing. PD page numbering includes both.
        return self.num_slots * self.capacity // self.page_size + 2

    @property
    def tag_rows(self):
        return self.num_slots * self.capacity + self.page_size

    @property
    def workspace_pages(self):
        return self.workspace_rows // self.page_size + 1

    @property
    def nbytes(self):
        return (
            self.layers * self.state_pages + self.workspace_pages
        ) * self.page_bytes + self.layers * self.tag_rows * 8

    @classmethod
    def create(
        cls,
        *,
        num_slots,
        layers,
        page_size,
        capacity,
        workspace_rows,
        kv_layout,
        flat_row_bytes=None,
    ):
        return cls(
            num_slots=num_slots,
            layers=layers,
            page_size=page_size,
            capacity=-(-capacity // page_size) * page_size,
            workspace_rows=-(-workspace_rows // page_size) * page_size,
            kv_layout=kv_layout,
            flat_row_bytes=flat_row_bytes,
        )


def request_window_workspace_rows(
    num_slots: int, window: int, draft_tokens: int
) -> int:
    from sglang.srt.layers.dp_attention import get_cuda_graph_max_batch_size
    from sglang.srt.model_executor.cuda_graph_config import Backend
    from sglang.srt.runtime_context import get_exec, get_schedule

    graph_config = get_exec().graph.cuda_graph_config
    prefill = graph_config.prefill if graph_config is not None else None
    graph_rows = (
        get_cuda_graph_max_batch_size(max(prefill.bs))
        if prefill is not None and prefill.backend == Backend.BREAKABLE and prefill.bs
        else 0
    )
    return (num_slots + 1) * window + max(
        get_schedule().chunked_prefill_size or 0,
        graph_rows,
        (num_slots + 1) * (1 + draft_tokens),
    )


class RequestWindow:
    def __init__(self, spec: RequestWindowSpec, *, state, tags, workspace):
        self.spec = spec
        self.capacity = spec.capacity
        self.page_size = spec.page_size
        self.num_slots = spec.num_slots
        self.rows = spec.num_slots * spec.capacity
        self.state = state
        self.zero_row = self.rows
        self.sink_row = self.rows + 1
        if tags.shape != (spec.layers, spec.tag_rows):
            raise ValueError("request-window tags do not match the declared extent")
        self.tags = tags
        self.workspace = workspace
        # Attention may use typed views while PD exports the original packed pages.
        self._state_buffers = state.kv_buffer
        self._workspace_buffer = workspace.kv_buffer[0]
        self.layout = None
        self.prepared = None
        self._idle_layout = None
        self._tags_layout = None
        self._tags_layer = -1

    def row_loc(self, slots, positions):
        return slots * self.capacity + positions % self.capacity

    def page_indices(self, slot: int, start: int, end: int):
        assert start % self.page_size == 0, (start, self.page_size)
        if end <= start:
            return np.empty(0, dtype=np.int32)
        positions = np.arange(start, end, self.page_size, dtype=np.int64)
        # capacity is whole pages, so a page's rows keep a paged pool's offsets
        # and pair with decode's paged SWA pages one for one.
        return (self.row_loc(slot, positions) // self.page_size).astype(np.int32)

    def reset(self, slots):
        loc = slots.to(torch.int64)[:, None] * self.capacity + torch.arange(
            self.capacity, device=slots.device
        )
        # index_fill_ stays on the device; a scalar index_put waits for the stream.
        self.tags.index_fill_(1, loc.flatten(), -1)
        self.prepared = None

    def activate(self, layout):
        if self.layout is layout:
            return
        if self.workspace.size < layout.size:
            # Captured graphs hold the workspace address; growing it strands them.
            raise RuntimeError(
                f"request-window workspace too small: {self.workspace.size} rows "
                f"for a layout of {layout.size}"
            )
        self.layout = layout
        self.prepared = None

    def activate_idle(self, num_rows: int) -> torch.Tensor:
        """Activate a layout for an idle forward, whose attention metadata is
        stale or unset. Its rows write the workspace past an empty history, and
        an idle forward never commits them."""
        layout = self._idle_layout
        if layout is None or layout.pos.numel() != num_rows:
            zeros = torch.zeros(num_rows, dtype=torch.int64, device=self.tags.device)
            layout = window_layout(
                zeros,
                zeros,
                zero_row=self.zero_row,
                capacity=self.capacity,
                num_groups=1,
            )
            self._idle_layout = layout
        self.activate(layout)
        return layout.write_loc

    def initialize_dummy_history(self):
        layout = self.layout
        self.tags.fill_(-1)
        for buf in self.state.kv_buffer:
            buf.zero_()
        # Empty groups must write the zero row, not overwrite live tags in slot 0.
        if layout.history_src.numel():
            self.tags[:, layout.history_src.to(torch.int64)] = layout.history_pos
        self.prepared = None

    def buffer(self, layer):
        if self.layout is not None and self.layout.direct:
            return self._state_buffers[layer]
        # The runner's capture scope includes eager warmups before CUDA capture
        # starts, so the phase is part of the key: leaving the scope revalidates.
        in_capture = get_is_capture_mode() or is_device_stream_capturing(
            self.tags.device
        )
        prepared_key = (layer, in_capture)
        if self.prepared != prepared_key:
            layout = self.layout
            if layout is None:
                raise RuntimeError("request-window metadata was not activated")
            src = layout.history_src
            if src.numel():
                if not in_capture and resolve_level() >= InvariantCheckLevel.WARN:
                    expect(
                        _SWA_HISTORY_PRESENT,
                        (self.tags[layer, src] == layout.history_pos)
                        | ~layout.history_valid,
                        msg="replay or window ownership is invalid",
                    )
                self._copy_history(layer, layout)
            self.prepared = prepared_key
        return self._workspace_buffer

    def _copy_history(self, layer: int, layout: WindowLayout) -> None:
        copy_packed_tokens(
            self.state.kv_buffer[layer],
            self.workspace.kv_buffer[0],
            layout.history_src,
            layout.history_loc,
            page_size=self.page_size,
            layout=self.state.kv_layout,
        )

    def commit(self, layer):
        layout = self.layout
        if layout is not None and layout.direct:
            # The store already wrote the ring. Every layer gets the same rows, so
            # one tag update at the forward's first layer covers all of them.
            if self._tags_layout is not layout or layer <= self._tags_layer:
                self.tags[:, layout.write_loc.to(torch.int64)] = layout.pos
                self._tags_layout = layout
            self._tags_layer = layer
            return
        commit_packed_rows(
            self.buffer(layer),
            self.state.kv_buffer[layer],
            self.tags[layer],
            layout,
            page_size=self.page_size,
            capacity=self.capacity,
            layout=self.state.kv_layout,
        )
