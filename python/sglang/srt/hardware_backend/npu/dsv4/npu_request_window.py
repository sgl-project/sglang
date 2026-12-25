"""Row-style request-window storage and metadata for Ascend 950 bounded replay."""

import functools
import logging
from enum import Enum
from types import SimpleNamespace
from typing import Optional

import msgspec
import torch
from typing_extensions import override

from sglang.kernels.ops.kvcache.dsv4_request_window_copy import commit_packed_rows
from sglang.srt.hardware_backend.npu.dsv4.ring_layout import (
    identity_page_table,
    ring_page_table,
)
from sglang.srt.mem_cache.dsv41_request_window import (
    RequestWindow,
    RequestWindowSpec,
    WindowLayout,
    window_layout,
)
from sglang.srt.mem_cache.kv.memory.request_window import RequestWindowMemory
from sglang.srt.speculative.ragged_verify import ragged_verify_token_rows
from sglang.srt.utils.common import ceil_div
from sglang.srt.utils.device import async_h2d, rows_where


class WindowAddressMode(Enum):
    """Where one pool's Decode/Verify SWA rows live.

    ``STAGED`` keeps the historical contract: prefill stages request history
    through the shared workspace; decode/verify may still bind the direct
    request-local ring layout. ``RING`` additionally lets every Decode/Verify
    bucket resolve straight into the persistent ring when its window and draft
    block fit without aliasing, so no step touches the workspace. The mode is
    fixed for the pool's lifetime, while an individual graph bucket may fall
    back to ``STAGED`` when its write block does not fit (see
    ``NPURequestWindowController``).
    """

    STAGED = "staged"
    RING = "ring"


class NPUWindowLayout(WindowLayout, frozen=True, kw_only=True):
    """A5 window metadata for staged prefill rows or direct ring access."""

    page_table: torch.Tensor
    # Empty for fused commits, otherwise (workspace rows, ring rows, positions).
    commit_rows: tuple[torch.Tensor, ...] = ()

    def bind(self, fm) -> None:
        # Graph refresh writes into this layout, so every metadata tensor must alias it.
        fm.request_window_layout = self
        fm.swa_loc = self.write_loc
        fm.dsv41_win_sparse_indices = self.indices.unsqueeze(1)
        fm.dsv41_win_topk_length = self.lengths.unsqueeze(1)
        fm.swa_page_table = self.page_table

    @override
    def copy_(self, other: WindowLayout) -> None:
        # A ring layout has no workspace addresses or stage plan; copying one here
        # would silently bind staged row indices to the persistent ring.
        assert not isinstance(other, NPURingWindowLayout), type(other)
        if (
            not isinstance(other, NPUWindowLayout)
            or self.size != other.size
            or self.direct != other.direct
            or self.page_table.shape != other.page_table.shape
            or self.indices.shape != other.indices.shape
        ):
            raise ValueError("request-window graph geometry must stay fixed")
        if len(self.commit_rows) != len(other.commit_rows) or (
            self.commit_rows and self.commit_rows[0].shape != other.commit_rows[0].shape
        ):
            raise ValueError("request-window commit geometry must stay fixed")
        super().copy_(other)
        if self.direct:
            self.page_table.copy_(other.page_table)
        for dst, src in zip(self.commit_rows, other.commit_rows):
            dst.copy_(src)


class NPURingWindowLayout(msgspec.Struct, frozen=True, kw_only=True):
    """Decode/Verify rows resolved straight into the persistent SWA ring.

    No history plan, commit plan or workspace address exists here, so nothing
    downstream can stage a copy for this bucket even by accident. ``base`` and
    ``group_pages`` describe the bucket's informational ring pages and stay
    fixed per batch width; FlashMLA reads ``indices`` directly.
    """

    req: torch.Tensor
    pos: torch.Tensor
    indices: torch.Tensor
    lengths: torch.Tensor
    write_loc: torch.Tensor
    kv_lens: torch.Tensor
    base: torch.Tensor
    group_pages: torch.Tensor
    group_pages_max: int
    size: int

    def bind(self, fm, page_table: torch.Tensor) -> None:
        fm.request_window_layout = self
        fm.swa_loc = self.write_loc
        fm.dsv41_win_sparse_indices = self.indices.unsqueeze(1)
        fm.dsv41_win_topk_length = self.lengths.unsqueeze(1)
        fm.dsv41_window_kv_lens = self.kv_lens
        fm.swa_page_table = page_table

    def copy_(self, other: "NPURingWindowLayout") -> None:
        # Captured refresh kernels read these tensors by address, so replay must
        # rewrite their contents, never rebind the object. A staged layout's
        # indices name workspace rows; copying them here would point the graph
        # at the workspace through the ring's buffers.
        assert isinstance(other, NPURingWindowLayout), type(other)
        assert self.size == other.size, (self.size, other.size)
        for name in ("req", "pos", "indices", "lengths", "write_loc", "kv_lens"):
            getattr(self, name).copy_(getattr(other, name))


def _zero_pad(t: torch.Tensor, rows: int) -> torch.Tensor:
    if t.numel() >= rows:
        return t
    return torch.cat((t, t.new_zeros(rows - t.numel())))


def _cpu_max(values, rows: int) -> int:
    """Largest of the first ``rows`` host values (``None`` and empty are 0)."""
    if values is None:
        return 0
    values = values[:rows]
    if torch.is_tensor(values):
        return int(values.max()) if values.numel() else 0
    values = list(values)
    return max(values) if values else 0


def token_live_rows(forward_batch, rows: int, raw_bs: int, page_size: int, device):
    """Per-token validity of a replay block's KV slots; None means idle."""
    if raw_bs <= 0 or forward_batch.positions.numel() < rows:
        return None
    loc = forward_batch.out_cache_loc.reshape(-1)
    if loc.numel() >= rows:
        return loc[:rows] >= page_size
    live = torch.zeros(rows, dtype=torch.bool, device=device)
    if loc.numel():
        live[: loc.numel()] = loc >= page_size
    return live


def npu_workspace_rows(shared_rows: int, *, num_slots: int, page_size: int) -> int:
    """Reserve one alignment page per request in the shared workspace."""
    return int(shared_rows) + int(num_slots) * int(page_size)


def dsv41_request_window_spec(
    *,
    num_slots: int,
    layers: int,
    page_size: int,
    capacity: int,
    workspace_rows: int,
    row_dim: int,
    row_dtype: torch.dtype,
    kv_layout=None,
) -> RequestWindowSpec:
    """The one spec both the pool allocation and the memory budget derive from."""
    row_bytes = int(row_dim) * row_dtype.itemsize
    if kv_layout is None:
        from sglang.srt.hardware_backend.npu.dsv4.dsv4_kv_layout import (
            NPUDSV4KVLayout,
        )

        kv_layout = (
            NPUDSV4KVLayout.V41_BF16
            if row_dtype == torch.bfloat16
            else NPUDSV4KVLayout.V41_SWA_FP8
        )
    return RequestWindowSpec.create(
        num_slots=num_slots,
        layers=layers,
        page_size=page_size,
        capacity=capacity,
        workspace_rows=npu_workspace_rows(
            workspace_rows, num_slots=num_slots, page_size=page_size
        ),
        kv_layout=kv_layout,
        flat_row_bytes=row_bytes,
    )


class NPURequestWindow(RequestWindow):
    """Device-only A5 request window with staged prefill and direct ring steps."""

    @override
    def __init__(
        self,
        spec: RequestWindowSpec,
        *,
        state,
        tags,
        workspace,
        address_mode: WindowAddressMode = WindowAddressMode.STAGED,
    ):
        super().__init__(spec, state=state, tags=tags, workspace=workspace)
        # Commit sees one byte row per logical page, with no separate scale plane.
        width = state.kv_cache_total_dim
        self._commit_layout = SimpleNamespace(
            data_bytes=width,
            scale_bytes=0,
            bytes_per_token=width,
            row_addressing=lambda _: (width, width, width),
        )
        self._state_bytes = tuple(buf.view(-1, width) for buf in state.kv_buffer)
        self._workspace_bytes = workspace.kv_buffer[0].view(-1, width)
        self._state_buffers = tuple(buf.view(state.dtype) for buf in self._state_bytes)
        self._workspace_buffer = self._workspace_bytes.view(workspace.dtype)
        self._ring_page_pattern = torch.arange(
            self.capacity // self.page_size, dtype=torch.int32, device=tags.device
        )
        self._lookback_cache: dict[tuple[int, torch.device], torch.Tensor] = {}
        self.address_mode = address_mode
        # The A3 BF16 operator requires each request's staged KV to be contiguous.
        self.segmented = state.dtype == torch.bfloat16
        # Ring page geometry is constant per batch width; cache it alongside the
        # layout geometry so replay rebuilds skip host packing.
        self._ring_geometry: dict[tuple, tuple] = {}
        self._ring_pages: dict[int, tuple[torch.Tensor, torch.Tensor, int]] = {}

    @property
    def is_ring_layout(self) -> bool:
        """Whether the active layout addresses the persistent ring rows."""
        layout = self.layout
        return isinstance(layout, NPURingWindowLayout) or bool(
            isinstance(layout, NPUWindowLayout) and layout.direct
        )

    @override
    def activate(self, layout) -> None:
        if self.layout is layout:
            return
        if not isinstance(layout, NPURingWindowLayout) and (
            self.workspace.size < layout.size
        ):
            # Captured graphs hold the workspace address; growing it strands them.
            raise RuntimeError(
                f"request-window workspace too small: {self.workspace.size} rows "
                f"for a layout of {layout.size}"
            )
        self.layout = layout
        self.prepared = None

    def build_extend_layout(
        self,
        req,
        positions,
        *,
        counts,
        window: int,
        floor=None,
    ) -> NPUWindowLayout:
        pos = positions.reshape(-1).to(torch.int64)
        rows = pos.numel()
        device = pos.device
        slots = req.reshape(-1).to(device=device, dtype=torch.int64)
        bs = slots.numel()
        host_counts = isinstance(counts, (list, tuple))
        if host_counts:
            total = sum(counts)
            if total != rows:
                raise ValueError(
                    f"request-window lengths describe {total} rows for {rows} positions"
                )
            counts_t = async_h2d(counts, dtype=torch.int64, device=device)
        else:
            counts_t = torch.as_tensor(
                counts, dtype=torch.int64, device=device
            ).reshape(-1)
        if counts_t.numel() != bs:
            raise ValueError(
                f"request-window lengths describe {counts_t.numel()} requests "
                f"for {bs} request slots"
            )
        row_req = slots.clamp(0, self.num_slots - 1).repeat_interleave(
            counts_t, output_size=rows
        )
        shared = window_layout(
            row_req,
            pos,
            zero_row=self.zero_row,
            window=window,
            capacity=self.capacity,
            floor=floor,
            num_groups=bs,
        )
        commit_rows = ()
        # Above 8K rows on Ascend 950, compact writes avoid scanning every query per layer.
        if pos.is_cpu or (host_counts and rows > 8192):
            keep = shared.commit_mask
            if not pos.is_cpu:
                keep = rows_where(keep, sum(min(n, self.capacity) for n in counts))
            commit_pos = pos[keep]
            commit_rows = (
                shared.write_loc[keep].long(),
                self.row_loc(row_req[keep], commit_pos),
                commit_pos,
            )
        return NPUWindowLayout(
            **msgspec.structs.asdict(shared),
            page_table=identity_page_table(
                bs, ceil_div(shared.size, self.page_size), device
            ),
            commit_rows=commit_rows,
        )

    def build_direct_layout(
        self,
        req,
        positions,
        *,
        window: int,
        tokens_per_req: Optional[int] = None,
        ragged_layout=None,
        max_rows_per_req: Optional[int] = None,
        live=None,
        raw_bs: Optional[int] = None,
        out: Optional[NPUWindowLayout] = None,
    ) -> NPUWindowLayout:
        pos = positions.reshape(-1).to(torch.int64)
        rows = int(pos.numel())
        if rows == 0:
            raise ValueError("request-window layout needs at least one query")
        device = pos.device
        slots = req.reshape(-1).to(device=device, dtype=torch.int64)
        bs = int(slots.numel())
        live_rows = (
            live.reshape(-1)[:rows].to(device=device, dtype=torch.bool)
            if live is not None
            else None
        )
        if ragged_layout is not None:
            verify_lens = ragged_layout.verify_lens
            if verify_lens.numel() != bs:
                raise ValueError(
                    f"request-window lengths describe {verify_lens.numel()} requests "
                    f"for {bs} request slots"
                )
            owner = ragged_verify_token_rows(ragged_layout, rows).to(
                device=device, dtype=torch.int64
            )
            if raw_bs is not None:
                # Ragged padding maps to owner bs, including unused bucket rows.
                in_prefix = owner < raw_bs
                if live_rows is not None:
                    in_prefix &= live_rows
                live_rows = in_prefix
            row_req = slots[owner.clamp_max(bs - 1)]
            live_req = (
                torch.zeros(bs + 1, dtype=torch.int32, device=device).scatter_add_(
                    0, owner.clamp_max(bs), live_rows.to(torch.int32)
                )[:bs]
                > 0
                if live_rows is not None
                else None
            )
            if max_rows_per_req is not None:
                req_max = int(max_rows_per_req)
            elif ragged_layout.cap is not None:
                req_max = int(ragged_layout.cap)
            else:
                req_max = int(verify_lens.max())
        elif tokens_per_req is not None:
            width = int(tokens_per_req)
            if bs * width != rows:
                raise ValueError(
                    f"request-window lengths describe {bs * width} rows "
                    f"for {rows} positions"
                )
            row_req, live_req = slots, live_rows
            if width != 1:
                row_req = slots.repeat_interleave(width, output_size=rows)
                if live_rows is not None:
                    live_req = live_rows.reshape(bs, width).any(dim=1)
            req_max = width if max_rows_per_req is None else int(max_rows_per_req)
        else:
            raise ValueError(
                "direct request-window layout needs tokens_per_req or ragged_layout"
            )

        # New writes must not overwrite history needed by the first query.
        if self.capacity < window + req_max - 1:
            raise ValueError(
                f"direct request-window capacity {self.capacity} is too small for "
                f"window {window} and {req_max} rows per request"
            )

        pattern = self._ring_page_pattern
        if live_rows is None:
            live_rows = torch.ones(rows, dtype=torch.bool, device=device)
        if out is None:
            empty = pos.new_empty(0)
            out = NPUWindowLayout(
                req=row_req,
                pos=pos,
                write_loc=pattern.new_empty(rows),
                indices=pattern.new_empty((rows, window)),
                lengths=pattern.new_empty(rows),
                history_req=empty,
                history_pos=empty,
                history_loc=empty,
                history_valid=live_rows.new_empty(0),
                history_src=empty,
                commit_mask=live_rows,
                size=0,
                direct=True,
                page_table=pattern.new_empty((bs, pattern.numel())),
            )
        else:
            if (
                not out.direct
                or out.indices.shape != (rows, window)
                or out.page_table.shape != (bs, pattern.numel())
            ):
                raise ValueError("request-window graph geometry must stay fixed")
            # The graph owns the input addresses and all four output buffers.
            out.req.copy_(row_req)
            out.pos.copy_(pos)
            out.commit_mask.copy_(live_rows)

        # A5 resolves request-local sparse indices through the ring page table.
        lookback = self._lookback_cache.get((window, device))
        if lookback is None:
            lookback = torch.arange(window, dtype=torch.int64, device=device)
            self._lookback_cache[(window, device)] = lookback
        seen_pos = pos[:, None] - lookback[None, :]
        valid = (seen_pos >= 0) & live_rows[:, None]
        torch.remainder(seen_pos, self.capacity, out=out.indices)
        out.indices.masked_fill_(~valid, -1)
        torch.sum(valid, dim=-1, dtype=torch.int32, out=out.lengths)
        torch.add(
            pos % self.capacity,
            row_req.clamp(0, self.num_slots - 1),
            alpha=self.capacity,
            out=out.write_loc,
        )
        out.write_loc.masked_fill_(~live_rows, self.sink_row)
        if live_req is not None:
            slots = torch.where(live_req, slots, 0)
        ring_page_table(
            slots.clamp(0, self.num_slots - 1),
            pattern.numel(),
            pattern=pattern,
            out=out.page_table,
        )
        return out

    def _ring_page_geometry(self, batch_size: int):
        """Constant per-width ring page geometry for the shared metadata contract.

        FlashMLA reads explicit flat rows (``block_table=None``), so the table
        is informational and must stay fixed per bucket: capture binds it once
        and never refreshes it. It keeps the staged path's zero base.
        """
        cached = self._ring_pages.get(batch_size)
        if cached is None:
            device = self.tags.device
            pages_per_req = self.capacity // self.page_size
            base = torch.zeros(batch_size, dtype=torch.int64, device=device)
            group_pages = torch.full(
                (batch_size,), pages_per_req, dtype=torch.int64, device=device
            )
            cached = (base, group_pages, pages_per_req)
            self._ring_pages[batch_size] = cached
        return cached

    def _ring_layout_geometry(self, counts: torch.Tensor, window: int):
        key = (tuple(counts.tolist()), int(window))
        geometry = self._ring_geometry.get(key)
        if geometry is None:
            device = self.tags.device
            counts_d = counts.to(device=device)
            groups = int(counts_d.numel())
            starts = counts_d.cumsum(0) - counts_d
            active = torch.nonzero(counts_d, as_tuple=True)[0]
            owner = torch.repeat_interleave(
                torch.arange(groups, dtype=torch.int64, device=device), counts_d
            )
            first_rows = starts[active]
            size = int(active.numel()) * int(window) + int(owner.numel())
            geometry = (
                owner,
                first_rows,
                counts_d.to(torch.int32),
                size,
            )
            self._ring_geometry[key] = geometry
        return geometry

    def build_ring_layout(
        self,
        req,
        positions,
        *,
        extend_lens_cpu,
        window,
        live=None,
    ) -> NPURingWindowLayout:
        """Resolve one Decode/Verify bucket directly into the persistent ring.

        Every query reads at most W-1 preceding rows and, on Verify, the block's
        own W..W+T-1 rows; the caller only admits a bucket whose ring holds both
        without aliasing. Padded rows park on the sink so a fully padded replay
        never rewrites a live request's ring.
        """
        counts = torch.as_tensor(extend_lens_cpu, dtype=torch.int64, device="cpu")
        rows = positions.numel()
        if rows == 0:
            raise ValueError("request-window layout needs at least one query")
        if counts.numel() != req.numel():
            raise ValueError(
                f"request-window lengths describe {counts.numel()} requests for "
                f"{req.numel()} request slots"
            )
        if int(counts.sum()) != rows:
            raise ValueError(
                f"request-window lengths describe {int(counts.sum())} rows for "
                f"{rows} positions"
            )
        # Decode/Verify blocks are uniform; a ragged block would need its own
        # floor per row and belongs on the staged path.
        if int(counts.min()) != int(counts.max()):
            raise ValueError(
                "ring window layouts need uniform per-request row counts, got "
                f"{sorted(set(counts.tolist()))}"
            )
        owner, first_rows, kv_lens, size = self._ring_layout_geometry(
            counts, int(window)
        )
        device = positions.device
        slots = req.reshape(-1).to(device=device, dtype=torch.int64)
        row_req = slots[owner]
        pos = positions.reshape(-1).to(torch.int64)
        active = (
            torch.ones_like(pos, dtype=torch.bool)
            if live is None
            else live.reshape(-1).to(device=device, dtype=torch.bool)
        )
        # The block's first query may see at most W-1 preceding rows; later
        # queries add their own row, so the floor is per request, not per row.
        floor = (pos[first_rows] - (window - 1)).clamp_min(0)[owner]
        lengths = torch.where(active, (pos - floor + 1).clamp(0, window), 0)
        ring_base = row_req * self.capacity
        offset = pos.remainder(self.capacity)
        write_loc = torch.where(active, ring_base + offset, self.sink_row)
        # capacity >= window: one lookback can wrap around the ring at most once.
        lookback = torch.arange(window, device=pos.device)
        delta = offset[:, None] - lookback
        read = ring_base[:, None] + torch.where(
            delta < 0, delta + self.capacity, delta
        )
        indices = torch.where(
            lookback < lengths[:, None], read, -1
        ).to(torch.int32)
        base, group_pages, pages_per_req = self._ring_page_geometry(counts.numel())
        return NPURingWindowLayout(
            req=row_req,
            pos=pos,
            indices=indices,
            lengths=lengths.to(torch.int32),
            write_loc=write_loc.to(torch.int32),
            kv_lens=kv_lens,
            base=base,
            group_pages=group_pages,
            group_pages_max=pages_per_req,
            size=size,
        )

    @override
    def activate_idle(self, num_rows: int) -> torch.Tensor:
        """Idle rows write the sink and read the zero row, never a request ring."""
        if self.address_mode is not WindowAddressMode.RING or self.segmented:
            return super().activate_idle(num_rows)
        layout = self._idle_layout
        if layout is None or layout.pos.numel() != num_rows:
            device = self.tags.device
            zeros = torch.zeros(num_rows, dtype=torch.int64, device=device)
            base, group_pages, pages_per_req = self._ring_page_geometry(num_rows)
            layout = NPURingWindowLayout(
                req=zeros,
                pos=zeros,
                # One column: an idle forward runs no window attention, and a
                # zero-length request already reads nothing.
                indices=torch.full(
                    (num_rows, 1), self.zero_row, dtype=torch.int32, device=device
                ),
                lengths=torch.ones(num_rows, dtype=torch.int32, device=device),
                write_loc=torch.full(
                    (num_rows,), self.sink_row, dtype=torch.int32, device=device
                ),
                kv_lens=torch.zeros(1, dtype=torch.int32, device=device),
                base=base,
                group_pages=group_pages,
                group_pages_max=pages_per_req,
                size=num_rows,
            )
            self._idle_layout = layout
        self.activate(layout)
        return layout.write_loc

    @override
    def initialize_dummy_history(self) -> None:
        if isinstance(self.layout, NPURingWindowLayout):
            self.tags.fill_(-1)
            for buf in self.state.kv_buffer:
                buf.zero_()
            self.prepared = None
            return
        super().initialize_dummy_history()

    @override
    def buffer(self, layer):
        if isinstance(self.layout, NPURingWindowLayout):
            # The layout addresses the persistent ring rows; the KV writer and
            # the attention kernels both use it in place.
            return self._state_buffers[layer]
        return super().buffer(layer)

    @override
    def _copy_history(self, layer: int, layout: WindowLayout) -> None:
        # Both layout builders put history in a contiguous workspace prefix.
        src = layout.history_src
        torch.index_select(
            self._state_bytes[layer], 0, src, out=self._workspace_bytes[: src.numel()]
        )

    @override
    def commit(self, layer: int) -> None:
        layout = self.layout
        if isinstance(layout, NPURingWindowLayout):
            # The KV writer already stored the rows in the persistent ring.
            return
        if not isinstance(layout, NPUWindowLayout):
            raise RuntimeError("request-window commit needs an active NPU layout")
        if layout.direct:
            # All layers write the same ring rows. Refresh their tags once per step.
            if self._tags_layout is not layout or layer <= self._tags_layer:
                self.tags.index_copy_(
                    1,
                    layout.write_loc.to(torch.int64),
                    layout.pos.unsqueeze(0).expand(self.tags.shape[0], -1),
                )
                self._tags_layout = layout
            self._tags_layer = layer
            return
        if layout.commit_rows:
            src, dst, pos = layout.commit_rows
            self._state_bytes[layer].index_copy_(
                0, dst, self._workspace_bytes.index_select(0, src)
            )
            self.tags[layer].index_copy_(0, dst, pos)
        else:
            commit_packed_rows(
                self._workspace_bytes,
                self._state_bytes[layer],
                self.tags[layer],
                layout,
                page_size=1,
                capacity=self.capacity,
                layout=self._commit_layout,
            )
        self.prepared = None


class NPURequestWindowMemory(RequestWindowMemory):
    window_cls = NPURequestWindow

    def __init__(
        self,
        spec: RequestWindowSpec,
        *,
        dtype,
        device,
        enable_memory_saver=False,
        address_mode: Optional[WindowAddressMode] = None,
    ):
        # The shared pool builds the spec with the packed-page workspace rows;
        # the NPU row window additionally reserves one alignment page per slot.
        spec = msgspec.structs.replace(
            spec,
            workspace_rows=spec.workspace_rows + spec.num_slots * spec.page_size,
        )
        if address_mode is None:
            from sglang.srt.hardware_backend.npu.dsv4.dsv4_kv_layout import (
                NPUDSV4KVLayout,
            )
            from sglang.srt.hardware_backend.npu.utils import is_npu_arch35

            address_mode = (
                WindowAddressMode.RING
                if spec.kv_layout == NPUDSV4KVLayout.V41_SWA_FP8
                and is_npu_arch35()
                else WindowAddressMode.STAGED
            )
        self.window_cls = functools.partial(
            NPURequestWindow, address_mode=address_mode
        )
        logging.getLogger(__name__).info(
            "DeepSeek-V4 NPU request window: address mode=%s; "
            "capacity=%d rows, page_size=%d",
            address_mode.value,
            spec.capacity,
            spec.page_size,
        )
        super().__init__(
            spec,
            dtype=dtype,
            device=device,
            enable_memory_saver=enable_memory_saver,
        )


class NPURequestWindowController:
    """Bind eager and captured metadata without activating a different window."""

    def __init__(
        self,
        *,
        window: NPURequestWindow,
        page_size: int,
        sliding_window: int,
        device: torch.device,
        graph_tokens_per_req: int,
        graph_metadata=None,
        ring_supported: bool = True,
    ) -> None:
        self.window = window
        self.page_size = page_size
        self.sliding_window = sliding_window
        self.device = device
        # The backend rebinds graph_metadata when graph buffers are built.
        self.graph_metadata = graph_metadata
        self.graph_tokens_per_req = graph_tokens_per_req
        # The pool decides where the SWA rows live; the backend only confirms
        # that its operator consumes explicit row indices. A mismatch would
        # silently stage rows the kernel never reads, so keep it loud.
        address_mode = window.address_mode
        if address_mode is WindowAddressMode.RING and not ring_supported:
            import logging

            logging.getLogger(__name__).warning(
                "DeepSeek-V4.1 NPU SWA window requests ring rows but the "
                "attention backend does not consume explicit indices; "
                "falling back to staged rows"
            )
            address_mode = WindowAddressMode.STAGED
            # Keep the window itself consistent: activate_idle reads
            # window.address_mode, not this controller's copy.
            self.window.address_mode = WindowAddressMode.STAGED
        self.address_mode = address_mode
        self._graph_page_tables: dict[tuple, torch.Tensor] = {}

    @staticmethod
    def _request_slots(forward_batch, bs: int) -> torch.Tensor:
        req = getattr(forward_batch, "req_pool_indices", None)
        if req is None:
            req = forward_batch.req_pool_indices_cpu
        return req.reshape(-1)[:bs]

    def _ring_bucket(self, num_draft: int) -> bool:
        """Whether this bucket can address the ring instead of staging.

        Every query may read the previous W-1 rows, and Verify writes its whole
        block before the first query reads history even if it later rejects the
        suffix. Both ranges must fit in one ring without aliasing.
        """
        return (
            self.address_mode is WindowAddressMode.RING
            and not self.window.segmented
            and self.window.capacity >= self.sliding_window - 1 + num_draft
        )

    def _page_table(self, layout, width: int):
        base_pages = layout.base // self.page_size
        pages_per_req = layout.group_pages.clamp_min(1)
        columns = torch.arange(width, dtype=torch.int64, device=layout.base.device)
        pages = base_pages[:, None] + columns[None, :] % pages_per_req[:, None]
        return torch.where(layout.group_pages[:, None] > 0, pages, 0).to(torch.int32)

    def _max_seq_len(self, fm, forward_batch, rows: int) -> int:
        """Read the largest host-mirrored sequence length, falling back to device."""
        max_seq = _cpu_max(getattr(forward_batch, "seq_lens_cpu", None), rows)
        mirror = getattr(fm, "seq_lens_cpu_int", None)
        max_seq = max(max_seq, _cpu_max(mirror, rows))
        if max_seq > 0:
            return max_seq
        seq_lens = getattr(forward_batch, "seq_lens", None)
        return int(seq_lens.max()) if seq_lens is not None and seq_lens.numel() else 1

    def _cached_page_table(self, layout, width: int) -> torch.Tensor:
        """The window page table is fixed by base/group_pages and the width."""
        key = (
            int(layout.base.numel()),
            layout.base.data_ptr(),
            layout.group_pages.data_ptr(),
            self.device,
            int(width),
        )
        table = self._graph_page_tables.get(key)
        if table is None:
            table = self._page_table(layout, width)
            self._graph_page_tables[key] = table
        return table

    def _graph_table_width(self, layout, minimum: int = 1) -> int:
        metadata = self.graph_metadata
        if callable(metadata):
            metadata = metadata()
        if isinstance(metadata, dict):
            table = metadata.get("swa_page_table")
            if table is not None:
                return int(table.shape[1])
        return max(int(layout.group_pages_max), int(minimum), 1)

    def _extend_layout(self, forward_batch) -> NPUWindowLayout:
        counts = getattr(forward_batch, "extend_seq_lens_cpu", None)
        if counts is None:
            counts = forward_batch.extend_seq_lens
            rows = forward_batch.positions.numel()
        else:
            if torch.is_tensor(counts):
                counts = counts.tolist()
            rows = sum(counts)
        floor = getattr(forward_batch, "encoder_swa_row_floor", None)
        if floor is not None:
            floor = floor.reshape(-1)[:rows].to(device=self.device, dtype=torch.int64)
            floor = _zero_pad(floor, rows)
        return self.window.build_extend_layout(
            self._request_slots(forward_batch, forward_batch.batch_size),
            forward_batch.positions.reshape(-1)[:rows],
            counts=counts,
            floor=floor,
            window=self.sliding_window,
        )

    def _step_layout(
        self,
        forward_batch,
        *,
        bs: int,
        rows: int,
        raw_bs: int,
        width: int,
        ragged_layout,
        is_idle: bool = False,
        out: Optional[NPUWindowLayout] = None,
    ) -> NPUWindowLayout:
        if is_idle or raw_bs <= 0 or forward_batch.positions.numel() < rows:
            req = torch.zeros(bs, dtype=torch.int64, device=self.device)
            positions = torch.zeros(rows, dtype=torch.int64, device=self.device)
            live = torch.zeros(rows, dtype=torch.bool, device=self.device)
        else:
            req = _zero_pad(self._request_slots(forward_batch, bs), bs)
            positions = forward_batch.positions.reshape(-1)[:rows]
            count = rows if ragged_layout is not None else min(rows, raw_bs * width)
            loc = forward_batch.out_cache_loc.reshape(-1)[:count]
            live = _zero_pad(loc >= self.page_size, rows)
        return self.window.build_direct_layout(
            req,
            positions,
            tokens_per_req=width if ragged_layout is None else None,
            ragged_layout=ragged_layout,
            max_rows_per_req=width,
            window=self.sliding_window,
            live=live,
            raw_bs=raw_bs,
            out=out,
        )

    def _ring_step_layout(
        self,
        forward_batch,
        *,
        bs: int,
        rows: int,
        raw_bs: int,
        width: int,
        is_idle: bool = False,
        out: Optional[NPURingWindowLayout] = None,
    ) -> NPURingWindowLayout:
        if is_idle or raw_bs <= 0 or forward_batch.positions.numel() < rows:
            req = torch.zeros(bs, dtype=torch.int64, device=self.device)
            positions = torch.zeros(rows, dtype=torch.int64, device=self.device)
            live = torch.zeros(rows, dtype=torch.bool, device=self.device)
        else:
            req = _zero_pad(self._request_slots(forward_batch, bs), bs)
            positions = forward_batch.positions.reshape(-1)[:rows]
            count = min(rows, raw_bs * width)
            if count <= 0:
                live = torch.zeros(rows, dtype=torch.bool, device=self.device)
            else:
                loc = forward_batch.out_cache_loc.reshape(-1)[:count]
                live = _zero_pad(loc >= self.page_size, rows)
        rebuilt = self.window.build_ring_layout(
            req,
            positions,
            extend_lens_cpu=(width,) * bs,
            window=self.sliding_window,
            live=live,
        )
        if out is not None:
            out.copy_(rebuilt)
            return out
        return rebuilt

    def _ring_page_width(self, fm, forward_batch, layout) -> int:
        max_seq_len = self._max_seq_len(fm, forward_batch, layout.base.numel())
        return max(
            self._graph_table_width(layout),
            -(-max_seq_len // self.page_size),
            1,
        )

    def init_forward(
        self,
        fm,
        forward_batch,
        *,
        ragged_layout=None,
        graph_shape: Optional[tuple[int, int]] = None,
    ) -> None:
        """Capture uses the backend's (token rows, maximum tokens per request)."""
        mode = forward_batch.forward_mode
        if graph_shape is None and mode.is_extend_without_speculative():
            self._extend_layout(forward_batch).bind(fm)
            return
        if not (mode.is_decode() or mode.is_target_verify()):
            return
        if mode.is_decode():
            ragged_layout = None
        bs = ragged_layout.bs if ragged_layout is not None else forward_batch.batch_size
        if graph_shape is None:
            width = (
                1 if mode.is_decode() else int(forward_batch.spec_info.draft_token_num)
            )
            rows = (
                ragged_layout.graph_num_tokens
                if ragged_layout is not None
                else bs * width
            )
            raw_bs = bs
        else:
            rows, width = graph_shape
            raw_bs = bs - int(getattr(forward_batch, "num_padding", 0) or 0)
            fm._window_in_graph_mode = None
        if ragged_layout is None and self._ring_bucket(width):
            layout = self._ring_step_layout(
                forward_batch,
                bs=bs,
                rows=rows,
                raw_bs=raw_bs,
                width=width,
            )
            self.window.activate(layout)
            page_table = self._cached_page_table(
                layout, self._ring_page_width(fm, forward_batch, layout)
            )
            layout.bind(fm, page_table)
            return
        self._step_layout(
            forward_batch,
            bs=bs,
            rows=rows,
            raw_bs=raw_bs,
            width=width,
            ragged_layout=ragged_layout,
            out=None,
        ).bind(fm)

    def init_graph_metadata(self, metadata, forward_batch) -> None:
        """Bind a captured bucket; mirrors the backend's graph-shape entry."""
        window = self.window
        bs = int(forward_batch.batch_size)
        mode = forward_batch.forward_mode
        if mode.is_decode():
            num_draft = 1
        elif mode.is_target_verify():
            num_draft = self.graph_tokens_per_req
        else:
            return
        rows = bs * num_draft
        raw_bs = bs - int(getattr(forward_batch, "num_padding", 0) or 0)
        if self._ring_bucket(num_draft):
            live = token_live_rows(
                forward_batch, rows, raw_bs, self.page_size, self.device
            )
            if live is None:
                # A fully padded capture must not write any persistent request row.
                live = torch.zeros(rows, dtype=torch.bool, device=self.device)
            layout = window.build_ring_layout(
                forward_batch.req_pool_indices[:bs],
                forward_batch.positions[:rows],
                extend_lens_cpu=(num_draft,) * bs,
                window=self.sliding_window,
                live=live,
            )
            window.activate(layout)
            width = self._graph_table_width(layout)
            layout.bind(metadata, self._cached_page_table(layout, width))
            return
        layout = self._step_layout(
            forward_batch,
            bs=bs,
            rows=rows,
            raw_bs=raw_bs,
            width=num_draft,
            ragged_layout=None,
        )
        window.activate(layout)
        layout.bind(metadata)

    def refresh_graph_in_graph(
        self,
        layout,
        forward_batch,
        *,
        raw_bs=None,
        is_idle=False,
        ragged_layout=None,
    ) -> None:
        """Refresh captured buffers with live request bounds from the eager fallback."""
        if isinstance(layout, NPURingWindowLayout):
            mode = forward_batch.forward_mode
            bs = int(layout.base.numel())
            rows = int(layout.pos.numel())
            if mode.is_decode():
                width = 1
            elif mode.is_target_verify():
                width = int(self.graph_tokens_per_req)
            else:
                return
            self._ring_step_layout(
                forward_batch,
                bs=bs,
                rows=rows,
                raw_bs=bs if raw_bs is None else int(raw_bs),
                width=width,
                is_idle=is_idle,
                out=layout,
            )
            self.window.prepared = None
            return
        bs, rows = layout.page_table.shape[0], layout.pos.numel()
        self._step_layout(
            forward_batch,
            bs=bs,
            rows=rows,
            raw_bs=bs if raw_bs is None else raw_bs,
            width=self.graph_tokens_per_req
            if ragged_layout is not None
            else rows // bs,
            ragged_layout=ragged_layout,
            is_idle=is_idle,
            out=layout,
        )
        self.window.prepared = None


def request_window_nbytes(
    *,
    num_slots: int,
    layers: int,
    page_size: int,
    capacity: int,
    workspace_rows: int,
    qk_nope_head_dim: int,
    qk_rope_head_dim: int,
    draft_ring_size: int,
    draft_ring_layers: int,
) -> int:
    from sglang.srt.hardware_backend.npu.dsv4.dsv4_kv_layout import NPUDSV4KVLayout
    from sglang.srt.hardware_backend.npu.utils import is_npu_arch35

    arch35 = is_npu_arch35()
    if not arch35:
        row_layout = NPUDSV4KVLayout.V41_BF16
    else:
        row_layout = NPUDSV4KVLayout.V41_SWA_FP8
    row_dim, row_dtype = row_layout.kv_info(qk_nope_head_dim, qk_rope_head_dim)
    spec = dsv41_request_window_spec(
        num_slots=num_slots,
        layers=layers,
        page_size=page_size,
        capacity=capacity,
        workspace_rows=workspace_rows,
        row_dim=row_dim,
        row_dtype=row_dtype,
        kv_layout=row_layout,
    )
    nbytes = spec.nbytes
    if draft_ring_size and draft_ring_layers:
        # Share the pool's page formula so the budget matches the allocation
        # (whole pages plus one spare). The DSpark draft reader on A5 uses the
        # V4.1 FlashMLA 528-byte SWA row; A3 keeps the BF16 row.
        draft_row_layout = (
            NPUDSV4KVLayout.V41_SWA_FP8 if arch35 else NPUDSV4KVLayout.V41_BF16
        )
        draft_dim, draft_dtype = draft_row_layout.kv_info(
            qk_nope_head_dim, qk_rope_head_dim
        )
        ring_rows = (num_slots * draft_ring_size + page_size + 1) // page_size
        row_bytes = draft_dim * draft_dtype.itemsize
        nbytes += ring_rows * page_size * draft_ring_layers * row_bytes
    return nbytes
