"""Row-style request-window storage and metadata for Ascend 950 bounded replay."""

from types import SimpleNamespace
from typing import Optional

import msgspec
import torch
from typing_extensions import override

from sglang.kernels.ops.kvcache.dsv4_request_window_copy import commit_packed_rows
from sglang.kernels.ops.kvcache.dsv41_window_layout import build_window_layout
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


def packed_window_layout(dim: int, dtype: torch.dtype) -> SimpleNamespace:
    # PA_ND stores each token and its inline scales as one contiguous row.
    width = dim * dtype.itemsize
    return SimpleNamespace(
        kv_dtype=dtype,
        bytes_per_token=width,
        data_bytes=width,
        scale_bytes=0,
        page_bytes=lambda page_size: page_size * width,
        row_addressing=lambda _: (width,) * 3,
    )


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


def _zero_pad(t: torch.Tensor, rows: int) -> torch.Tensor:
    if t.numel() >= rows:
        return t
    return torch.cat((t, t.new_zeros(rows - t.numel())))


class NPURequestWindow(RequestWindow):
    """Device-only A5 request window with staged prefill and direct ring steps."""

    @override
    def __init__(self, spec: RequestWindowSpec, *, state, tags, workspace):
        super().__init__(spec, state=state, tags=tags, workspace=workspace)
        width = state.kv_cache_total_dim
        self._state_bytes = tuple(buf.view(-1, width) for buf in state.kv_buffer)
        self._workspace_bytes = workspace.kv_buffer[0].view(-1, width)
        self._state_buffers = tuple(buf.view(state.dtype) for buf in self._state_bytes)
        self._workspace_buffer = self._workspace_bytes.view(workspace.dtype)
        self._ring_page_pattern = torch.arange(
            self.capacity // self.page_size, dtype=torch.int32, device=tags.device
        )
        self._lookback_cache: dict[tuple[int, torch.device], torch.Tensor] = {}

    def build_extend_layout(
        self,
        req,
        positions,
        *,
        counts,
        window: int,
        floor=None,
        device_counts=None,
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
        else:
            counts = torch.as_tensor(counts, device=device).reshape(-1)
            device_counts = counts
        if len(counts) != bs:
            raise ValueError(
                f"request-window lengths describe {len(counts)} requests "
                f"for {bs} request slots"
            )
        slots = slots.clamp(0, self.num_slots - 1)
        kwargs = dict(
            zero_row=self.zero_row,
            window=window,
            capacity=self.capacity,
            floor=floor,
            num_groups=bs,
        )
        if bs == 1 and host_counts and rows and not pos.is_cpu:
            # One run spans all rows. Group and first offset are both zero.
            first = pos.new_zeros(rows)
            fields = build_window_layout(
                slots.expand(rows),
                pos,
                first,
                first,
                torch.full_like(first, rows - 1),
                padded_rows=None,
                **kwargs,
            )
        else:
            if device_counts is None:
                device_counts = async_h2d(counts, dtype=torch.int64, device=device)
            row_req = slots.repeat_interleave(device_counts[:bs], output_size=rows)
            fields = msgspec.structs.asdict(window_layout(row_req, pos, **kwargs))
        commit_rows = ()
        # Above 8K rows on Ascend 950, compact writes avoid scanning every query per layer.
        if pos.is_cpu or (host_counts and rows > 8192):
            keep = fields["commit_mask"]
            if not pos.is_cpu:
                keep = rows_where(keep, sum(min(n, self.capacity) for n in counts))
            commit_pos = pos[keep]
            commit_rows = (
                fields["write_loc"][keep].long(),
                self.row_loc(fields["req"][keep], commit_pos),
                commit_pos,
            )
        return NPUWindowLayout(
            **fields,
            page_table=identity_page_table(
                bs, ceil_div(fields["size"], self.page_size), device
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
                layout=self.state.kv_layout,
            )
        self.prepared = None


class NPURequestWindowMemory(RequestWindowMemory):
    window_cls = NPURequestWindow

    @override
    def __init__(self, spec: RequestWindowSpec, **kwargs):
        kwargs["dtype"] = spec.kv_layout.kv_dtype
        super().__init__(spec, **kwargs)


class NPURequestWindowController(msgspec.Struct, kw_only=True, frozen=True):
    """Bind eager and captured metadata without activating a different window."""

    window: NPURequestWindow
    page_size: int
    sliding_window: int
    device: torch.device
    graph_tokens_per_req: int

    @staticmethod
    def _request_slots(forward_batch, bs: int) -> torch.Tensor:
        req = getattr(forward_batch, "req_pool_indices", None)
        if req is None:
            req = forward_batch.req_pool_indices_cpu
        return req.reshape(-1)[:bs]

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
            device_counts=getattr(forward_batch, "extend_seq_lens", None),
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
        self._step_layout(
            forward_batch,
            bs=bs,
            rows=rows,
            raw_bs=raw_bs,
            width=width,
            ragged_layout=ragged_layout,
        ).bind(fm)

    def refresh_graph_in_graph(
        self,
        layout: NPUWindowLayout,
        forward_batch,
        *,
        raw_bs=None,
        is_idle=False,
        ragged_layout=None,
    ) -> None:
        """Refresh captured buffers with live request bounds from the eager fallback."""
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
