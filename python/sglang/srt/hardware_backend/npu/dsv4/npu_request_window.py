"""Row-style request-window storage and metadata for Ascend 950 bounded replay."""

from itertools import accumulate
from typing import Optional

import msgspec
import torch

from sglang.srt.hardware_backend.npu.dsv4.dsv4_kv_layout import NPUDSV4KVLayout
from sglang.srt.hardware_backend.npu.dsv4.ring_layout import (
    identity_page_table,
    ring_page_table,
)
from sglang.srt.mem_cache import dsv41_request_window as _rw
from sglang.srt.mem_cache.dsv41_request_window import (
    RequestWindow,
    RequestWindowSpec,
    WindowLayout,
    window_layout,
)
from sglang.srt.mem_cache.kv.memory.request_window import RequestWindowMemory
from sglang.srt.speculative.ragged_verify import ragged_verify_token_rows
from sglang.srt.utils.common import ceil_div
from sglang.srt.utils.device import async_h2d


def npu_request_window_spec(
    *,
    num_slots: int,
    layers: int,
    page_size: int,
    sliding_window: int,
    draft_tokens: int,
    qk_nope_head_dim: int,
    qk_rope_head_dim: int,
    kv_layout: Optional[NPUDSV4KVLayout] = None,
) -> RequestWindowSpec:
    """Build one RequestWindowSpec shared by NPU sizing and pool allocation."""
    layout = NPUDSV4KVLayout.V41_SWA_FP8 if kv_layout is None else kv_layout
    return RequestWindowSpec.create(
        num_slots=num_slots,
        layers=layers,
        page_size=page_size,
        capacity=sliding_window + draft_tokens,
        workspace_rows=_rw.request_window_workspace_rows(
            num_slots, sliding_window, draft_tokens
        ),
        kv_layout=layout.row_layout(qk_nope_head_dim, qk_rope_head_dim),
    )


class NPUWindowLayout(WindowLayout, frozen=True, kw_only=True):
    """A5 window metadata for staged prefill rows or direct ring access."""

    page_table: torch.Tensor
    # Staged writes use the workspace suffix unless requests leave gaps.
    commit_src: Optional[torch.Tensor] = None
    commit_dst: Optional[torch.Tensor] = None
    commit_pos: Optional[torch.Tensor] = None

    def bind(self, fm) -> None:
        # Graph refresh writes into this layout, so every metadata tensor must alias it.
        fm.request_window_layout = self
        fm.swa_loc = self.write_loc
        fm.dsv41_win_sparse_indices = self.indices.unsqueeze(1)
        fm.dsv41_win_topk_length = self.lengths.unsqueeze(1)
        fm.swa_page_table = self.page_table

    def copy_(self, other: "NPUWindowLayout") -> None:
        if (
            self.size != other.size
            or self.direct != other.direct
            or self.page_table.shape != other.page_table.shape
            or self.indices.shape != other.indices.shape
        ):
            raise ValueError("request-window graph geometry must stay fixed")
        if not self.direct and (
            (self.commit_src is None) != (other.commit_src is None)
            or self.commit_dst.shape != other.commit_dst.shape
        ):
            raise ValueError("request-window commit geometry must stay fixed")
        super().copy_(other)
        if self.direct:
            self.page_table.copy_(other.page_table)
            return
        if self.commit_src is not None:
            self.commit_src.copy_(other.commit_src)
        self.commit_dst.copy_(other.commit_dst)
        self.commit_pos.copy_(other.commit_pos)


def _zero_pad(t: torch.Tensor, rows: int) -> torch.Tensor:
    if t.numel() >= rows:
        return t
    return torch.cat((t, t.new_zeros(rows - t.numel())))


class NPURequestWindow(RequestWindow):
    """Device-only A5 request window with staged prefill and direct ring steps."""

    def __init__(self, spec: RequestWindowSpec, *, state, tags, workspace):
        super().__init__(spec, state=state, tags=tags, workspace=workspace)
        # Gather/scatter uses bytes. Attention consumes typed rows of the same pages.
        width = state.kv_cache_total_dim
        self._state_bytes = tuple(buf.view(-1, width) for buf in state.kv_buffer)
        self._workspace_bytes = workspace.kv_buffer[0].view(-1, width)
        self._state_buffers = tuple(buf.view(state.dtype) for buf in self._state_bytes)
        self._workspace_buffer = self._workspace_bytes.view(workspace.dtype)
        self._ring_page_pattern = torch.arange(
            self.capacity // self.page_size, dtype=torch.int32, device=tags.device
        )
        self._lookback_cache: dict[tuple[int, torch.device], torch.Tensor] = {}
        self._cap_mask = (
            spec.capacity - 1 if (spec.capacity & (spec.capacity - 1)) == 0 else None
        )

    def _mod_capacity(self, pos: torch.Tensor) -> torch.Tensor:
        return (
            pos & self._cap_mask if self._cap_mask is not None else pos % self.capacity
        )

    def row_loc(self, slots, positions):
        return slots * self.capacity + self._mod_capacity(positions)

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
        rows = int(pos.numel())
        if rows == 0:
            raise ValueError("request-window layout needs at least one query")
        device = pos.device
        slots = req.reshape(-1).to(device=device, dtype=torch.int64)
        bs = int(slots.numel())
        counts_cpu = counts if isinstance(counts, (list, tuple)) else None
        if counts_cpu is not None:
            if sum(counts_cpu) != rows:
                raise ValueError(
                    f"request-window lengths describe {sum(counts_cpu)} rows "
                    f"for {rows} positions"
                )
            counts_t = async_h2d(counts_cpu, dtype=torch.int64, device=device)
        else:
            counts_t = torch.as_tensor(
                counts, dtype=torch.int64, device=device
            ).reshape(-1)
        if counts_t.numel() != bs:
            raise ValueError(
                f"request-window lengths describe {counts_t.numel()} requests "
                f"for {bs} request slots"
            )
        row_req = slots.repeat_interleave(counts_t, output_size=rows)
        shared = window_layout(
            row_req,
            pos,
            zero_row=self.zero_row,
            window=window,
            capacity=self.capacity,
            floor=floor,
            num_groups=bs,
        )
        commit_src = None
        if counts_cpu is None:
            # Keep a fixed shape when the host does not know the retained row count.
            dst = self.row_loc(row_req.clamp(0, self.num_slots - 1), pos)
            commit_dst = torch.where(shared.commit_mask, dst, self.sink_row)
            commit_pos = pos
        else:
            # Only truncating a later request can leave a gap in the suffix.
            if any(n > self.capacity for n in counts_cpu[1:]):
                rows_to_keep = [
                    i
                    for n, end in zip(counts_cpu, accumulate(counts_cpu))
                    for i in range(end - min(n, self.capacity), end)
                ]
                keep = async_h2d(rows_to_keep, dtype=torch.int64, device=device)
                commit_src = keep + shared.history_loc.numel()
            else:
                keep = slice(max(0, counts_cpu[0] - self.capacity), None)
            commit_pos = pos[keep]
            commit_dst = self.row_loc(
                row_req[keep].clamp(0, self.num_slots - 1), commit_pos
            )
        return NPUWindowLayout(
            **msgspec.structs.asdict(shared),
            page_table=identity_page_table(
                bs, ceil_div(shared.size, self.page_size), device
            ),
            commit_src=commit_src,
            commit_dst=commit_dst,
            commit_pos=commit_pos.to(self.tags.dtype),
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
            row_req = (
                slots
                if width == 1
                else slots.repeat_interleave(width, output_size=rows)
            )
            live_req = (
                live_rows.reshape(bs, width).any(dim=1)
                if live_rows is not None
                else None
            )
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

        # A5 resolves request-local sparse indices directly through the ring page table.
        lookback = self._lookback_cache.get((window, device))
        if lookback is None:
            lookback = torch.arange(window, dtype=torch.int64, device=device)
            self._lookback_cache[(window, device)] = lookback
        seen_pos = pos[:, None] - lookback[None, :]
        valid = seen_pos >= 0
        if live_rows is not None:
            valid &= live_rows[:, None]
        indices = torch.where(valid, self._mod_capacity(seen_pos), -1).to(torch.int32)
        lengths = valid.sum(-1).to(torch.int32)

        safe_row_req = row_req.clamp(0, self.num_slots - 1)
        write_loc = self.row_loc(safe_row_req, pos)
        if live_rows is not None:
            write_loc = torch.where(live_rows, write_loc, self.sink_row)

        safe_slots = (
            torch.where(live_req, slots, 0) if live_req is not None else slots
        ).clamp(0, self.num_slots - 1)
        pattern = self._ring_page_pattern

        empty = torch.empty(0, dtype=torch.int64, device=device)
        return NPUWindowLayout(
            req=row_req,
            pos=pos,
            write_loc=write_loc.to(torch.int32),
            indices=indices,
            lengths=lengths,
            history_req=empty,
            history_pos=empty,
            history_loc=empty,
            history_valid=torch.empty(0, dtype=torch.bool, device=device),
            history_src=empty,
            commit_mask=(
                live_rows
                if live_rows is not None
                else torch.ones(rows, dtype=torch.bool, device=device)
            ),
            size=0,
            direct=True,
            page_table=ring_page_table(safe_slots, pattern.numel(), pattern=pattern),
        )

    def _copy_history(self, layer: int, layout: WindowLayout) -> None:
        self._workspace_bytes.index_copy_(
            0,
            layout.history_loc.to(torch.int64),
            self._state_bytes[layer].index_select(
                0, layout.history_src.to(torch.int64)
            ),
        )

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
        dst = layout.commit_dst
        workspace = self._workspace_bytes
        rows = (
            workspace[layout.size - dst.numel() : layout.size]
            if layout.commit_src is None
            else workspace.index_select(0, layout.commit_src)
        )
        self._state_bytes[layer].index_copy_(0, dst, rows)
        self.tags[layer].index_copy_(0, dst, layout.commit_pos)
        self.prepared = None


class NPURequestWindowMemory(RequestWindowMemory):
    window_cls = NPURequestWindow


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
        """Refresh captured buffers; eager fallback also supplies live request bounds."""
        bs, rows = layout.page_table.shape[0], layout.pos.numel()
        layout.copy_(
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
            )
        )
        self.window.prepared = None
