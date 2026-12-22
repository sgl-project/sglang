"""Row-style request-window storage and metadata for Ascend 950 bounded replay."""

from itertools import accumulate
from typing import Optional

import msgspec
import torch

from sglang.srt.constants import GPU_MEMORY_TYPE_KV_CACHE
from sglang.srt.environ import InvariantCheckLevel
from sglang.srt.hardware_backend.npu.dsv4.dsv4_kv_layout import NPUDSV4KVLayout
from sglang.srt.hardware_backend.npu.dsv4.ring_layout import (
    identity_page_table,
    ring_page_table,
)
from sglang.srt.mem_cache import dsv41_request_window as _rw
from sglang.srt.mem_cache.dsv41_request_window import (
    _SWA_HISTORY_PRESENT,
    RequestWindow,
    RequestWindowSpec,
    WindowLayout,
    window_layout,
)
from sglang.srt.model_executor.runner_utils.capture_mode import get_is_capture_mode
from sglang.srt.speculative.ragged_verify import ragged_verify_token_rows
from sglang.srt.utils.common import ceil_align
from sglang.srt.utils.device import async_h2d
from sglang.srt.utils.invariants import expect, resolve_level
from sglang.srt.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter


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

    num_reqs: int
    group_pages_max: int
    ring_page_table: Optional[torch.Tensor] = None
    # Staged writes use the workspace suffix unless requests leave gaps.
    commit_src: Optional[torch.Tensor] = None
    commit_dst: Optional[torch.Tensor] = None
    commit_pos: Optional[torch.Tensor] = None

    def copy_(self, other: "NPUWindowLayout") -> None:
        if (
            self.size != other.size
            or self.direct != other.direct
            or (self.ring_page_table is None) != (other.ring_page_table is None)
            or self.num_reqs != other.num_reqs
            or self.group_pages_max != other.group_pages_max
            or self.indices.shape != other.indices.shape
        ):
            raise ValueError("request-window graph geometry must stay fixed")
        if not self.direct and (
            (self.commit_src is None) != (other.commit_src is None)
            or self.commit_dst.shape != other.commit_dst.shape
        ):
            raise ValueError("request-window commit geometry must stay fixed")
        super().copy_(other)
        if self.ring_page_table is not None:
            self.ring_page_table.copy_(other.ring_page_table)
        if self.commit_src is not None:
            self.commit_src.copy_(other.commit_src)
        if not self.direct:
            self.commit_dst.copy_(other.commit_dst)
            self.commit_pos.copy_(other.commit_pos)


def _row_view(t: torch.Tensor) -> torch.Tensor:
    """View rows as uint8 bytes for FP8 gather/scatter operations."""
    return t.view(torch.uint8).reshape(-1, t.shape[-1] * t.element_size())


def token_live_rows(
    forward_batch,
    rows: int,
    raw_bs: int,
    page_size: int,
    device,
    *,
    tokens_per_req: int = 1,
    ragged_layout=None,
):
    """Per-token validity within the live request prefix; None means idle."""
    if raw_bs <= 0 or forward_batch.positions.numel() < rows:
        return None
    loc = forward_batch.out_cache_loc.reshape(-1)
    count = min(rows, loc.numel())
    if ragged_layout is None:
        count = min(count, raw_bs * tokens_per_req)
    live = loc[:count] >= page_size
    if ragged_layout is not None:
        # The live requests form a prefix, including any empty requests.
        end = ragged_layout.qo_indptr_device[raw_bs]
        live &= torch.arange(count, device=device) < end
    if count < rows:
        live = torch.cat((live, live.new_zeros(rows - count)))
    return live


class NPURequestWindowMemory:
    def __init__(
        self,
        spec: RequestWindowSpec,
        *,
        device: torch.device,
        enable_memory_saver: bool = False,
    ):
        self.spec = spec
        row_dim, row_dtype = spec.kv_layout.row_dim, spec.kv_layout.row_dtype
        state_rows = spec.state_pages * spec.page_size
        workspace_rows = spec.workspace_pages * spec.page_size
        # Keep the window in the KV memory-saver region so pause/resume covers it.
        adapter = TorchMemorySaverAdapter.create(enable=enable_memory_saver)
        with adapter.region(GPU_MEMORY_TYPE_KV_CACHE):
            self.state = torch.empty(
                (spec.layers, state_rows, row_dim),
                dtype=row_dtype,
                device=device,
            )
            # Zero via uint8 view because A5 fp8 rows do not implement fill_.
            self.state.view(torch.uint8)[:, spec.num_slots * spec.capacity :].zero_()
            self.tags = torch.full(
                (spec.layers, spec.tag_rows), -1, dtype=torch.int64, device=device
            )
            self.workspace = torch.empty(
                (workspace_rows, row_dim),
                dtype=row_dtype,
                device=device,
            )
            self.workspace.view(torch.uint8).zero_()
        self.view = NPURequestWindow(
            spec, state=self.state, tags=self.tags, workspace=self.workspace
        )

    def reset_rows(self, rows) -> None:
        indices = torch.as_tensor(rows, dtype=torch.int64, device=self.view.tags.device)
        self.view.reset(indices)


class NPURequestWindow(RequestWindow):
    """Device-only A5 request window with staged prefill and direct ring steps."""

    def __init__(self, spec: RequestWindowSpec, *, state, tags, workspace):
        super().__init__(spec, state=state, tags=tags, workspace=workspace)
        self._ring_page_pattern: dict[torch.device, torch.Tensor] = {}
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

    def activate(self, layout) -> None:
        if self.layout is layout:
            return
        if not layout.direct and layout.size >= self.workspace.shape[0]:
            raise RuntimeError(
                f"request-window workspace too small: {self.workspace.shape[0]} rows "
                f"for a layout of {layout.size} plus a scratch row"
            )
        self.layout = layout
        self.prepared = None

    def _is_capturing(self) -> bool:
        return get_is_capture_mode() or (
            self.tags.device.type == "npu" and torch.npu.is_current_stream_capturing()
        )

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
        group_pages_max = ceil_align(shared.size, self.page_size) // self.page_size
        return NPUWindowLayout(
            **msgspec.structs.asdict(shared),
            num_reqs=bs,
            group_pages_max=group_pages_max,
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

        ring_pages = self.capacity // self.page_size
        pattern = self._ring_page_pattern.get(device)
        if pattern is None:
            pattern = torch.arange(ring_pages, dtype=torch.int32, device=device)
            self._ring_page_pattern[device] = pattern
        safe_slots = (
            torch.where(live_req, slots, 0) if live_req is not None else slots
        ).clamp(0, self.num_slots - 1)
        page_table = ring_page_table(safe_slots, ring_pages, pattern=pattern)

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
            num_reqs=bs,
            group_pages_max=ring_pages,
            ring_page_table=page_table,
        )

    def initialize_dummy_history(self) -> None:
        layout = self.layout
        self.tags.fill_(-1)
        self.state.view(torch.uint8).zero_()
        if layout.history_src.numel():
            self.tags[:, layout.history_src.to(torch.int64)] = layout.history_pos
        self.prepared = None

    def buffer(self, layer: int) -> torch.Tensor:
        """Return the layer's ring or stage its history in the workspace."""
        if self.layout is not None and self.layout.direct:
            return self.state[layer]
        in_capture = self._is_capturing()
        prepared_key = (layer, in_capture)
        if self.prepared != prepared_key:
            layout = self.layout
            if layout is None:
                raise RuntimeError("request-window metadata was not activated")
            if layout.history_src.numel() == 0:
                self.prepared = prepared_key
                return self.workspace
            src = layout.history_src.to(torch.int64)
            if not in_capture and resolve_level() >= InvariantCheckLevel.WARN:
                expect(
                    _SWA_HISTORY_PRESENT,
                    (self.tags[layer, src] == layout.history_pos)
                    | ~layout.history_valid,
                    msg="replay or window ownership is invalid",
                )
            _row_view(self.workspace).index_copy_(
                0,
                layout.history_loc.to(torch.int64),
                _row_view(self.state[layer]).index_select(0, src),
            )
            self.prepared = prepared_key
        return self.workspace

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
        workspace = _row_view(self.workspace)
        rows = (
            workspace[layout.size - dst.numel() : layout.size]
            if layout.commit_src is None
            else workspace.index_select(0, layout.commit_src)
        )
        _row_view(self.state[layer]).index_copy_(0, dst, rows)
        self.tags[layer].index_copy_(0, dst, layout.commit_pos)
        self.prepared = None


class NPURequestWindowController:
    """Bind forward metadata to the row-style window for one attention backend."""

    def __init__(
        self,
        *,
        window: NPURequestWindow,
        page_size: int,
        sliding_window: int,
        device: torch.device,
        graph_tokens_per_req: int,
    ) -> None:
        self.window = window
        self.page_size = page_size
        self.sliding_window = sliding_window
        self.device = device
        self.graph_tokens_per_req = graph_tokens_per_req

    def page_table(self, layout: NPUWindowLayout) -> torch.Tensor:
        if layout.ring_page_table is not None:
            return layout.ring_page_table
        return identity_page_table(
            layout.num_reqs, layout.group_pages_max, layout.pos.device
        )

    def _extend_inputs(self, forward_batch):
        bs = int(forward_batch.batch_size)
        lens_cpu = getattr(forward_batch, "extend_seq_lens_cpu", None)
        counts_cpu = None
        if lens_cpu is not None:
            counts_cpu = (
                lens_cpu.tolist() if torch.is_tensor(lens_cpu) else list(lens_cpu)
            )
        counts = (
            counts_cpu
            if counts_cpu is not None
            else getattr(forward_batch, "extend_seq_lens", None)
        )
        num_rows = (
            sum(counts_cpu)
            if counts_cpu is not None
            else int(forward_batch.positions.numel())
        )
        req = getattr(forward_batch, "req_pool_indices", None)
        if req is None:
            req = forward_batch.req_pool_indices_cpu
        req = req.reshape(-1)[:bs]
        positions = forward_batch.positions.reshape(-1)[:num_rows].to(torch.int64)
        floor = getattr(forward_batch, "encoder_swa_row_floor", None)
        if floor is not None:
            floor = floor.reshape(-1).to(device=self.device, dtype=torch.int64)
            if floor.numel() < num_rows:
                floor = torch.cat([floor, floor.new_zeros(num_rows - floor.numel())])
            floor = floor[:num_rows]
        return req, positions, counts, floor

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
        live = (
            None
            if is_idle
            else token_live_rows(
                forward_batch,
                rows,
                raw_bs,
                self.page_size,
                self.device,
                tokens_per_req=width,
                ragged_layout=ragged_layout,
            )
        )
        if live is None:
            req = torch.zeros(bs, dtype=torch.int64, device=self.device)
            positions = torch.zeros(rows, dtype=torch.int64, device=self.device)
            live = torch.zeros(rows, dtype=torch.bool, device=self.device)
        else:
            req = getattr(forward_batch, "req_pool_indices", None)
            if req is None:
                req = forward_batch.req_pool_indices_cpu
            req = req.reshape(-1)[:bs]
            if req.numel() < bs:
                req = torch.cat([req, req.new_zeros(bs - req.numel())])
            positions = forward_batch.positions.reshape(-1)[:rows]
        return self.window.build_direct_layout(
            req,
            positions,
            tokens_per_req=width if ragged_layout is None else None,
            ragged_layout=ragged_layout,
            max_rows_per_req=width,
            window=self.sliding_window,
            live=live,
        )

    def init_forward(self, fm, forward_batch, *, ragged_layout=None) -> None:
        mode = forward_batch.forward_mode
        if mode.is_extend_without_speculative():
            req, positions, counts, floor = self._extend_inputs(forward_batch)
            layout = self.window.build_extend_layout(
                req,
                positions,
                counts=counts,
                floor=floor,
                window=self.sliding_window,
            )
            self._bind_layout(fm, layout)
        else:
            self._init_step(fm, forward_batch, ragged_layout, graph=False)

    def _init_step(self, fm, forward_batch, ragged_layout, *, graph: bool) -> None:
        mode = forward_batch.forward_mode
        if mode.is_decode():
            width, ragged_layout = 1, None
        elif mode.is_target_verify():
            width = (
                self.graph_tokens_per_req
                if graph
                else int(forward_batch.spec_info.draft_token_num)
            )
        else:
            return
        if ragged_layout is None:
            bs = int(forward_batch.batch_size)
            rows = bs * width
        else:
            bs = int(ragged_layout.bs)
            rows = int(ragged_layout.graph_num_tokens)
        padding = getattr(forward_batch, "num_padding", 0) if graph else 0
        layout = self._step_layout(
            forward_batch,
            bs=bs,
            rows=rows,
            raw_bs=bs - int(padding or 0),
            width=width,
            ragged_layout=ragged_layout,
        )
        self._bind_layout(fm, layout)
        if graph:
            fm._window_in_graph_mode = None

    def _bind_layout(self, metadata, layout: NPUWindowLayout):
        metadata.request_window_layout = layout
        metadata.swa_loc = layout.write_loc
        metadata.dsv41_win_sparse_indices = layout.indices.unsqueeze(1).contiguous()
        metadata.dsv41_win_topk_length = layout.lengths.unsqueeze(1).contiguous()
        metadata.swa_page_table = self.page_table(layout)

    def init_graph_metadata(
        self, metadata, forward_batch, *, ragged_layout=None
    ) -> None:
        self._init_step(metadata, forward_batch, ragged_layout, graph=True)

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
        bs, rows = layout.num_reqs, int(layout.pos.numel())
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

    def activate(self, metadata) -> None:
        layout = getattr(metadata, "request_window_layout", None)
        if layout is not None:
            self.window.activate(layout)
