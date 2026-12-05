"""Row-style request-window storage and metadata for NPU encoder bounded replay."""

import msgspec
import torch

from sglang.srt.constants import GPU_MEMORY_TYPE_KV_CACHE
from sglang.srt.environ import InvariantCheckLevel
from sglang.srt.mem_cache.dsv41_request_window import (
    _SWA_HISTORY_PRESENT,
    RequestWindow,
    WindowLayout,
    window_layout,
)
from sglang.srt.utils.common import ceil_align
from sglang.srt.utils.device import async_h2d_tensor
from sglang.srt.utils.invariants import expect, resolve_level
from sglang.srt.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter


class NPURequestWindowSpec(msgspec.Struct, frozen=True, kw_only=True):
    num_slots: int
    layers: int
    page_size: int
    capacity: int
    workspace_rows: int
    row_dim: int
    row_dtype: torch.dtype

    def __post_init__(self):
        if (
            min(
                self.num_slots,
                self.layers,
                self.page_size,
                self.capacity,
                self.workspace_rows,
                self.row_dim,
            )
            < 1
        ):
            raise ValueError("request-window extents must be positive")
        if self.capacity % self.page_size or self.workspace_rows % self.page_size:
            raise ValueError("request-window extents must contain whole pages")

    @property
    def tag_rows(self) -> int:
        return self.num_slots * self.capacity + self.page_size

    @property
    def state_rows(self) -> int:
        # Reserve one page after the request rings for the zero and sink rows.
        return self.tag_rows

    @property
    def nbytes(self) -> int:
        row_bytes = self.row_dtype.itemsize * self.row_dim
        return (
            self.layers * self.state_rows + self.workspace_rows
        ) * row_bytes + self.layers * self.tag_rows * 8

    @classmethod
    def create(
        cls,
        *,
        num_slots: int,
        layers: int,
        page_size: int,
        capacity: int,
        workspace_rows: int,
        row_dim: int,
        row_dtype: torch.dtype,
    ):
        return cls(
            num_slots=num_slots,
            layers=layers,
            page_size=page_size,
            capacity=ceil_align(capacity, page_size),
            workspace_rows=ceil_align(workspace_rows, page_size),
            row_dim=row_dim,
            row_dtype=row_dtype,
        )


class NPUWindowLayout(WindowLayout, frozen=True, kw_only=True):
    """Shared window metadata with NPU addresses and a reusable commit plan."""

    kv_lens: torch.Tensor
    commit_src: torch.Tensor
    commit_dst: torch.Tensor
    commit_tags: torch.Tensor
    base: torch.Tensor
    group_pages: torch.Tensor
    group_pages_max: int
    has_history: bool = True

    def copy_(self, other: "NPUWindowLayout") -> None:
        super().copy_(other)
        # base/group_pages stay fixed per graph bucket; commit_tags aliases
        # positions, which the base copy already refreshed.
        names = ["kv_lens", "commit_src", "commit_dst"]
        if self.commit_tags is not self.pos:
            names.append("commit_tags")
        for name in names:
            getattr(self, name).copy_(getattr(other, name))


class NPUPrefillWindowLayout(NPUWindowLayout, frozen=True):
    """Fixed graph addresses populated from the current extend's window plan."""

    commit_sink_locs: torch.Tensor
    commit_chunk_rows: int
    history_zero_row: int

    def refresh(self, live: NPUWindowLayout | None) -> None:
        rows = 0 if live is None else live.pos.numel()
        commits = 0 if live is None else live.commit_src.numel()
        if rows > self.pos.numel() or commits > self.commit_src.numel():
            raise RuntimeError("Request-window plan exceeds the prefill graph bucket")
        self.req[rows:].zero_()
        self.pos[rows:].zero_()
        self.indices[rows:].fill_(-1)
        self.lengths[rows:].zero_()
        self.commit_mask[rows:].zero_()
        self.commit_src[commits:].zero_()
        self.commit_dst[commits:].copy_(self.commit_sink_locs[commits:])
        self.commit_tags[commits:].fill_(-1)
        if live is None:
            self.kv_lens.zero_()
            self.history_src.fill_(self.history_zero_row)
            self.history_valid.zero_()
            self.history_req.zero_()
            self.history_pos.zero_()
            return
        self.req[:rows].copy_(live.req)
        self.pos[:rows].copy_(live.pos)
        self.indices[:rows].copy_(live.indices)
        self.lengths[:rows].copy_(live.lengths)
        self.commit_mask[:rows].copy_(live.commit_mask)
        self.history_req.copy_(live.history_req)
        self.history_pos.copy_(live.history_pos)
        self.history_valid.copy_(live.history_valid)
        self.history_src.copy_(live.history_src)
        self.kv_lens.copy_(live.kv_lens)
        self.commit_src[:commits].copy_(live.commit_src)
        self.commit_dst[:commits].copy_(live.commit_dst)
        self.commit_tags[:commits].copy_(live.commit_tags)


class _WindowGeometry(msgspec.Struct, frozen=True):
    starts: torch.Tensor
    counts: torch.Tensor
    base: torch.Tensor
    pages: torch.Tensor
    active: torch.Tensor
    owner: torch.Tensor
    group: torch.Tensor
    first: torch.Tensor
    last: torch.Tensor
    first_rows: torch.Tensor
    history_owner: torch.Tensor
    commit_rows: torch.Tensor
    size: int
    max_pages: int


def _cpu_max(values, rows: int) -> int:
    """Largest of the first ``rows`` host values (``None`` and empty are 0)."""
    if values is None:
        return 0
    values = values[:rows]
    if torch.is_tensor(values):
        return int(values.max()) if values.numel() else 0
    values = list(values)
    return max(values) if values else 0


def _row_view(t: torch.Tensor) -> torch.Tensor:
    """Use byte views for NPU gather/scatter of one-byte row formats."""
    return t.view(torch.uint8) if t.element_size() == 1 else t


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
) -> NPURequestWindowSpec:
    """The one spec both the pool allocation and the memory budget derive from."""
    return NPURequestWindowSpec.create(
        num_slots=num_slots,
        layers=layers,
        page_size=page_size,
        capacity=capacity,
        workspace_rows=npu_workspace_rows(
            workspace_rows, num_slots=num_slots, page_size=page_size
        ),
        row_dim=row_dim,
        row_dtype=row_dtype,
    )


class NPURequestWindowMemory:
    def __init__(
        self,
        spec: NPURequestWindowSpec,
        *,
        device: torch.device,
        enable_memory_saver: bool = False,
    ):
        self.spec = spec
        # The window outlives every forward, like the KV pools: put it in the
        # same memory-saver region so pause/resume covers its allocation.
        adapter = TorchMemorySaverAdapter.create(enable=enable_memory_saver)
        with adapter.region(GPU_MEMORY_TYPE_KV_CACHE):
            self.state = torch.empty(
                (spec.layers, spec.state_rows, spec.row_dim),
                dtype=spec.row_dtype,
                device=device,
            )
            # Invalid history reads the zero row; zero it through a byte view
            # because A5 fp8 rows do not implement fill_.
            self.state.view(torch.uint8)[:, spec.num_slots * spec.capacity :].zero_()
            self.tags = torch.full(
                (spec.layers, spec.tag_rows), -1, dtype=torch.int64, device=device
            )
            self.workspace = torch.empty(
                (spec.workspace_rows, spec.row_dim),
                dtype=spec.row_dtype,
                device=device,
            )
            # The operator may scan pages past staged rows; zero workspace once,
            # via a byte view because A5 fp8 rows do not implement fill_.
            self.workspace.view(torch.uint8).zero_()
        self.view = NPURequestWindow(
            spec, state=self.state, tags=self.tags, workspace=self.workspace
        )

    def reset_rows(self, rows) -> None:
        indices = torch.as_tensor(rows, dtype=torch.int64, device=self.view.tags.device)
        self.view.reset(indices)


class NPURequestWindow(RequestWindow):
    def __init__(self, spec, *, state, tags, workspace):
        super().__init__(spec, state=state, tags=tags, workspace=workspace)
        self.graph_capture = False
        # The A3 BF16 operator requires each request's staged KV to be contiguous.
        self.segmented = spec.row_dtype == torch.bfloat16
        self._graph_geometry = {}

    def activate(self, layout) -> None:
        if self.layout is layout:
            return
        if layout.size >= self.workspace.shape[0]:
            raise RuntimeError(
                f"request-window workspace too small: {self.workspace.shape[0]} rows "
                f"for a layout of {layout.size} plus a scratch row"
            )
        self.layout = layout
        self.prepared = None

    def _layout_inputs(self, req, counts, window, graph):
        key = (tuple(counts.tolist()), window)
        geometry = self._graph_geometry.get(key) if graph else None
        if geometry is not None:
            return geometry, req.reshape(-1).to(torch.int64)
        groups = counts.numel()
        starts = counts.cumsum(0) - counts
        active = torch.nonzero(counts, as_tuple=True)[0]
        owner = torch.repeat_interleave(torch.arange(groups), counts)
        if self.segmented:
            history = window - int(graph)
            pages = torch.where(
                counts > 0, (history + counts + self.page_size - 1) // self.page_size, 0
            )
            base = (pages.cumsum(0) - pages) * self.page_size
            size = int(pages.sum()) * self.page_size
        else:
            size = active.numel() * window + owner.numel()
            pages = torch.where(
                counts > 0, ceil_align(size, self.page_size) // self.page_size, 0
            )
            base = torch.zeros_like(counts)
        group = (counts > 0).cumsum(0)[owner] - 1
        # Ring commits keep each request's last capacity rows. Their indices
        # depend only on host lengths, not on any device values.
        commit_rows = torch.cat(
            [
                torch.arange(start + max(0, count - self.capacity), start + count)
                for start, count in zip(starts.tolist(), counts.tolist())
            ]
        )
        parts = (
            starts,
            counts,
            base,
            pages,
            active,
            owner,
            group,
            starts[owner],
            (starts + counts - 1)[owner],
            starts[active],
            active.repeat_interleave(window),
            commit_rows,
        )
        if not graph:
            parts += (req.reshape(-1).to(device="cpu", dtype=torch.int64),)
        # Pack host geometry and request slots into one prefill H2D transfer.
        values = async_h2d_tensor(torch.cat(parts), self.tags.device).split(
            [v.numel() for v in parts]
        )
        geometry = _WindowGeometry(*values[:12], size, int(pages.max()))
        if graph:
            self._graph_geometry[key] = geometry
        return geometry, req.reshape(-1).to(torch.int64) if graph else values[-1]

    def build_layout(
        self,
        req,
        positions,
        *,
        extend_lens_cpu,
        window,
        floor=None,
        live=None,
        graph=False,
        history_needed=True,
    ) -> NPUWindowLayout:
        counts = torch.as_tensor(extend_lens_cpu, dtype=torch.int64, device="cpu")
        rows = positions.numel()
        if rows == 0:
            raise ValueError("request-window layout needs at least one query")
        if counts.numel() != req.numel():
            raise ValueError(
                f"request-window lengths describe {counts.numel()} requests for "
                f"{req.numel()} request slots"
            )
        total = int(counts.sum())
        if total != rows:
            raise ValueError(
                f"request-window lengths describe {total} rows for {rows} positions"
            )
        geometry, slots = self._layout_inputs(req, counts, int(window), graph)
        owner = geometry.owner
        row_req = slots[owner]
        pos = positions.reshape(-1).to(torch.int64)
        live_req = None
        if live is not None:
            live = live.reshape(-1).to(torch.bool)
            live_req = live.reshape(counts.numel(), -1).any(dim=1)
        if graph:
            first = pos[geometry.starts]
            floor = (first - (window - 1)).clamp_min(0)[owner]
        shared = window_layout(
            row_req,
            pos,
            zero_row=self.zero_row,
            window=window,
            capacity=self.capacity,
            floor=floor,
            num_groups=geometry.active.numel(),
            row_offsets=(
                geometry.group,
                geometry.first,
                geometry.last,
                geometry.first_rows,
            ),
            emit_write_loc=not self.segmented,
        )
        if live is not None:
            history_group = geometry.history_owner
            history_valid = shared.history_valid & live_req[history_group]
            shared = msgspec.structs.replace(
                shared,
                req=row_req,
                lengths=torch.where(live, shared.lengths, 0),
                write_loc=(
                    shared.write_loc
                    if self.segmented
                    else torch.where(
                        live, shared.write_loc, self.workspace.shape[0] - 1
                    )
                ),
                history_valid=history_valid,
                history_src=torch.where(
                    history_valid, shared.history_src, self.zero_row
                ),
                commit_mask=shared.commit_mask & live,
            )
        fields = {
            name: getattr(shared, name) for name in WindowLayout.__struct_fields__
        }
        kv_lens = geometry.counts.to(torch.int32)
        if self.segmented:
            first = pos[geometry.starts.clamp_max(rows - 1)]
            # History is the suffix [max(0, first-window, floor), first); its
            # length follows from the first position and floor, so no 2D sum.
            if graph:
                hist_floor = (first - (window - 1)).clamp_min(0)
            elif floor is not None:
                hist_floor = floor[geometry.starts.clamp_max(rows - 1)].clamp_min(0)
            else:
                hist_floor = torch.zeros_like(first)
            hist_start = torch.maximum(torch.clamp(first - window, min=0), hist_floor)
            history = torch.clamp(first - hist_start, 0, window)
            history = torch.where(geometry.counts > 0, history, history.new_zeros(()))
            history_group = geometry.history_owner
            history_loc = (
                geometry.base[history_group]
                + shared.history_pos
                - (first - history)[history_group]
            )
            # A3 consumes implicit windows; sparse indices are used only by A5.
            fields.update(
                write_loc=(
                    geometry.base[owner] + history[owner] + pos - first[owner]
                ).int(),
                history_loc=torch.where(
                    shared.history_valid, history_loc, self.workspace.shape[0] - 1
                ),
                size=geometry.size,
            )
            kv_lens = (history + geometry.counts).int()
            if live is not None:
                fields["write_loc"] = torch.where(
                    live, fields["write_loc"], self.workspace.shape[0] - 1
                )
                kv_lens = torch.where(live_req, kv_lens, 0)
        keep = shared.commit_mask
        if graph:
            commit_src = fields["write_loc"].to(torch.int64)
            commit_dst = torch.where(keep, self.row_loc(row_req, pos), self.sink_row)
            # commit_tags aliases positions on graph layouts; copy_ skips it.
            commit_tags = fields["pos"]
        else:
            # Boolean indexing runs a synchronizing NonZero on NPU. The host
            # geometry already knows the ring's retained rows, so gather by
            # fixed indices and send inactive decode/verify rows to the sink.
            commit_rows = geometry.commit_rows
            commit_src = (
                fields["write_loc"].index_select(0, commit_rows).to(torch.int64)
            )
            commit_tags = pos.index_select(0, commit_rows)
            commit_dst = self.row_loc(row_req.index_select(0, commit_rows), commit_tags)
            if live is not None:
                commit_dst = torch.where(
                    live.index_select(0, commit_rows), commit_dst, self.sink_row
                )
        return NPUWindowLayout(
            **fields,
            kv_lens=kv_lens,
            commit_src=commit_src,
            commit_dst=commit_dst,
            commit_tags=commit_tags,
            base=geometry.base,
            group_pages=geometry.pages,
            group_pages_max=geometry.max_pages,
            has_history=history_needed,
        )

    def allocate_prefill_graph_layout(
        self, *, live: NPUWindowLayout, num_tokens: int
    ) -> NPUPrefillWindowLayout:
        if self.segmented or live.kv_lens.numel() != 1:
            raise RuntimeError("NPU prefill window graph requires one packed request")
        history_rows = live.history_loc.numel()
        workspace_rows = history_rows + num_tokens
        commit_rows = min(num_tokens, self.capacity)
        sink_rows = self.page_size - 1
        if workspace_rows >= self.workspace.shape[0] or sink_rows < 1:
            raise RuntimeError(
                "NPU request window has insufficient prefill graph capacity"
            )
        sink_locs = (
            self.sink_row
            + torch.arange(commit_rows, device=live.commit_dst.device) % sink_rows
        )
        return NPUPrefillWindowLayout(
            req=live.req.new_zeros(num_tokens),
            pos=live.pos.new_zeros(num_tokens),
            write_loc=torch.arange(
                history_rows,
                workspace_rows,
                device=live.write_loc.device,
                dtype=live.write_loc.dtype,
            ),
            indices=live.indices.new_full((num_tokens, live.indices.shape[1]), -1),
            lengths=live.lengths.new_zeros(num_tokens),
            history_req=live.history_req.clone(),
            history_pos=live.history_pos.clone(),
            history_loc=live.history_loc.clone(),
            history_valid=live.history_valid.clone(),
            history_src=live.history_src.clone(),
            commit_mask=live.commit_mask.new_zeros(num_tokens),
            size=workspace_rows,
            kv_lens=live.kv_lens.clone(),
            commit_src=live.commit_src.new_zeros(commit_rows),
            commit_dst=live.commit_dst.new_empty(commit_rows),
            commit_tags=live.commit_tags.new_full((commit_rows,), -1),
            base=live.base.clone(),
            group_pages=live.group_pages.clone(),
            group_pages_max=ceil_align(workspace_rows, self.page_size)
            // self.page_size,
            commit_sink_locs=sink_locs,
            commit_chunk_rows=sink_rows,
            history_zero_row=self.zero_row,
        )

    def _scatter_commit(self, layer: int, layout: NPUWindowLayout) -> None:
        if isinstance(layout, NPUPrefillWindowLayout):
            # Each scatter uses distinct destinations within the reserved sink page.
            for start in range(0, layout.commit_src.numel(), layout.commit_chunk_rows):
                rows = slice(start, start + layout.commit_chunk_rows)
                self._commit_rows(layer, layout, rows)
        else:
            self._commit_rows(layer, layout, slice(None))
        self.prepared = None

    def _commit_rows(self, layer: int, layout: NPUWindowLayout, rows: slice) -> None:
        dst = layout.commit_dst[rows]
        _row_view(self.state[layer]).index_copy_(
            0, dst, _row_view(self.workspace).index_select(0, layout.commit_src[rows])
        )
        self.tags[layer].index_copy_(0, dst, layout.commit_tags[rows])

    def initialize_dummy_history(self) -> None:
        layout = self.layout
        self.tags.fill_(-1)
        # See __init__: float8 rows cannot use fill_ on A5.
        self.state.view(torch.uint8).zero_()
        if layout.history_src.numel():
            self.tags[:, layout.history_src.to(torch.int64)] = layout.history_pos
        self.prepared = None

    def buffer(self, layer: int) -> torch.Tensor:
        """Copy the layer's history rows into the workspace and return it."""
        if self.prepared != layer:
            layout = self.layout
            if layout is None:
                raise RuntimeError("request-window metadata was not activated")
            if (
                not getattr(layout, "has_history", True)
                or layout.history_src.numel() == 0
            ):
                # No replayable history in this layout (e.g. a fresh/folded
                # request): nothing to gather.
                self.prepared = layer
                return self.workspace
            src = layout.history_src.to(torch.int64)
            if (
                not self.graph_capture
                and not isinstance(layout, NPUPrefillWindowLayout)
                and resolve_level() >= InvariantCheckLevel.WARN
            ):
                # A reset slot or a reused ring row must not be read as history;
                # the tags record the position each row currently holds.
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
            self.prepared = layer
        return self.workspace

    def commit(self, layer: int) -> None:
        layout = self.layout
        if not isinstance(layout, NPUWindowLayout):
            raise RuntimeError("request-window commit needs a staged layout")
        self._scatter_commit(layer, layout)


class NPURequestWindowController:
    """Bind forward metadata to the row-style window for one attention backend."""

    def __init__(
        self,
        *,
        window: NPURequestWindow,
        page_size: int,
        sliding_window: int,
        device: torch.device,
        graph_metadata,
        graph_tokens_per_req: int,
    ) -> None:
        self.window = window
        self.page_size = page_size
        self.sliding_window = sliding_window
        self.device = device
        # The backend rebinds graph_metadata when graph buffers are built.
        self.graph_metadata = graph_metadata
        self.graph_tokens_per_req = graph_tokens_per_req
        self._graph_page_tables: dict[tuple, torch.Tensor] = {}

    def _page_table(self, layout, width: int):
        base_pages = layout.base // self.page_size
        pages_per_req = layout.group_pages.clamp_min(1)
        columns = torch.arange(width, dtype=torch.int64, device=layout.base.device)
        pages = base_pages[:, None] + columns[None, :] % pages_per_req[:, None]
        return torch.where(layout.group_pages[:, None] > 0, pages, 0).to(torch.int32)

    def _max_seq_len(self, fm, forward_batch, rows: int) -> int:
        """Read the largest host-mirrored sequence length, falling back to device."""
        max_seq = _cpu_max(forward_batch.seq_lens_cpu, rows)
        mirror = getattr(fm, "seq_lens_cpu_int", None)
        max_seq = max(max_seq, _cpu_max(mirror, rows))
        if max_seq > 0:
            return max_seq
        seq_lens = forward_batch.seq_lens
        return int(seq_lens.max()) if seq_lens.numel() else 1

    def init_forward(self, fm, forward_batch) -> None:
        window = self.window
        window.graph_capture = False
        mode = forward_batch.forward_mode
        floor = None
        live = None
        history_needed = True
        if mode.is_extend_without_speculative():
            lens_cpu = forward_batch.extend_seq_lens_cpu
            floor = forward_batch.encoder_swa_row_floor
            prefix_cpu = getattr(forward_batch, "extend_prefix_lens_cpu", None)
            floor_cpu = getattr(forward_batch, "encoder_swa_row_floor_cpu", None)
            if (
                prefix_cpu is not None
                and len(prefix_cpu) == len(lens_cpu)
                and (floor is None or floor_cpu is not None)
                and (floor_cpu is None or len(floor_cpu) == len(lens_cpu))
            ):
                floors = floor_cpu if floor_cpu is not None else [0] * len(lens_cpu)
                history_needed = any(
                    n > 0 and p > max(0, f)
                    for n, p, f in zip(lens_cpu, prefix_cpu, floors)
                )
        elif mode.is_decode() or mode.is_target_verify():
            width = (
                1 if mode.is_decode() else int(forward_batch.spec_info.draft_token_num)
            )
            lens_cpu = (width,) * int(forward_batch.batch_size)
        else:
            return
        num_rows = sum(lens_cpu)
        req_cpu = forward_batch.req_pool_indices_cpu
        if req_cpu is None:
            req_cpu = forward_batch.req_pool_indices.cpu()
        positions = forward_batch.positions[:num_rows].to(torch.int64)
        if not mode.is_extend_without_speculative():
            live = forward_batch.out_cache_loc.reshape(-1)[:num_rows] >= self.page_size
        if floor is not None:
            floor = floor.reshape(-1).to(torch.int64)
            if floor.numel() < num_rows:
                floor = torch.cat([floor, floor.new_zeros(num_rows - floor.numel())])
            floor = floor[:num_rows]
        layout = window.build_layout(
            req_cpu,
            positions,
            floor=floor,
            extend_lens_cpu=lens_cpu,
            window=self.sliding_window,
            live=live,
            history_needed=history_needed,
        )
        window.activate(layout)
        fm.request_window_layout = layout
        fm.dsv41_window_kv_lens = layout.kv_lens
        fm.swa_loc = layout.write_loc
        indices = layout.indices.unsqueeze(1).contiguous()
        lengths = layout.lengths.unsqueeze(1).contiguous()
        fm.dsv41_win_sparse_indices = indices
        fm.dsv41_win_topk_length = lengths
        fm.swa_page_table = self._page_table(
            layout,
            max(
                layout.group_pages_max,
                -(
                    -self._max_seq_len(fm, forward_batch, forward_batch.batch_size)
                    // self.page_size
                ),
                1,
            ),
        )

    def init_graph_metadata(self, metadata, forward_batch) -> None:
        window = self.window
        window.graph_capture = True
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
        live = token_live_rows(forward_batch, rows, raw_bs, self.page_size, self.device)
        layout = window.build_layout(
            forward_batch.req_pool_indices[:bs],
            forward_batch.positions[:rows],
            extend_lens_cpu=(num_draft,) * bs,
            window=self.sliding_window,
            live=live,
            graph=True,
        )
        window.activate(layout)
        metadata.request_window_layout = layout
        metadata.swa_loc = layout.write_loc
        metadata.dsv41_window_kv_lens = layout.kv_lens
        metadata.dsv41_win_sparse_indices = layout.indices.unsqueeze(1).contiguous()
        metadata.dsv41_win_topk_length = layout.lengths.unsqueeze(1).contiguous()
        table_width = int(self.graph_metadata()["swa_page_table"].shape[1])
        metadata.swa_page_table = self._cached_page_table(layout, table_width)

    def _cached_page_table(self, layout, width: int) -> torch.Tensor:
        """The window page table is fixed by the bucket's base/group_pages."""
        key = (
            int(layout.base.numel()),
            layout.base.data_ptr(),
            layout.group_pages.data_ptr(),
            self.device,
        )
        table = self._graph_page_tables.get(key)
        if table is None:
            table = self._page_table(layout, width)
            self._graph_page_tables[key] = table
        return table

    def refresh_graph_in_graph(self, layout, forward_batch) -> None:
        """Rebuild a graph layout in place from the captured batch buffers."""
        mode = forward_batch.forward_mode
        bs = int(forward_batch.batch_size)
        if mode.is_decode():
            num_draft = 1
        elif mode.is_target_verify():
            num_draft = self.graph_tokens_per_req
        else:
            return
        rows = bs * num_draft
        loc = forward_batch.out_cache_loc.reshape(-1)[:rows]
        if loc.numel() < rows:
            loc = torch.cat([loc, loc.new_zeros(rows - loc.numel())])
        live = loc >= self.page_size
        layout.copy_(
            self.window.build_layout(
                forward_batch.req_pool_indices[:bs],
                forward_batch.positions[:rows],
                extend_lens_cpu=(num_draft,) * bs,
                window=self.sliding_window,
                live=live,
                graph=True,
            )
        )

    def activate(self, metadata) -> None:
        layout = getattr(metadata, "request_window_layout", None)
        if layout is not None:
            self.window.activate(layout)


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
    from sglang.srt.hardware_backend.npu.dsv4.dsv4_kv_layout import (
        NPUDSV4KVLayout,
        use_dsv41_mqsmla_kv_layout,
    )
    from sglang.srt.hardware_backend.npu.utils import is_npu_arch35

    if not is_npu_arch35():
        row_layout = NPUDSV4KVLayout.V41_BF16
    elif use_dsv41_mqsmla_kv_layout():
        row_layout = NPUDSV4KVLayout.V41_MQSMLA_SWA_FP8
    else:
        row_layout = NPUDSV4KVLayout.V41_SWA_FP8
    # A V4.1 draft worker still uses the V4 sparse-attention op, so its ring
    # rows keep the V4 format; budget them separately from the target window.
    draft_row_layout = (
        NPUDSV4KVLayout.V4_FP8 if is_npu_arch35() else NPUDSV4KVLayout.V4_BF16
    )
    row_dim, row_dtype = row_layout.kv_info(qk_nope_head_dim, qk_rope_head_dim)
    spec = dsv41_request_window_spec(
        num_slots=num_slots,
        layers=layers,
        page_size=page_size,
        capacity=capacity,
        workspace_rows=workspace_rows,
        row_dim=row_dim,
        row_dtype=row_dtype,
    )
    nbytes = spec.nbytes
    if draft_ring_size and draft_ring_layers:
        # Share the pool's page formula so the budget matches the
        # allocation (whole pages plus one spare).
        draft_dim, draft_dtype = draft_row_layout.kv_info(
            qk_nope_head_dim, qk_rope_head_dim
        )
        ring_rows = (num_slots * draft_ring_size + page_size + 1) // page_size
        row_bytes = draft_dim * draft_dtype.itemsize
        nbytes += ring_rows * page_size * draft_ring_layers * row_bytes
    return nbytes
