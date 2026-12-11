from __future__ import annotations

import itertools
from typing import List, Optional, Sequence, Union

import torch

from sglang.srt.constants import is_health_check_request
from sglang.srt.managers.req import Req
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind
from sglang.srt.mem_cache.memory_pool import DSATokenToKVPool, MiniMaxSparseKVPool

NestedInts = Sequence[int] | Sequence[Sequence[int]]


def _flatten_ints(values: NestedInts) -> list[int]:
    flattened: list[int] = []
    for value in values:
        if isinstance(value, (list, tuple)):
            flattened.extend(int(item) for item in value)
        else:
            flattened.append(int(value))
    return flattened


def is_health_check_req(req: Req) -> bool:
    return is_health_check_request(req.rid)


def _to_page_indices_gpu(idx: torch.Tensor, page_size: int) -> torch.Tensor:
    idx = idx.to(torch.int64).contiguous().reshape(-1)
    if page_size == 1:
        return idx
    return (idx[::page_size] // page_size).contiguous()


def page_indices_for_request(
    scheduler, req: Req, end_idx: int, start_idx: int = 0
) -> torch.Tensor:
    # start_idx is the page-aligned prefix decode already held, which prefill
    # never sent; both sides digest [start_idx, end_idx) of their own row.
    page_size = scheduler.token_to_kv_pool_allocator.page_size
    kv_indices = scheduler.req_to_token_pool.req_to_token[
        req.kv.req_pool_idx, start_idx:end_idx
    ]
    # req_to_token contains virtual IDs with unified memory. Digest the same
    # physical pages as the transfer, including after arena compaction.
    kv_indices = scheduler.token_to_kv_pool_allocator.translate_kv_indices_for_transfer(
        kv_indices
    )
    return _to_page_indices_gpu(kv_indices, page_size)


def _state_slots(scheduler, req: Req) -> torch.Tensor:
    # The slot as the Mamba transfer payload names it: through the allocator's
    # state ids, which a unified pool keeps virtual in the request table.
    table = scheduler.req_to_token_pool
    slots = table.req_index_to_mamba_index_mapping[req.kv.req_pool_idx]
    state_ids = scheduler.token_to_kv_pool_allocator.state_ids(table.state_sub_pool)
    return state_ids.ids(slots).to(torch.int64).contiguous().reshape(-1)


def _window_rows(scheduler, req: Req, ids, window, seq_len, start_idx):
    page_size = scheduler.token_to_kv_pool_allocator.page_size
    window_start = max(start_idx, seq_len - window)
    window_start = (window_start // page_size) * page_size
    window_full = scheduler.req_to_token_pool.req_to_token[
        req.kv.req_pool_idx, window_start:seq_len
    ]
    return _to_page_indices_gpu(ids.ids(window_full), page_size)


def state_indices_for_request(
    scheduler, req: Req, seq_len: int, start_idx: int = 0
) -> Union[None, torch.Tensor, List[torch.Tensor]]:
    """The state rows the transfer of ``req`` digests: one tensor for every
    entry, or one per entry when the entries read different rows (a unified
    pool's windows, a window pool beside a recurrent state pool)."""
    from sglang.srt.mem_cache.static_kv_storage import kv_storage_of

    storage = kv_storage_of(
        scheduler.req_to_token_pool, scheduler.token_to_kv_pool_allocator
    )
    sub_pools = storage.entry_sub_pools()
    # Only a storage whose entries are sub-pools keeps a tail per window.
    windows = storage.retained_window_lengths() if sub_pools else {}
    if any(name in windows for name in sub_pools):
        # Each entry digests the units the transfer sends of its own sub-pool:
        # a window its kept tail, a recurrent state the request's slots.
        state = set(storage.state_sub_pools())
        return [
            (
                storage.state_unit_ids(name, req)
                if name in state
                else storage.resume_units(
                    name, req, token_start=start_idx, token_boundary=seq_len
                ).unit_ids
            )
            for name in sub_pools
        ]
    return _state_indices(scheduler, req, seq_len, start_idx)


def _kv_pages(scheduler, req: Req, seq_len: int, start_idx: int) -> torch.Tensor:
    kv_full = scheduler.req_to_token_pool.req_to_token[
        req.kv.req_pool_idx, start_idx:seq_len
    ]
    return _to_page_indices_gpu(
        kv_full, scheduler.token_to_kv_pool_allocator.get_kvcache().page_size
    )


def _state_indices(
    scheduler, req: Req, seq_len: int, start_idx: int = 0
) -> Union[None, torch.Tensor, List[torch.Tensor]]:
    from sglang.srt.disaggregation.base.conn import StateType
    from sglang.srt.mem_cache.static_kv_storage import (
        kv_storage_of,
        registers_plain_block_scales,
    )

    pool = scheduler.token_to_kv_pool_allocator.get_kvcache()
    router = pool.layer_router
    # A pool wrapping one token KV view keeps its other layers' state per request.
    if router.wrapped_view() is not None:
        return _state_slots(scheduler, req)
    # Block scales mirror _block_scale_suffix_payload: the pages past the decode
    # prefix, which both peers pass as start_idx. Canary labels ride with them.
    if router.sub_pool(IdSpaceKind.SLIDING_WINDOW) is None and (
        isinstance(pool, (DSATokenToKVPool, MiniMaxSparseKVPool))
        or registers_plain_block_scales(pool)
    ):
        return _kv_pages(scheduler, req, seq_len, start_idx)
    storage = kv_storage_of(
        scheduler.req_to_token_pool, scheduler.token_to_kv_pool_allocator
    )
    types = [entry.state_type for entry in storage.wire_entries()]
    if router.sub_pool(IdSpaceKind.SLIDING_WINDOW) is not None:
        window = _window_rows(
            scheduler,
            req,
            scheduler.token_to_kv_pool_allocator.id_spaces()[
                router.sub_pool(IdSpaceKind.SLIDING_WINDOW).name
            ],
            max(storage.retained_window_lengths().values()),
            seq_len,
            start_idx,
        )
        # A window pool beside a recurrent state pool registers both entries;
        # the state's is read at the request's slots, not at the window's pages,
        # and the full band's canary labels at the request's KV pages.
        rows = {}
        if StateType.MAMBA in types:
            rows[StateType.MAMBA] = _state_slots(scheduler, req)
        if StateType.KV_CANARY in types:
            rows[StateType.KV_CANARY] = _kv_pages(scheduler, req, seq_len, start_idx)
        if not rows:
            return window
        return [rows.get(t, window) for t in types]
    if types and all(t == StateType.KV_CANARY for t in types):
        return _kv_pages(scheduler, req, seq_len, start_idx)
    return None


# The shortest piece an item is read as; the kernel reads each piece on its own thread.
_MIN_PIECE_BYTES = 2048


def _pieces(item_len: int) -> int:
    """Equal 16-byte-aligned pieces of at least _MIN_PIECE_BYTES an item is read as."""
    return max(
        (
            p
            for p in range(2, item_len // _MIN_PIECE_BYTES + 1)
            if item_len % p == 0 and (item_len // p) % 16 == 0
        ),
        default=1,
    )


class _ItemTable:
    """Buffers read at the same indices, each item as equal pieces in byte order.
    A buffer with fewer pieces pads with empty ones, the Adler-32 identity."""

    def __init__(self, ptrs: Sequence[int], item_lens: Sequence[int], device):
        pieces = [_pieces(n) for n in item_lens]
        width = max(pieces, default=1)
        offsets, lens = [], []
        for base, n, p in zip(ptrs, item_lens, pieces):
            # Empty pieces point at their item's start, a valid address.
            offsets.append(
                [base + j * (n // p) for j in range(p)] + [base] * (width - p)
            )
            lens.append([n // p] * p + [0] * (width - p))
        shape = (len(ptrs), 1, width)
        # Built on the host and uploaded with blocking copies.
        self._ptrs = torch.tensor(offsets, dtype=torch.int64, device=device).view(shape)
        self._lens = torch.tensor(lens, dtype=torch.int32, device=device).view(shape)
        self._strides = torch.tensor(item_lens, dtype=torch.int64, device=device)

    def items(self, indices: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Each buffer's pieces at ``indices``: by buffer, then row, then piece."""
        ptrs = indices.reshape(-1).to(torch.int64)[None, :, None]
        ptrs = ptrs * self._strides[:, None, None]
        ptrs = ptrs + self._ptrs
        lens = self._lens.expand(-1, indices.numel(), -1)
        return ptrs.reshape(-1), lens.reshape(-1)


class KvChecksumComputer:
    def __init__(
        self,
        device: torch.device,
        kv_data_ptrs: Sequence[int],
        kv_item_lens: Sequence[int],
        state_data_ptrs: NestedInts = (),
        state_item_lens: NestedInts = (),
    ):
        assert len(kv_data_ptrs) == len(kv_item_lens)
        self._device = torch.device(device)
        self._kv_data_ptrs = [int(ptr) for ptr in kv_data_ptrs]
        self._kv_item_lens = [int(item_len) for item_len in kv_item_lens]
        self._state_data_ptrs = _flatten_ints(state_data_ptrs)
        self._state_item_lens = _flatten_ints(state_item_lens)
        # How many of the flattened state buffers each state entry holds.
        self._state_entry_sizes = [
            len(value) if isinstance(value, (list, tuple)) else 1
            for value in state_data_ptrs
        ]
        assert len(self._state_data_ptrs) == len(self._state_item_lens)
        assert self._kv_data_ptrs or self._state_data_ptrs
        # The KV pages' table, then each state entry's table once a compute reads them.
        self._tables: Optional[List[_ItemTable]] = None
        # Every state buffer in one table, for one state tensor indexing them all, once a compute reads it.
        self._state_table: Optional[_ItemTable] = None
        # CUDA and ROCm only: on NPU, init_npu_backend (srt/hardware_backend/npu/utils.py) makes torch.cuda.is_available() false.
        if self._device.type == "cuda" and torch.cuda.is_available():
            self._tables = [
                _ItemTable(self._kv_data_ptrs, self._kv_item_lens, self._device)
            ]
            if len(self._state_entry_sizes) == 1:
                # A single entry's table serves both forms.
                self._state_table = _ItemTable(
                    self._state_data_ptrs, self._state_item_lens, self._device
                )
                self._tables.append(self._state_table)

    def _one_state_table(self) -> _ItemTable:
        """The table over every state buffer, built at the first compute that reads it."""
        if self._state_table is None:
            self._state_table = _ItemTable(
                self._state_data_ptrs, self._state_item_lens, self._device
            )
        return self._state_table

    def _entry_tables(self) -> List[_ItemTable]:
        """The KV table, then each state entry's table, built at the first compute that reads them."""
        if len(self._tables) == 1 and self._state_entry_sizes:
            ends = list(itertools.accumulate(self._state_entry_sizes, initial=0))
            self._tables += [
                _ItemTable(
                    self._state_data_ptrs[a:b], self._state_item_lens[a:b], self._device
                )
                for a, b in zip(ends, ends[1:])
            ]
        return self._tables

    @classmethod
    def for_kv_args(cls, kv_args, device: torch.device) -> KvChecksumComputer:
        """Leaves out a DFLASH draft KV ring's and corrector window's two entries
        (rows and floor): they are addressed per position, not by the request's
        state slots."""
        from sglang.srt.disaggregation.base.conn import StateType

        keep = list(range(len(kv_args.state_types)))
        for ring_type in (StateType.CORRECTOR_RING, StateType.DRAFT_RING):
            if ring_type in kv_args.state_types:
                ring = kv_args.state_types.index(ring_type)
                keep = [i for i in keep if i not in (ring, ring + 1)]
        return cls(
            device=device,
            kv_data_ptrs=kv_args.kv_data_ptrs,
            kv_item_lens=kv_args.kv_item_lens,
            state_data_ptrs=[kv_args.state_data_ptrs[i] for i in keep],
            state_item_lens=[kv_args.state_item_lens[i] for i in keep],
        )

    def compute(
        self,
        kv_page_indices_gpu: torch.Tensor,
        state_indices_gpu: Union[None, torch.Tensor, Sequence[torch.Tensor]] = None,
    ) -> int:
        """``state_indices_gpu`` is one tensor for every state buffer, or one
        per state entry (`state_indices_for_request`)."""
        expected_device = kv_page_indices_gpu.device.type
        assert (
            expected_device in ("cuda", "npu") and kv_page_indices_gpu.is_contiguous()
        )
        per_entry: List[torch.Tensor] = []
        if self._state_data_ptrs:
            assert state_indices_gpu is not None
            if isinstance(state_indices_gpu, torch.Tensor):
                per_entry = [state_indices_gpu] * len(self._state_entry_sizes)
            else:
                per_entry = list(state_indices_gpu)
                assert len(per_entry) == len(self._state_entry_sizes)
            for indices in per_entry:
                assert (
                    indices.device.type == expected_device and indices.is_contiguous()
                )
        # Indices on another device keep the per-buffer path below.
        if self._tables is not None and expected_device == "cuda":
            from sglang.kernels.ops.memory.adler32 import adler32_items_checksum

            if self._state_data_ptrs and isinstance(state_indices_gpu, torch.Tensor):
                # The same items in the same order as each entry's own table reads them.
                pairs = [
                    (self._tables[0], kv_page_indices_gpu),
                    (self._one_state_table(), state_indices_gpu),
                ]
            else:
                pairs = zip(self._entry_tables(), [kv_page_indices_gpu, *per_entry])
            parts = [table.items(indices) for table, indices in pairs]
            return adler32_items_checksum(
                torch.cat([p for p, _ in parts]), torch.cat([n for _, n in parts])
            )
        all_ptrs = list(self._kv_data_ptrs) + self._state_data_ptrs
        all_lens = list(self._kv_item_lens) + self._state_item_lens
        all_indices: List[torch.Tensor] = [kv_page_indices_gpu] * len(
            self._kv_data_ptrs
        )
        for indices, size in zip(per_entry, self._state_entry_sizes):
            all_indices += [indices] * size
        if expected_device == "npu":
            from sgl_kernel_npu.operators.mem_cache import adler32_strided_checksum
        else:
            from sglang.kernels.ops.memory.adler32 import adler32_strided_checksum

        return adler32_strided_checksum(all_ptrs, all_lens, all_indices)
