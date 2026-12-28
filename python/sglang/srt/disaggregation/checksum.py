from __future__ import annotations

from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from sglang.srt.constants import is_health_check_request
from sglang.srt.managers.req import Req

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


def _payload_rows(payload) -> np.ndarray | torch.Tensor:
    """A state payload's rows as one flat int64 vector: a tensor, an array, an
    int list, or a list of these (a Mamba payload)."""
    if isinstance(payload, torch.Tensor):
        return payload.reshape(-1).to(torch.int64)
    if isinstance(payload, (list, tuple)) and payload and not np.isscalar(payload[0]):
        parts = [_payload_rows(part) for part in payload]
        if any(isinstance(part, torch.Tensor) for part in parts):
            return torch.cat([torch.as_tensor(part).to(torch.int64) for part in parts])
        return np.concatenate(parts)
    return np.asarray(payload, dtype=np.int64).reshape(-1)


def state_entry_rows(state_type, payload) -> Tuple[np.ndarray | torch.Tensor, int]:
    """The rows one state entry's transfer reads or writes from ``payload``,
    and how many rows each registered item holds: ``(rows, rows_per_item)``.
    Most payloads name whole items. A DSA tail payload names the live slots of
    one request's ring row, which the digest reads slot by slot."""
    from sglang.srt.disaggregation.base.conn import StateType
    from sglang.srt.disaggregation.utils import dsa_tail_slot_rows

    if state_type == StateType.DSA_TAIL:
        return dsa_tail_slot_rows(list(_payload_rows(payload).tolist()))
    return _payload_rows(payload), 1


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
    """Digests the KV pages and the state rows one request's transfer moves.
    Each state entry is read at the rows its transfer payload names
    (`state_entry_rows`), in payload order, so both peers digest the same
    bytes in the same order whatever rows each side holds them in."""

    def __init__(
        self,
        device: torch.device,
        kv_data_ptrs: Sequence[int],
        kv_item_lens: Sequence[int],
        state_data_ptrs: NestedInts = (),
        state_item_lens: NestedInts = (),
        state_types: Optional[Sequence] = None,
    ):
        assert len(kv_data_ptrs) == len(kv_item_lens)
        assert len(state_data_ptrs) == len(state_item_lens)
        self._device = torch.device(device)
        self._kv_data_ptrs = [int(ptr) for ptr in kv_data_ptrs]
        self._kv_item_lens = [int(item_len) for item_len in kv_item_lens]
        # One (buffers, item lens) pair per state entry.
        self._state_entries = [
            (_flatten_ints([ptrs]), _flatten_ints([lens]))
            for ptrs, lens in zip(state_data_ptrs, state_item_lens)
        ]
        for ptrs, lens in self._state_entries:
            assert len(ptrs) == len(lens)
        self._state_types = (
            list(state_types)
            if state_types is not None
            else [None] * len(self._state_entries)
        )
        assert len(self._state_types) == len(self._state_entries)
        # Positions of the digested entries among the payloads a compute takes.
        self._entry_positions = list(range(len(self._state_entries)))
        self._num_payloads = len(self._state_entries)
        assert self._kv_data_ptrs or self._state_entries
        # CUDA and ROCm only: on NPU, init_npu_backend (srt/hardware_backend/npu/utils.py) makes torch.cuda.is_available() false.
        self._use_item_tables = (
            self._device.type == "cuda" and torch.cuda.is_available()
        )
        # Tables by (state entry, rows per item); the KV pages' under (-1, 1).
        self._tables: Dict[Tuple[int, int], _ItemTable] = {}
        if self._use_item_tables:
            self._table(-1, 1)

    def _buffers(self, entry: int, rows_per_item: int) -> Tuple[List[int], List[int]]:
        """An entry's buffers and the bytes of one row each, for rows of
        ``1 / rows_per_item`` of a registered item."""
        if entry < 0:
            return self._kv_data_ptrs, self._kv_item_lens
        ptrs, lens = self._state_entries[entry]
        if any(n % rows_per_item for n in lens):
            raise ValueError(
                f"KV checksum: state entry {entry} item lengths {lens} do not "
                f"split into {rows_per_item} rows"
            )
        return ptrs, [n // rows_per_item for n in lens]

    def _table(self, entry: int, rows_per_item: int) -> _ItemTable:
        key = (entry, rows_per_item)
        if key not in self._tables:
            self._tables[key] = _ItemTable(
                *self._buffers(entry, rows_per_item), self._device
            )
        return self._tables[key]

    @classmethod
    def for_kv_args(cls, kv_args, device: torch.device) -> KvChecksumComputer:
        """Takes one payload per registered state entry. Leaves out a DFLASH
        draft KV ring's and corrector window's two entries (rows and floor):
        they are addressed per position, not by the request's state slots."""
        from sglang.srt.disaggregation.base.conn import StateType

        state_types = list(kv_args.state_types)
        keep = list(range(len(state_types)))
        for ring_type in (StateType.CORRECTOR_RING, StateType.DRAFT_RING):
            if ring_type in state_types:
                ring = state_types.index(ring_type)
                keep = [i for i in keep if i not in (ring, ring + 1)]
        computer = cls(
            device=device,
            kv_data_ptrs=kv_args.kv_data_ptrs,
            kv_item_lens=kv_args.kv_item_lens,
            state_data_ptrs=[kv_args.state_data_ptrs[i] for i in keep],
            state_item_lens=[kv_args.state_item_lens[i] for i in keep],
            state_types=[state_types[i] for i in keep],
        )
        computer._entry_positions = keep
        computer._num_payloads = len(state_types)
        return computer

    def _rows_on(self, rows, device) -> torch.Tensor:
        if not isinstance(rows, torch.Tensor):
            rows = torch.from_numpy(np.ascontiguousarray(rows))
        return rows.to(device=device, dtype=torch.int64).contiguous()

    def compute(
        self, kv_page_indices_gpu: torch.Tensor, state_payloads: Sequence = ()
    ) -> int:
        """``state_payloads`` holds one transfer payload per state entry (per
        registered entry for `for_kv_args`); an entry without one moves
        nothing and is not digested."""
        device = kv_page_indices_gpu.device
        assert device.type in ("cuda", "npu") and kv_page_indices_gpu.is_contiguous()
        state_payloads = list(state_payloads)
        if self._state_entries:
            assert len(state_payloads) == self._num_payloads, (
                f"KV checksum takes {self._num_payloads} state payloads, "
                f"got {len(state_payloads)}"
            )
        reads = [(-1, 1, kv_page_indices_gpu.to(torch.int64))]
        for entry, position in enumerate(self._entry_positions):
            payload = state_payloads[position]
            if payload is None:
                continue
            rows, rows_per_item = state_entry_rows(self._state_types[entry], payload)
            if len(rows) == 0:
                continue
            reads.append((entry, rows_per_item, self._rows_on(rows, device)))
        # Indices on another device keep the per-buffer path below.
        if self._use_item_tables and device.type == "cuda":
            from sglang.kernels.ops.memory.adler32 import adler32_items_checksum

            parts = [
                self._table(entry, rows_per_item).items(rows)
                for entry, rows_per_item, rows in reads
            ]
            return adler32_items_checksum(
                torch.cat([p for p, _ in parts]), torch.cat([n for _, n in parts])
            )
        all_ptrs: List[int] = []
        all_lens: List[int] = []
        all_indices: List[torch.Tensor] = []
        for entry, rows_per_item, rows in reads:
            ptrs, lens = self._buffers(entry, rows_per_item)
            all_ptrs += ptrs
            all_lens += lens
            all_indices += [rows] * len(ptrs)
        if device.type == "npu":
            from sgl_kernel_npu.operators.mem_cache import adler32_strided_checksum
        else:
            from sglang.kernels.ops.memory.adler32 import adler32_strided_checksum

        return adler32_strided_checksum(all_ptrs, all_lens, all_indices)
