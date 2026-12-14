from __future__ import annotations

import itertools
from typing import Dict, List, Optional, Sequence, Tuple, Union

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


def _payload_rows(payload) -> Union[np.ndarray, torch.Tensor]:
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


def state_entry_rows(
    state_type, payload
) -> Tuple[Union[np.ndarray, torch.Tensor], int]:
    """The rows one state entry's transfer copies from ``payload``, and how
    many rows each registered item holds: ``(rows, rows_per_item)``. Most
    payloads name whole items, in transfer order. A DSA tail payload names the
    live slots of one request's ring row, which the digest reads slot by slot."""
    from sglang.srt.disaggregation.base.conn import StateType
    from sglang.srt.disaggregation.utils import dsa_tail_slot_rows

    if state_type == StateType.DSA_TAIL:
        return dsa_tail_slot_rows(_payload_rows(payload).tolist())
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
        # Each entry's state type, which says how its transfer payload names rows.
        self._state_types = list(state_types or [None] * len(self._state_entry_sizes))
        assert len(self._state_types) == len(self._state_entry_sizes)
        # Which of the registered entries' payloads a compute reads (for_kv_args).
        self._entry_positions: Optional[List[int]] = None
        self._num_payloads = len(self._state_entry_sizes)
        # Tables of entries read in rows smaller than an item, by (entry, rows per item).
        self._slot_tables: Dict[Tuple[int, int], _ItemTable] = {}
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

    def _entry_buffers(self, entry: int, rows_per_item: int):
        """An entry's buffers and their row lengths, ``rows_per_item`` rows to an item."""
        ends = list(itertools.accumulate(self._state_entry_sizes, initial=0))
        a, b = ends[entry], ends[entry + 1]
        lens = self._state_item_lens[a:b]
        if any(n % rows_per_item for n in lens):
            raise ValueError(
                f"KV checksum: state entry {entry} item lengths {lens} do not "
                f"split into {rows_per_item} rows"
            )
        return self._state_data_ptrs[a:b], [n // rows_per_item for n in lens]

    def _entry_table(self, entry: int, rows_per_item: int) -> _ItemTable:
        if rows_per_item == 1:
            return self._entry_tables()[1 + entry]
        key = (entry, rows_per_item)
        if key not in self._slot_tables:
            self._slot_tables[key] = _ItemTable(
                *self._entry_buffers(entry, rows_per_item), self._device
            )
        return self._slot_tables[key]

    def _entry_rows(self, state_type, payload, device) -> Tuple[torch.Tensor, int]:
        """A transfer payload's rows on ``device``; no payload, no rows."""
        if payload is None:
            return torch.empty((0,), dtype=torch.int64, device=device), 1
        rows, rows_per_item = state_entry_rows(state_type, payload)
        rows = torch.as_tensor(rows)
        if rows.device != device:
            rows = rows.to(device)
        return rows.to(torch.int64).contiguous(), rows_per_item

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
        computer = cls(
            device=device,
            kv_data_ptrs=kv_args.kv_data_ptrs,
            kv_item_lens=kv_args.kv_item_lens,
            state_data_ptrs=[kv_args.state_data_ptrs[i] for i in keep],
            state_item_lens=[kv_args.state_item_lens[i] for i in keep],
            state_types=[kv_args.state_types[i] for i in keep],
        )
        # A compute takes the payloads of every registered entry, as a send does.
        computer._entry_positions = keep
        computer._num_payloads = len(kv_args.state_types)
        return computer

    def compute(
        self,
        kv_page_indices_gpu: torch.Tensor,
        state_indices_gpu: Union[None, torch.Tensor, Sequence] = None,
    ) -> int:
        """``state_indices_gpu`` is one tensor for every state buffer, or one
        transfer payload per state entry (per registered entry for
        `for_kv_args`): each entry is read at the rows its payload copies
        (`state_entry_rows`), and not at all without one."""
        expected_device = kv_page_indices_gpu.device.type
        assert (
            expected_device in ("cuda", "npu") and kv_page_indices_gpu.is_contiguous()
        )
        per_entry: List[Tuple[torch.Tensor, int]] = []
        if self._state_data_ptrs:
            assert state_indices_gpu is not None
            if isinstance(state_indices_gpu, torch.Tensor):
                per_entry = [(state_indices_gpu, 1)] * len(self._state_entry_sizes)
            else:
                payloads = list(state_indices_gpu)
                if self._entry_positions is not None:
                    assert len(payloads) == self._num_payloads, (
                        f"KV checksum takes {self._num_payloads} state payloads, "
                        f"got {len(payloads)}"
                    )
                    payloads = [payloads[i] for i in self._entry_positions]
                assert len(payloads) == len(self._state_entry_sizes)
                per_entry = [
                    self._entry_rows(state_type, payload, kv_page_indices_gpu.device)
                    for state_type, payload in zip(self._state_types, payloads)
                ]
            for indices, _ in per_entry:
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
                pairs = [(self._tables[0], kv_page_indices_gpu)] + [
                    (self._entry_table(entry, rows_per_item), indices)
                    for entry, (indices, rows_per_item) in enumerate(per_entry)
                ]
            parts = [table.items(indices) for table, indices in pairs]
            return adler32_items_checksum(
                torch.cat([p for p, _ in parts]), torch.cat([n for _, n in parts])
            )
        all_ptrs = list(self._kv_data_ptrs)
        all_lens = list(self._kv_item_lens)
        all_indices: List[torch.Tensor] = [kv_page_indices_gpu] * len(
            self._kv_data_ptrs
        )
        for entry, (indices, rows_per_item) in enumerate(per_entry):
            ptrs, lens = self._entry_buffers(entry, rows_per_item)
            all_ptrs += ptrs
            all_lens += lens
            all_indices += [indices] * len(ptrs)
        if expected_device == "npu":
            from sgl_kernel_npu.operators.mem_cache import adler32_strided_checksum
        else:
            from sglang.kernels.ops.memory.adler32 import adler32_strided_checksum

        return adler32_strided_checksum(all_ptrs, all_lens, all_indices)
