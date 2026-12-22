# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Hybrid linear-attention pools: native kernels bound to bounded arenas.

MLA exposes its logical layers over two address-stable streamed arenas plus one
native arena per explicitly resident MLA layer. Streamed KDA layers share two
more arenas; selected KDA layers keep their full native HBM pool, including
cached/ping-pong checkpoint slots. Only streamed state has a canonical host
copy. All pools retain SGLang's physical slot identities.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

import torch

from sglang.srt.mem_cache.memory_pool import (
    HybridLinearKVPool,
    HybridReqToTokenPool,
    MambaPool,
    MLATokenToKVPool,
)
from sglang.srt.runtime_context import get_exec, get_memory
from sglang.srt.scala import state as scala_state
from sglang.srt.scala.arena_alloc import ScalaArenaStorage
from sglang.srt.scala.canonical import CanonicalHostStorage
from sglang.srt.scala.kimi import (
    KIMI_ARENA_COUNT,
    KIMI_LINEAR_48B_KDA_LAYER_IDS,
    KIMI_LINEAR_48B_MLA_LAYER_IDS,
    kda_resident_layer_ids,
    mla_arena_count,
    mla_resident_layer_ids,
)
from sglang.srt.scala.kimi_k3 import (
    KIMI_K3_KDA_LAYER_IDS,
    KIMI_K3_MLA_LAYER_IDS,
    kimi_k3_mla_resident_layer_ids,
    kimi_k3_resident_layer_ids,
)
from sglang.srt.scala.qwen38 import QWEN38_27B_GDN_LAYER_IDS, QWEN38_GDN_ARENA_COUNT

if TYPE_CHECKING:
    from sglang.srt.managers.req import Req


class ScalaKimiMLATokenToKVPool(MLATokenToKVPool):
    """Logical MLA layers over streamed arenas plus one arena per resident layer.

    Streamed layers alternate over ``streamed_arena_count`` arenas and keep a
    canonical DRAM copy.  Each MLA layer listed in ``--scala-resident-layers``
    owns its own arena, exactly as the native pool would hold it: no canonical
    copy, no transfers, never gated by the state machine.  Allocation and dtype
    handling are the native pool's; the pool only trims the physical layer
    count and aliases the logical layers, so BF16 and FP8 (uint8-stored) KV take
    the same path.
    """

    scala_arenas = True
    logical_layer_ids = KIMI_LINEAR_48B_MLA_LAYER_IDS
    resident_layer_ids: tuple[int, ...] = ()

    @property
    def scala_device(self) -> torch.device:
        return self.scala_storage.device

    def scala_arena_bytes(self) -> int:
        return self.scala_storage.arena_bytes()

    def scala_host_bytes(self) -> int:
        return self.scala_storage.host_bytes()

    def set_scala_paged_state_layout(self, layout) -> None:
        self.scala_storage.layout = layout

    def layer_buffer_rows(self, layer_index: int) -> int:
        # Only the arenas hold rows; the logical layers alias them once bound.
        if layer_index >= self.arena_count:
            return 0
        return super().layer_buffer_rows(layer_index)

    def _create_buffers(self):
        if self.layer_num != len(self.logical_layer_ids):
            raise ValueError(
                f"SCALA Kimi MLA pool requires exactly {len(self.logical_layer_ids)} "
                "layers"
            )
        self.resident_layer_ids = self._resident_layer_ids()
        self.streamed_layer_ids = tuple(
            layer
            for layer in self.logical_layer_ids
            if layer not in self.resident_layer_ids
        )
        # Read per instance so one knob serves the 7-layer and 24-layer models.
        self.streamed_arena_count = (
            mla_arena_count(len(self.streamed_layer_ids), layer_count=self.layer_num)
            if self.streamed_layer_ids
            else 0
        )
        self.arena_count = len(self.resident_layer_ids) + self.streamed_arena_count
        arena_of_layer = tuple(
            (
                self.resident_layer_ids.index(layer)
                if layer in self.resident_layer_ids
                else len(self.resident_layer_ids)
                + self.streamed_layer_ids.index(layer) % self.streamed_arena_count
            )
            for layer in self.logical_layer_ids
        )
        super()._create_buffers()
        self.scala_storage = ScalaArenaStorage(
            arena_count=self.arena_count,
            arena_of_layer=arena_of_layer,
            canonical_layers=len(self.streamed_layer_ids),
        )
        self.kv_buffer = self.scala_storage.bind(
            "kv_buffer", self.kv_buffer[: self.arena_count]
        )

    def _resident_layer_ids(self) -> tuple[int, ...]:
        selection = get_memory().scala_resident_layers
        if self.logical_layer_ids == KIMI_K3_MLA_LAYER_IDS:
            return kimi_k3_mla_resident_layer_ids(selection)
        return mla_resident_layer_ids(selection)

    @property
    def arenas(self) -> list[torch.Tensor]:
        """Every physical arena: residents first (in layer order), then streamed."""
        return list(self.scala_storage.arenas["kv_buffer"])

    @property
    def resident_arenas(self) -> list[torch.Tensor]:
        return self.arenas[: len(self.resident_layer_ids)]

    @property
    def streamed_arenas(self) -> list[torch.Tensor]:
        return self.arenas[len(self.resident_layer_ids) :]

    @property
    def resident_arena_bytes(self) -> int:
        return sum(
            arena.numel() * arena.element_size() for arena in self.resident_arenas
        )

    @property
    def canonical_host(self) -> CanonicalHostStorage | None:
        """Canonical copy of the streamed layers; ``None`` when all are resident."""
        return self.scala_storage.canonical.get("kv_buffer")

    def get_kv_size_bytes(self):
        return self.scala_arena_bytes()

    def get_contiguous_buf_infos(self):
        if self.resident_layer_ids:
            raise ValueError("SCALA PD requires fully streamed MLA pages")
        layers = self.canonical_host.layers
        return (
            [tensor.data_ptr() for tensor in layers],
            [tensor.nbytes for tensor in layers],
            [tensor[0].nbytes * self.page_size for tensor in layers],
        )

    def _resident_ordinals(self) -> tuple[int, ...]:
        return tuple(self.logical_layer_ids.index(l) for l in self.resident_layer_ids)

    def get_cpu_copy(self, indices, mamba_indices=None, req_pool_index=None):
        """Back up streamed rows from canonical DRAM and resident rows from HBM.

        One entry per canonical storage plus one
        ``resident_layer_<id>`` entry per resident layer.
        """
        rows = self.scala_storage.cpu_rows(indices)
        backup = self.scala_storage.get_cpu_copy(rows)
        for layer_id, ordinal in zip(
            self.resident_layer_ids, self._resident_ordinals()
        ):
            buffer = self.kv_buffer[ordinal]
            backup[f"resident_layer_{layer_id}"] = buffer[rows.to(buffer.device)].to(
                "cpu"
            )
        return backup

    def load_cpu_copy(
        self, kv_cache_cpu, indices, mamba_indices=None, req_pool_index=None
    ):
        """Restore streamed rows to canonical DRAM and resident rows to HBM."""
        rows = self.scala_storage.cpu_rows(indices)
        canonical = {}
        for name, values in kv_cache_cpu.items():
            if name.startswith("resident_layer_"):
                layer_id = int(name.removeprefix("resident_layer_"))
                buffer = self.kv_buffer[self.logical_layer_ids.index(layer_id)]
                buffer[rows.to(buffer.device)] = values.to(buffer.device)
            else:
                canonical[name] = values
        self.scala_storage.load_cpu_copy(canonical, rows)

    def _clear_buffers(self):
        super()._clear_buffers()
        self.scala_storage.release()


class ScalaHybridLinearKVPool(HybridLinearKVPool):
    """Hybrid wrapper over an arena-backed full-attention pool."""

    scala_arenas = True

    @property
    def scala_device(self) -> torch.device:
        return self.full_kv_pool.scala_device


class ScalaKimiK3MLATokenToKVPool(ScalaKimiMLATokenToKVPool):
    """K3's 24 logical MLA layers over the common streamed/resident arena pool."""

    logical_layer_ids = KIMI_K3_MLA_LAYER_IDS


class ScalaHybridMambaPool(MambaPool):
    """KDA/GDN request-slot state with family-local physical layer arenas."""

    arena_count = KIMI_ARENA_COUNT
    logical_layer_ids = KIMI_LINEAR_48B_KDA_LAYER_IDS

    def __init__(self, *, mamba_layer_ids: list[int], **kwargs: Any):
        logical_layer_ids = tuple(mamba_layer_ids)
        if logical_layer_ids == QWEN38_27B_GDN_LAYER_IDS:
            self.arena_count = QWEN38_GDN_ARENA_COUNT
            self.resident_layer_ids = ()
            if get_memory().scala_resident_layers is not None:
                raise ValueError(
                    "SCALA resident layers are supported only for Kimi KDA"
                )
        elif logical_layer_ids == KIMI_LINEAR_48B_KDA_LAYER_IDS:
            self.resident_layer_ids = kda_resident_layer_ids(
                get_memory().scala_resident_layers
            )
        elif logical_layer_ids == KIMI_K3_KDA_LAYER_IDS:
            self.resident_layer_ids = kimi_k3_resident_layer_ids(
                get_memory().scala_resident_layers
            )
        else:
            raise ValueError("SCALA requires an exact Kimi KDA or Qwen3.8 GDN topology")
        if (
            kwargs.get("speculative_num_draft_tokens") is not None
            or kwargs.get("speculative_eagle_topk") is not None
        ):
            raise ValueError("SCALA Kimi does not support speculative KDA state")
        if (
            kwargs.get("enable_linear_replayssm")
            or kwargs.get("enable_linear_replayssm_spec")
            or kwargs.get("replayssm_request_ring")
        ):
            raise ValueError("SCALA Kimi does not support ReplaySSM KDA state")
        if len(logical_layer_ids) <= self.arena_count:
            # SGLang would then defer every layer's decode checkpoint copy to
            # one launch at the last layer, after the arenas were refilled.
            raise ValueError(
                "SCALA recurrent state needs more logical layers than arenas"
            )
        self.logical_layer_ids = logical_layer_ids
        self.streamed_layer_ids = tuple(
            layer for layer in logical_layer_ids if layer not in self.resident_layer_ids
        )
        if not self.streamed_layer_ids:
            raise ValueError("All-resident KDA uses the native request/Mamba pool")
        super().__init__(
            mamba_layer_ids=list(logical_layer_ids[: self.arena_count]),
            **kwargs,
        )
        # Same native slot IDs and capacity on both pools, including cached and
        # ping-pong checkpoint slots. Resident layers have no canonical host copy.
        self.resident_pool = (
            MambaPool(mamba_layer_ids=list(self.resident_layer_ids), **kwargs)
            if self.resident_layer_ids
            else None
        )
        if self.resident_pool is not None:
            self.mem_usage += self.resident_pool.mem_usage
        self._layer_cache_indices = {
            layer: (self, ordinal % self.arena_count)
            for ordinal, layer in enumerate(self.streamed_layer_ids)
        }
        self._layer_cache_indices.update(
            {
                layer: (self.resident_pool, ordinal)
                for ordinal, layer in enumerate(self.resident_layer_ids)
            }
        )
        layer_count = len(self.streamed_layer_ids)
        pin_memory = torch.device(self.device).type == "cuda"
        self.canonical_hosts = tuple(
            CanonicalHostStorage(
                layer_count=layer_count,
                rows=tensor.shape[1],
                row_shape=tuple(tensor.shape[2:]),
                dtype=tensor.dtype,
                pin_memory=pin_memory,
            )
            for tensor in self.arena_tensors_by_state
        )
        # All fresh slots can read the same row. The layer view owns its
        # exact-size pinned allocation just like a canonical layer.
        self.zero_rows = tuple(
            CanonicalHostStorage(
                layer_count=1,
                rows=1,
                row_shape=tuple(tensor.shape[2:]),
                dtype=tensor.dtype,
                pin_memory=pin_memory,
            ).buffer[0]
            for tensor in self.arena_tensors_by_state
        )

    @property
    def arena_tensors_by_state(self) -> tuple[torch.Tensor, ...]:
        """State tensors ``[arena, slot, ...]``: conv windows..., temporal."""
        return (*self.mamba_cache.conv, self.mamba_cache.temporal)

    # SGLang issues these two device copies right before a prefill forward.
    # Under SCALA the arenas hold only two temporary physical layers and are
    # refilled by the unit's H2D, which already streams zeros for fresh slots
    # and the radix source's canonical rows for COW slots (see membership.py).
    def clear_slots(self, indices) -> None:
        if self.resident_pool is not None:
            self.resident_pool.clear_slots(indices)

    def copy_from(self, src_indices, dst_indices) -> None:
        if self.resident_pool is not None:
            self.resident_pool.copy_from(src_indices, dst_indices)

    def register_slot_state(self, state) -> None:
        raise ValueError("SCALA does not stream slot-indexed side states")

    def mamba2_layer_cache(self, index: int):
        """State of the layer at native ordinal ``index``, the id SGLang's layer
        router passes; streamed layers resolve to their arena."""
        return self.layer_cache(self.logical_layer_ids[index])

    def layer_cache(self, layer_id: int):
        pool, ordinal = self._layer_cache_indices[layer_id]
        # The base lookup takes a physical ordinal; this class's override does not.
        return MambaPool.mamba2_layer_cache(pool, ordinal)

    @property
    def resident_state_bytes(self) -> int:
        return (
            0
            if self.resident_pool is None
            else int(self.resident_pool.get_kv_size_bytes())
        )

    def get_kv_size_bytes(self):
        return int(super().get_kv_size_bytes()) + self.resident_state_bytes

    def get_cpu_copy(self, indices):
        """Back up streamed state from canonical DRAM for retraction."""
        scala_state.drain_canonical_writeback()
        # SGLang passes one request's slot as a 0-dim tensor; keep the slot axis.
        rows = indices.detach().to(device="cpu", dtype=torch.int64).reshape(-1)
        streamed = tuple(
            storage.buffer[:, rows].clone() for storage in self.canonical_hosts
        )
        resident = (
            self.resident_pool.get_cpu_copy(indices)
            if self.resident_pool is not None
            else None
        )
        return streamed, resident

    def load_cpu_copy(self, state_copy, indices):
        """Restore streamed state to canonical DRAM and resident state to HBM."""
        scala_state.drain_canonical_writeback()
        streamed, resident = state_copy
        rows = indices.detach().to(device="cpu", dtype=torch.int64).reshape(-1)
        for storage, values in zip(self.canonical_hosts, streamed):
            storage.buffer.index_copy_(1, rows, values)
        if resident is not None:
            self.resident_pool.load_cpu_copy(resident, indices)

    def get_contiguous_buf_infos(self):
        if self.resident_pool is not None:
            raise ValueError("SCALA PD requires fully streamed recurrent state")
        layers = [
            tensor for storage in self.canonical_hosts for tensor in storage.layers
        ]
        return (
            [tensor.data_ptr() for tensor in layers],
            [tensor.nbytes for tensor in layers],
            [tensor[0].nbytes for tensor in layers],
        )

    def _pd_expand_metadata(self, values):
        # Native metadata describes physical arena layers. PD describes all
        # logical layers, in the same tensor-major order as canonical_hosts.
        return [
            value
            for value in values[:: self.arena_count]
            for _ in self.logical_layer_ids
        ]

    def get_state_layer_ids(self):
        return list(self.logical_layer_ids) * len(self.canonical_hosts)

    def get_state_dim_per_tensor(self):
        return self._pd_expand_metadata(super().get_state_dim_per_tensor())

    def get_state_slice_outer_counts(self):
        return self._pd_expand_metadata(super().get_state_slice_outer_counts())

    def get_state_conv_shard_groups(self):
        return self._pd_expand_metadata(super().get_state_conv_shard_groups())


class ScalaHybridReqToTokenPool(HybridReqToTokenPool):
    """Native request-slot pool with KDA layers mapped to two arenas."""

    mamba_pool_cls = ScalaHybridMambaPool

    def _init_mamba_pool(self, *args, **kwargs):
        if get_exec().mamba.enable_int8_mamba_checkpoint:
            raise ValueError(
                "SCALA Kimi does not support an auxiliary HBM Mamba checkpoint pool"
            )
        super()._init_mamba_pool(*args, **kwargs)
        if self.mamba_ckpt_pool is not None:
            raise RuntimeError("SCALA Kimi unexpectedly allocated auxiliary KDA state")
        # CPU mirrors of the request-slot ids SGLang assigns per request row:
        # the active slot and the two ping-pong checkpoint slots.  Filled when
        # the ledger registers a request and at donation / lazy replacement
        # (per-request events, one device read each), never per step.
        self._scala_mamba_slots_cpu = torch.full(
            (self._alloc_size,), -1, dtype=torch.int64
        )
        self._scala_mamba_track_slots_cpu = torch.full(
            (self._alloc_size, 2), -1, dtype=torch.int64
        )
        self._scala_seen_slots: set[int] = set()
        self.scala_slot_allocations = 0
        self.scala_slot_reuse = 0  # slot ids handed out again after a free

    def _scala_note_slots(self, slots) -> None:
        for slot in slots:
            slot = int(slot)
            if slot < 0:
                continue
            self.scala_slot_allocations += 1
            if slot in self._scala_seen_slots:
                self.scala_slot_reuse += 1
            self._scala_seen_slots.add(slot)

    def record_scala_request_slots(self, reqs: Sequence[Req]) -> None:
        """Mirror the physical state slots SGLang assigned to ``reqs`` (active
        slot plus ping-pong checkpoint slots); one device read for all of them."""
        if not reqs:
            return
        rows = torch.tensor([req.kv.req_pool_idx for req in reqs], dtype=torch.int64)
        columns = [req.kv.mamba_pool_idx.reshape(1) for req in reqs]
        if self.enable_mamba_extra_buffer:
            columns = [
                torch.cat((slot, req.kv.mamba_ping_pong_track_buffer))
                for slot, req in zip(columns, reqs)
            ]
        slots = torch.stack(columns).to(device="cpu", dtype=torch.int64)
        self._scala_mamba_slots_cpu[rows] = slots[:, 0]
        if self.enable_mamba_extra_buffer:
            self._scala_mamba_track_slots_cpu[rows] = slots[:, 1:3]
        self._scala_note_slots(slots.reshape(-1).tolist())

    def set_mamba_ping_pong_slot(self, req, idx: int, value) -> None:
        super().set_mamba_ping_pong_slot(req, idx, value)
        slot = int(value.item()) if isinstance(value, torch.Tensor) else int(value)
        self._scala_mamba_track_slots_cpu[req.kv.req_pool_idx, idx] = slot
        self._scala_note_slots((slot,))

    def get_scala_mamba_slot(self, req_pool_idx: int) -> int:
        slot = int(self._scala_mamba_slots_cpu[req_pool_idx])
        if slot < 0:
            raise RuntimeError("SCALA KDA membership contains an unmapped request")
        return slot

    def mamba2_layer_cache(self, layer_id: int):
        return self.mamba_pool.layer_cache(layer_id)

    def get_scala_mamba_track_slot(self, req_pool_idx: int, track_idx: int) -> int:
        slot = int(self._scala_mamba_track_slots_cpu[req_pool_idx, track_idx])
        if slot < 0:
            raise RuntimeError("SCALA KDA checkpoint slot is unmapped for this request")
        return slot


class ScalaKimiK3HybridReqToTokenPool(ScalaHybridReqToTokenPool):
    """Native K3 request slots with KDA layers mapped to two arenas."""
