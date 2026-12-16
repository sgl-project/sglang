"""DeepSeek-V4.1 DP decode: the MoE combine as a P2P scatter that the mHC post sums.

Under attention DP every TP rank computes its partial of every DP rank's MoE rows.
Unfused, a rank writes those partial rows (``moe_fused_mul_sum``), reduce-scatters
them and runs the mHC post on the sum. Here it stores rank p's rows straight into
rank p's slot (``moe_fused_mul_sum_p2p_scatter``) and the post adds the 8 slots
itself, in the reduce-scatter's order: `MoeScatteredSlots` carries them from the
transport to the post.

What the kernels rely on:

* All ranks must supply the same operand layouts (including alignment) and
  make the same scatter decision; one rank diverging leaves the others
  in its barrier. ``mul_sum_scatters`` therefore reads only layout (shape, dtype,
  strides, storage offset), never a pointer: storage bases come from the caching
  allocator, which aligns them to 512 bytes. ``DpMoeScatter.scatter`` copies an
  operand with a misaligned pointer into fresh storage instead of letting one rank
  fall back alone.
  The consumer's gates are free to be rank-local: both of its
  kernels write the same bits and neither is a collective.
* Slots stay valid until the next scatter. On each rank a group collective (the
  next layer's DP gather) follows every reader on the stream and precedes that
  scatter on all ranks, so a peer never overwrites a slot still being read.
* The semaphore is this path's alone; no other collective's barrier counts on it.
* A replicated shared expert that ran on the local rows (SGLANG_DP_SHARED_EXPERT_LOCAL)
  stays out of the scatter: the slots then hold routed partials only and the
  consumer adds ``local_shared`` to their rounded sum, as the unfused caller adds it
  to the reduce-scatter's output.
"""

from __future__ import annotations

from typing import Any, Dict, Mapping, Optional, Tuple

import torch

from sglang.srt.layers.layer_boundary.output import DeferredFinalize
from sglang.srt.runtime_context import get_parallel, get_resources

HIDDEN = 5120
WORLD = 8
_BUFFER_KEY = "dp_moe_scatter_mhc"
_SEMAPHORE_BYTES = 128  # sizeof(Semaphore)
# symm_workspace's alignment; keeps the slots off the semaphore's cache line.
_SLOTS_OFFSET = 1024


class MoeScatteredSlots(DeferredFinalize, frozen=True):
    """A MoE output left as the 8 ranks' partials in this rank's slots. ``complete``
    is the reduce half of the reduce-scatter; read it before the next scatter."""

    # [8, rows, 5120] bf16, a view of the symmetric buffer.
    slots: torch.Tensor
    # The scatter that filled the slots and its count then; None: nothing reuses them.
    source: Optional[DpMoeScatter] = None
    generation: int = 0
    # [rows, 5120] bf16 replicated shared-expert rows the slots leave out, or None.
    local_shared: Optional[torch.Tensor] = None

    def check_current(self) -> None:
        """Raise if a later scatter has reused the slots; every reader calls it first."""
        if self.source is not None and self.source.generation != self.generation:
            raise RuntimeError(
                "scattered MoE slots were read after the next scatter reused them"
            )

    def local_shared_fuses(self) -> bool:
        """Whether the slot kernels can read ``local_shared`` (none, or dense aligned
        bf16 rows); rank-local, since the consumer is no collective."""
        ls = self.local_shared
        return ls is None or (
            ls.shape == (self.slots.shape[1], HIDDEN)
            and ls.dtype == torch.bfloat16
            and ls.device == self.slots.device
            and ls.is_contiguous()
            and ls.data_ptr() % 16 == 0
        )

    def complete(self) -> torch.Tensor:
        self.check_current()
        from sglang.kernels.ops.communication.moe_scatter_mhc_decode import sum_slots8

        if self.local_shared_fuses():
            return sum_slots8(self.slots, self.local_shared)
        return sum_slots8(self.slots) + self.local_shared


def slot_buffer_bytes(*, world_size: int, max_rows: int) -> int:
    """Bytes of one rank's symmetric allocation: the semaphore, then ``world_size``
    slots of ``max_rows`` bf16 rows."""
    return _SLOTS_OFFSET + world_size * max_rows * HIDDEN * 2


def _offset_aligned(tensor: torch.Tensor) -> bool:
    """16-byte alignment of the view inside its storage. Rank-uniform when the
    ranks build the same views, unlike ``data_ptr()``; see the module docstring."""
    return tensor.storage_offset() * tensor.element_size() % 16 == 0


def _pointer_aligned(tensor: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
    """``tensor``, or a fresh contiguous copy when its pointer is not 16-byte aligned
    (its storage does not come from the caching allocator). Raising or declining on
    this rank alone would leave its peers in the scatter barrier."""
    if tensor is None or tensor.data_ptr() % 16 == 0:
        return tensor
    copy = tensor.clone(memory_format=torch.contiguous_format)
    assert copy.data_ptr() % 16 == 0, f"{copy.data_ptr():#x}"
    return copy


def mul_sum_scatters(
    mul_sum_kwargs: Optional[Mapping[str, Any]],
    shared: Optional[torch.Tensor],
    *,
    rows: int,
    world_size: int,
) -> bool:
    """Whether a deferred humming weighted sum and its shared add (None: routed
    only) are operands ``moe_fused_mul_sum_p2p_scatter`` takes for ``rows`` rows per
    rank. BF16 rows use 16-byte vector loads even for contiguous views. Rank-uniform:
    it reads layout only, never a pointer."""
    if mul_sum_kwargs is None or rows <= 0:
        return False
    inputs = mul_sum_kwargs["inputs"]
    weights = mul_sum_kwargs["topk_weights"]
    ids = mul_sum_kwargs["topk_ids"]
    num_tokens = rows * world_size
    return (
        ids is not None
        and inputs.dim() == 3
        and inputs.shape[0] == num_tokens
        and inputs.shape[2] == HIDDEN
        and inputs.dtype == torch.bfloat16
        and _offset_aligned(inputs)
        and weights.shape == (num_tokens, inputs.shape[1])
        and weights.dtype == torch.float32
        and ids.shape == weights.shape
        and ids.dtype == torch.int32
        and all(t.is_contiguous() for t in (inputs, weights, ids))
        and (
            shared is None
            or (
                shared.shape == (num_tokens, HIDDEN)
                and shared.dtype == torch.bfloat16
                and shared.is_contiguous()
                and _offset_aligned(shared)
            )
        )
    )


class DpMoeScatter:
    """One TP group's slots, CTA arrival counter and semaphore."""

    def __init__(
        self,
        *,
        buffer,
        counter: torch.Tensor,
        rank: int,
        world_size: int,
        max_rows: int,
    ) -> None:
        self.rank = rank
        self.world_size = world_size
        self.max_rows = max_rows
        # Scatters issued; under a CUDA graph it counts captures, not replays.
        self.generation = 0
        # Owns the symmetric memory behind every view below.
        self._buffer = buffer
        slot_bytes = world_size * max_rows * HIDDEN * 2
        self._peer_slots = [
            slab[_SLOTS_OFFSET : _SLOTS_OFFSET + slot_bytes].view(torch.bfloat16)
            for slab in buffer.slabs
        ]
        self._semaphore = buffer.slabs[rank][:_SEMAPHORE_BYTES]
        self._semaphore_mc_ptr = buffer.multicast_ptr
        # Rank-local [1] int32, zero between launches.
        self._counter = counter
        self._layouts: Dict[int, Tuple[Tuple[torch.Tensor, ...], torch.Tensor]] = {}

    def fits(self, rows: int) -> bool:
        return 0 < rows <= self.max_rows

    def _layout(self, rows: int) -> Tuple[Tuple[torch.Tensor, ...], torch.Tensor]:
        """(this rank's [rows, 5120] slot in every rank's buffer, this rank's own
        [W, rows, 5120] slots). Dense in ``rows``, so every rank must pass the same."""
        layout = self._layouts.get(rows)
        if layout is None:
            n = rows * HIDDEN
            outputs = tuple(
                flat[self.rank * n : (self.rank + 1) * n].view(rows, HIDDEN)
                for flat in self._peer_slots
            )
            slots = self._peer_slots[self.rank][: self.world_size * n].view(
                self.world_size, rows, HIDDEN
            )
            layout = self._layouts[rows] = (outputs, slots)
        return layout

    def scatter(
        self,
        mul_sum_kwargs: Mapping[str, Any],
        shared: Optional[torch.Tensor],
        *,
        rows: int,
        local_shared: Optional[torch.Tensor] = None,
    ) -> MoeScatteredSlots:
        """Store every rank's ``rows`` rows of the weighted sum plus ``shared`` into
        its slot and barrier; the returned slots hold all ranks' partials of this
        rank's rows from the next kernel on the stream on, and carry this rank's
        ``local_shared`` rows for the consumer to add."""
        from sglang.kernels.ops.communication.moe_scatter_mhc_decode import (
            moe_fused_mul_sum_p2p_scatter,
        )

        assert self.fits(rows)
        inputs = _pointer_aligned(mul_sum_kwargs["inputs"])
        shared = _pointer_aligned(shared)
        outputs, slots = self._layout(rows)
        moe_fused_mul_sum_p2p_scatter(
            inputs,
            mul_sum_kwargs["topk_weights"],
            mul_sum_kwargs["topk_ids"],
            shared,
            outputs=outputs,
            rank=self.rank,
            counter=self._counter,
            semaphore=self._semaphore,
            semaphore_mc_ptr=self._semaphore_mc_ptr,
            routed_scaling_factor=mul_sum_kwargs["routed_scaling_factor"],
        )
        self.generation += 1
        return MoeScatteredSlots(slots, self, self.generation, local_shared)


def init_dp_moe_scatter(
    group, ca_comm, *, max_rows: int, hidden: int, dtype: torch.dtype
) -> None:
    """Allocate ``group``'s slots (collective; before CUDA graph capture). Every rank
    calls it with the same arguments; a group that cannot host the path gets no
    state and keeps the reduce-scatter."""
    from sglang.srt.layers.dp_attention import _dp_multimem_buffer

    if (
        group.world_size != WORLD
        or hidden != HIDDEN
        or dtype != torch.bfloat16
        or max_rows <= 0
        # dp_moe_scatter_for never picks the scatter over the multicast
        # reduce-scatter; installed or not, that buffer was agreed on all ranks.
        or _dp_multimem_buffer(ca_comm, "rs") is not None
    ):
        return
    from sglang.srt.distributed.device_communicators.symm_workspace import (
        SymmetricBuffer,
        _on_all_ranks,
    )

    # Rank-local, so a failure here must be voted on before the rendezvous below,
    # which every rank has to enter together.
    try:
        counter = torch.zeros(1, dtype=torch.int32, device=group.device)
    except RuntimeError:
        counter = None
    if not _on_all_ranks(group.cpu_group, counter is not None):
        return
    buffer = SymmetricBuffer(
        group.cpu_group,
        group.device,
        slot_buffer_bytes(world_size=WORLD, max_rows=max_rows),
    )
    mc_ptr = buffer.multicast_ptr
    if not _on_all_ranks(
        group.cpu_group, mc_ptr != 0 and mc_ptr % _SEMAPHORE_BYTES == 0
    ):
        buffer.close()
        return
    get_resources().buffers[(_BUFFER_KEY, ca_comm)] = DpMoeScatter(
        buffer=buffer,
        counter=counter,
        rank=group.rank_in_group,
        world_size=WORLD,
        max_rows=max_rows,
    )


def dp_moe_scatter_for(
    *, global_rows: int, hidden: int, dtype: torch.dtype
) -> Optional[DpMoeScatter]:
    """The scatter state, when this forward's DP combine of ``global_rows`` rows
    would be the pull reduce-scatter whose rank-ordered sum the slot consumers
    repeat; else None. Rank-uniform."""
    from sglang.srt.layers.dp_attention import (
        _dp_multimem_buffer,
        _nvlink_dp_comm,
        is_dp_gatherv_active,
    )

    ca_comm = _nvlink_dp_comm()
    if ca_comm is None:
        return None
    state = get_resources().buffers.get((_BUFFER_KEY, ca_comm))
    if state is None or hidden != HIDDEN or dtype != torch.bfloat16:
        return None
    rows, rem = divmod(global_rows, state.world_size)
    if rem != 0 or not state.fits(rows):
        return None
    if (
        get_parallel().attn_cp_size > 1
        or is_dp_gatherv_active()
        # The multicast reduce-scatter sums in the switch's order, not rank order.
        or _dp_multimem_buffer(ca_comm, "rs") is not None
        or not ca_comm.can_reduce_scatter_input(
            numel=global_rows * hidden, dtype=dtype
        )
    ):
        return None
    return state
