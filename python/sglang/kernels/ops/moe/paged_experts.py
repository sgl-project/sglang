"""Paged-experts residency kernels: the per-step decision and the expert page-in on the GPU.

Used by ``sglang.srt.layers.moe.paged_experts`` so a decode step pages experts without a host
sync and can be captured in a CUDA graph. All index tensors are int32 on the GPU.

``_backend`` picks the implementation by device type: the JIT CUDA kernels
(``moe/paged_experts.cuh``, CUDA and ROCm), the Ascend ones (``paged_experts_npu``), and on
Intel XPU, the only path there, Triton ports of decide and gather (``paged_experts_triton``).
The pre-copy plan and the disk tier's kernels (rows_to_slots, tiered_plan, await_rows) exist
for CUDA only: pre-copy and the tier are off or refused elsewhere.
"""

from __future__ import annotations

import torch

from sglang.kernels.jit.utils import cache_once, load_jit


@cache_once
def _backend(device_type: str):
    if device_type == "cuda":
        return load_jit(
            "paged_experts",
            cuda_files=["moe/paged_experts.cuh"],
            cuda_wrappers=[
                ("paged_experts_decide", "paged_experts_decide"),
                (
                    "paged_experts_decide_decayed_lfu",
                    "paged_experts_decide_decayed_lfu",
                ),
                ("paged_experts_gather", "paged_experts_gather"),
                ("paged_experts_rows_to_slots", "paged_experts_rows_to_slots"),
                ("paged_experts_tiered_plan", "paged_experts_tiered_plan"),
                ("paged_experts_await_rows", "paged_experts_await_rows"),
                ("paged_experts_precopy_plan", "paged_experts_precopy_plan"),
                (
                    "paged_experts_precopy_plan_decayed_lfu",
                    "paged_experts_precopy_plan_decayed_lfu",
                ),
                (
                    "paged_experts_host_device_pointer",
                    "paged_experts_host_device_pointer",
                ),
            ],
        )
    if device_type == "npu":
        from sglang.kernels.ops.moe import paged_experts_npu

        return paged_experts_npu
    if device_type == "xpu":
        from sglang.kernels.ops.moe import paged_experts_triton

        return paged_experts_triton
    raise NotImplementedError(
        f"Paged-experts kernels support 'cuda', 'npu' and 'xpu', got {device_type!r}"
    )


def paged_experts_decide(
    topk: torch.Tensor,
    topk_weights: torch.Tensor,
    step: torch.Tensor,
    slot_expert: torch.Tensor,
    expert_slot: torch.Tensor,
    slot_lastuse: torch.Tensor,
    src: torch.Tensor,
    dst: torch.Tensor,
    count: torch.Tensor,
    run_ids: torch.Tensor,
    run_w: torch.Tensor,
    host_ids: bool = False,
) -> None:
    """Make every expert in ``topk`` (``[T]`` routed ids, negative = padding, ``T <= K``) resident.

    Keeps the resident ones, gives each missing one the least recently used slot the step does
    not need, and updates the residency state in place: ``step`` ``[1]``, ``slot_expert`` and
    ``slot_lastuse`` ``[K]``, ``expert_slot`` ``[E]``. Writes the page-in plan to ``src``/``dst``
    ``[K]`` (expert -> slot) and its length to ``count`` ``[1]``, and the runner's inputs:
    ``run_ids`` ``[T]`` int32, the slot holding each entry's expert, and ``run_w`` ``[T]``
    float32, its weight from ``topk_weights`` ``[T]`` float32; padding entries (id outside
    ``[0, E)``) get slot 0 and weight 0.

    With ``host_ids`` (fused host copy) the plan is for the MoE kernel, not for a copy before
    it: an entry whose expert is paged in gets ``K + expert`` in ``run_ids``.
    """
    _backend(topk.device.type).paged_experts_decide(
        topk,
        topk_weights,
        step,
        slot_expert,
        expert_slot,
        slot_lastuse,
        src,
        dst,
        count,
        run_ids,
        run_w,
        int(host_ids),
    )


def paged_experts_decide_decayed_lfu(
    topk: torch.Tensor,
    topk_weights: torch.Tensor,
    step: torch.Tensor,
    slot_expert: torch.Tensor,
    expert_slot: torch.Tensor,
    slot_lastuse: torch.Tensor,
    slot_priority: torch.Tensor,
    priority_base: torch.Tensor,
    half_life: float,
    src: torch.Tensor,
    dst: torch.Tensor,
    count: torch.Tensor,
    run_ids: torch.Tensor,
    run_w: torch.Tensor,
    host_ids: bool = False,
) -> None:
    """Decayed-LFU variant of :func:`paged_experts_decide`.

    Maintains log2-scaled decayed usage priorities in ``slot_priority`` ``[K]`` float32
    relative to epoch ``priority_base`` ``[1]`` int32 with decay half-life ``half_life``
    steps, evicting the lowest-priority slot unused in the current step (lowest slot on ties).

    With ``host_ids`` (fused host copy) the plan is for the MoE kernel, not for a copy before
    it: an entry whose expert is paged in gets ``K + expert`` in ``run_ids``.
    """
    fn = getattr(_backend(topk.device.type), "paged_experts_decide_decayed_lfu", None)
    if fn is None:
        raise NotImplementedError(
            "Decayed-LFU paged-experts device kernels are currently supported on 'cuda' "
            f"only, got {topk.device.type!r}"
        )
    fn(
        topk,
        topk_weights,
        step,
        slot_expert,
        expert_slot,
        slot_lastuse,
        slot_priority,
        priority_base,
        float(half_life),
        src,
        dst,
        count,
        run_ids,
        run_w,
        int(host_ids),
    )


def paged_experts_gather(
    hosts: torch.Tensor,
    gpus: torch.Tensor,
    row_bytes: torch.Tensor,
    src: torch.Tensor,
    dst: torch.Tensor,
    count: torch.Tensor,
    blocks: int = 256,
) -> None:
    """Copy experts ``src[i]`` into slots ``dst[i]`` for ``i < count[0]``, for every paged tensor.

    ``hosts``/``gpus``/``row_bytes`` are int64 GPU tensors with one entry per paged tensor: the UVA
    device pointer of its pinned host store (``paged_experts_host_device_pointer``), the address of
    its GPU table, and its size per expert in bytes, even. Rows are copied in 16-byte loads when
    their size allows, else in 4- or 2-byte loads, by ``blocks`` blocks of 256 threads (fewer leave
    the SMs to a kernel running beside the copy).
    """
    _backend(hosts.device.type).paged_experts_gather(
        hosts, gpus, row_bytes, src, dst, count, int(blocks)
    )


def paged_experts_precopy_plan(
    logits: torch.Tensor,
    top_k: int,
    margin: float,
    max_copies: int,
    step: torch.Tensor,
    slot_expert: torch.Tensor,
    expert_slot: torch.Tensor,
    slot_lastuse: torch.Tensor,
    src: torch.Tensor,
    dst: torch.Tensor,
    count: torch.Tensor,
    last: torch.Tensor,
    last_stamp: torch.Tensor,
    counts: torch.Tensor,
) -> None:
    """Plan the pre-copy into a layer from its predicted routing (one block, ``E <= 1024``).

    ``logits`` ``[E]`` bfloat16: the layer's softmax router on the previous layer's input. Its top
    ``top_k + 1``, each one's margin in softmax probability over the ``(top_k + 1)``-th; best first, each predicted expert whose margin
    beats ``margin`` and that is in none of the layer's slots, at most ``max_copies``, gets the least
    recently used slot holding no predicted expert. The layer's residency (``step``, ``slot_expert``,
    ``expert_slot``, ``slot_lastuse``, as ``paged_experts_decide``) moves in place, the slot stamped
    with ``step`` as it is; the copy plan goes to ``src``/``dst`` ``[K]`` and ``count`` ``[1]`` for
    ``paged_experts_gather``. ``last`` ``[K]`` / ``last_stamp`` ``[1]`` hold the previous plan, tallied
    into ``counts`` ``[4]`` int32 (planned, used, wasted, below the margin or resident) before this
    one.
    """
    _backend(logits.device.type).paged_experts_precopy_plan(
        logits,
        int(top_k),
        float(margin),
        int(max_copies),
        step,
        slot_expert,
        expert_slot,
        slot_lastuse,
        src,
        dst,
        count,
        last,
        last_stamp,
        counts,
    )


def paged_experts_precopy_plan_decayed_lfu(
    logits: torch.Tensor,
    top_k: int,
    margin: float,
    max_copies: int,
    step: torch.Tensor,
    slot_expert: torch.Tensor,
    expert_slot: torch.Tensor,
    slot_lastuse: torch.Tensor,
    slot_priority: torch.Tensor,
    src: torch.Tensor,
    dst: torch.Tensor,
    count: torch.Tensor,
    last: torch.Tensor,
    last_stamp: torch.Tensor,
    counts: torch.Tensor,
) -> None:
    """Decayed-LFU variant of :func:`paged_experts_precopy_plan`.

    Selects victim slots by lowest ``slot_priority`` among slots not holding a predicted
    expert, and inserts speculative pre-copied experts cold so a hit on the subsequent
    decide promotes them to frequency 1 without double-counting.
    """
    fn = getattr(
        _backend(logits.device.type), "paged_experts_precopy_plan_decayed_lfu", None
    )
    if fn is None:
        raise NotImplementedError(
            "Decayed-LFU paged-experts precopy kernels are currently supported on 'cuda' "
            f"only, got {logits.device.type!r}"
        )
    fn(
        logits,
        int(top_k),
        float(margin),
        int(max_copies),
        step,
        slot_expert,
        expert_slot,
        slot_lastuse,
        slot_priority,
        src,
        dst,
        count,
        last,
        last_stamp,
        counts,
    )


def paged_experts_rows_to_slots(
    hosts: torch.Tensor,
    gpus: torch.Tensor,
    row_bytes: torch.Tensor,
    rows: torch.Tensor,
    slots: torch.Tensor,
    count: torch.Tensor,
) -> None:
    """Copy host row ``rows[i]`` into GPU slot ``slots[i]`` for ``i < count[0]``, for every
    paged tensor, one way: the row keeps its expert (inclusive host rows). Entries with a
    negative ``rows`` are skipped. Arguments as for ``paged_experts_gather``."""
    _backend(hosts.device.type).paged_experts_rows_to_slots(
        hosts, gpus, row_bytes, rows, slots, count
    )


def paged_experts_tiered_plan(
    src: torch.Tensor,
    dst: torch.Tensor,
    count: torch.Tensor,
    expert_row: torch.Tensor,
    row_expert: torch.Tensor,
    row_stamp: torch.Tensor,
    clock: torch.Tensor,
    doorbell: torch.Tensor,
    rows_out: torch.Tensor,
    publish_row_address: int = 0,
    publish_flag_address: int = 0,
    row_len: int = 0,
) -> None:
    """A device-planned step's page-in with the experts in host rows (the rest on disk), before
    its copies: each planned expert ``src[i]`` (``i < count[0]``) found in a host row
    (``expert_row`` ``[E]``) has that row stamped (``row_stamp`` ``[R]`` with the advanced
    ``clock`` ``[1]``) and written to ``rows_out`` ``[K]`` (-1: on disk or unused), for
    ``paged_experts_rows_to_slots(..., rows_out, dst, count)``; experts only on disk are
    recorded in ``doorbell`` ``[3, K]`` (missing, src, dst ``[K]``) for the host. The maps keep
    every expert where it is (inclusive rows; ``row_expert`` ``[R]`` completes the state row).
    With ``publish_row_address`` (pinned host memory, UVA) the same kernel then writes the
    layer's state row (``row_len`` int32 from ``doorbell``'s first entry: doorbell, maps, the
    clock last) there and the new clock to ``publish_flag_address``, after the row."""
    _backend(src.device.type).paged_experts_tiered_plan(
        src,
        dst,
        count,
        expert_row,
        row_expert,
        row_stamp,
        clock,
        doorbell,
        rows_out,
        int(publish_row_address),
        int(publish_flag_address),
        int(row_len),
    )


def paged_experts_await_rows(
    doorbell: torch.Tensor,
    maps: torch.Tensor,
    clock: torch.Tensor,
    reply_address: int,
    ack_address: int,
    plan: torch.Tensor,
    timeout_ns: int,
) -> None:
    """In a captured step, after ``paged_experts_tiered_plan``: if the layer left experts on disk
    (``doorbell`` ``[3, K]``), wait until the host's reply row (UVA address ``reply_address``:
    ticket, n, rows ``[K]``, slots ``[K]``, maps ``[E + 2R + 1]``) carries the ticket ``clock``
    ``[1]``, then write its plan to ``plan`` ``[1 + 2K]`` (n, rows, slots; for
    ``paged_experts_rows_to_slots``), its maps to ``maps``, clear the missing flags and write the
    ticket to ``ack_address``. Without a reply within ``timeout_ns`` the plan is empty and the
    flags stay."""
    _backend(doorbell.device.type).paged_experts_await_rows(
        doorbell, maps, clock, reply_address, ack_address, plan, timeout_ns
    )


def paged_experts_host_device_pointer(pinned: torch.Tensor) -> int:
    """The address under which the GPU/NPU reads the pinned host tensor ``pinned``."""
    accelerator = getattr(torch, "accelerator", None)
    device = (
        accelerator.current_accelerator(check_available=True)
        if accelerator is not None
        else None
    )
    if device is None:
        raise RuntimeError(
            "No available accelerator for paged_experts_host_device_pointer"
        )
    return int(_backend(device.type).paged_experts_host_device_pointer(pinned))
