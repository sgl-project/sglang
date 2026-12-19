from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import TYPE_CHECKING, Final

import torch

from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args
from sglang.kernels.ops.kv_canary import consts
from sglang.kernels.ops.kv_canary._dispatch import use_torch_reference
from sglang.kernels.ops.kv_canary.label_rows import (
    LABEL_BYTES,
    as_label_rows,
    needs_page_addressing,
)
from sglang.kernels.ops.kvcache.physical_ids import PreparedRead

if TYPE_CHECKING:
    from tvm_ffi.module import Module

CANARY_SLOT_BYTES: Final[int] = LABEL_BYTES


class CanaryPass(IntEnum):
    """What a launch checks and writes; every pass verifies before it writes.

    - ``HEAD``, before the forward: the prefix rows' identity, then the new
      rows' identity, their fingerprint unset.
    - ``TAIL``, after it: the prefix rows' identity and fingerprint, then each
      new row's identity again before storing its fingerprint.
    - ``SWEEP``: cached rows' identity and fingerprint; writes nothing.
    """

    HEAD = 0
    TAIL = 1
    SWEEP = 2


class CanaryLaunchTag(IntEnum):
    """One tag per (pass, band) launch, numbered ``band * len(CanaryPass) + pass``."""

    HEAD_FULL = 0
    TAIL_FULL = 1
    SWEEP_FULL = 2
    HEAD_SWA = 3
    TAIL_SWA = 4
    SWEEP_SWA = 5

    @property
    def canary_pass(self) -> CanaryPass:
        return CanaryPass(self.value % len(CanaryPass))

    @classmethod
    def of(cls, *, canary_pass: CanaryPass, band: int) -> CanaryLaunchTag:
        return cls(band * len(CanaryPass) + canary_pass)


def _assert_contiguous(tensor: torch.Tensor, name: str) -> None:
    if not tensor.is_contiguous():
        raise ValueError(f"kv-canary: {name} must be contiguous")


@dataclass(frozen=True, slots=True, kw_only=True)
class RealKvSource:
    """One piece of real KV the canary folds into its fingerprint.

    ``tensor`` holds one row per page of ``page_size`` slots; rows are stepped by
    ``tensor.stride(0)``, so dim 0 may be a per-layer view into a larger buffer. A slot owns
    ``num_segments`` byte segments of its row; for slot ``s`` the canary folds, segment by
    segment, exactly these bytes of the row viewed as uint8:

        row = s // page_size
        for g in range(num_segments):
            start = g * segment_stride_bytes + (s % page_size) * token_stride_bytes
            tensor[row, start : start + read_bytes_per_segment]

    ``PARTIAL`` mode folds the first 16 bytes of segment 0 only. Bytes of a row outside every slot's
    segments (padding, scales, another tensor's rows) are never read.

    - A per-slot row is one segment: ``page_size`` slots of ``token_stride_bytes`` bytes.
    - A static HND pool's K ``[pages, H, P, D]`` is one segment per head, ``P * D`` elements apart.
    - A ``vectorized_5d`` K ``[pages, H, D // x, P, x]`` (``x`` elements are 16 bytes) is one
      16-byte segment per head and chunk, ``P * 16`` bytes apart.

    Both fold a token's K bytes in the order of its NHD row, so the fingerprint does not depend on
    the layout. Several sources fold into one int64 fingerprint per slot via splitmix64.

    Pass a view of the pool, never a copy: a copy would fingerprint a stale snapshot. The CUDA fold
    issues 16-byte aligned loads, so the base address, ``token_stride_bytes``, ``read_bytes_per_segment``,
    ``segment_stride_bytes`` and the page stride are multiples of 16. There is no "skip this
    source" sentinel: callers leave the source out of ``real_kv_sources``.

    Fields:
        tensor: A 2-D view with one packed row per page, read as uint8.
        page_size: Slots per page, ``>= 1``.
        token_stride_bytes: Bytes between consecutive slots of one segment; a positive multiple of 16.
        read_bytes_per_segment: Leading bytes of each segment folded in ``ALL`` mode; a positive multiple of 16,
            ``<= token_stride_bytes``.
        num_segments: Segments per slot, ``>= 1``.
        segment_stride_bytes: Bytes between a slot's segments, at least ``page_size *
            token_stride_bytes`` when there are several; unused with one.
    """

    tensor: torch.Tensor
    page_size: int
    token_stride_bytes: int
    read_bytes_per_segment: int
    num_segments: int = 1
    segment_stride_bytes: int = 0

    def __post_init__(self) -> None:
        if self.page_size < 1:
            raise ValueError(
                f"kv-canary: RealKvSource.page_size must be >= 1, got {self.page_size}"
            )
        if self.token_stride_bytes <= 0 or self.token_stride_bytes % 16 != 0:
            raise ValueError(
                f"kv-canary: RealKvSource.token_stride_bytes must be a positive multiple of 16, "
                f"got {self.token_stride_bytes}"
            )
        if (
            self.read_bytes_per_segment <= 0
            or self.read_bytes_per_segment > self.token_stride_bytes
            or self.read_bytes_per_segment % 16 != 0
        ):
            raise ValueError(
                f"kv-canary: RealKvSource.read_bytes_per_segment must be a positive multiple of 16 in "
                f"(0, token_stride_bytes={self.token_stride_bytes}], got {self.read_bytes_per_segment}"
            )
        if self.num_segments < 1:
            raise ValueError(
                f"kv-canary: RealKvSource.num_segments must be >= 1, got {self.num_segments}"
            )
        segment_bytes = self.page_size * self.token_stride_bytes
        if self.num_segments > 1 and (
            self.segment_stride_bytes % 16 != 0
            or self.segment_stride_bytes < segment_bytes
        ):
            raise ValueError(
                f"kv-canary: RealKvSource.segment_stride_bytes must be a multiple of 16 of at "
                f"least page_size x token_stride_bytes={segment_bytes}, so a page's segments do "
                f"not overlap; got {self.segment_stride_bytes}"
            )
        if self.tensor.ndim != 2:
            raise ValueError(
                f"kv-canary: RealKvSource.tensor must be 2-D, got shape {tuple(self.tensor.shape)}"
            )
        if self.tensor.stride(1) != 1:
            raise ValueError(
                f"kv-canary: RealKvSource.tensor rows must be packed, got strides {self.tensor.stride()}"
            )
        if self.tensor.data_ptr() % 16:
            raise ValueError(
                "kv-canary: RealKvSource.tensor base address must be 16-byte aligned"
            )
        page_stride_bytes = int(self.tensor.stride(0)) * self.tensor.element_size()
        if page_stride_bytes % 16 != 0:
            raise ValueError(
                f"kv-canary: RealKvSource.tensor page stride must be a multiple of 16 bytes, "
                f"got {page_stride_bytes} bytes (shape={tuple(self.tensor.shape)}, "
                f"strides={tuple(self.tensor.stride())}, dtype={self.tensor.dtype})"
            )
        # Check the visible page width separately from the stride. A wider stride
        # can include another layer's data that the fold must never read.
        page_bytes = int(self.tensor.shape[1]) * self.tensor.element_size()
        last_segment = (self.num_segments - 1) * self.segment_stride_bytes
        min_page_bytes = last_segment + segment_bytes
        if page_bytes < min_page_bytes:
            raise ValueError(
                f"kv-canary: RealKvSource.tensor page is {page_bytes} bytes wide but "
                f"{self.num_segments} segment(s) of page_size={self.page_size} x "
                f"token_stride_bytes={self.token_stride_bytes} need {min_page_bytes} "
                f"(shape={tuple(self.tensor.shape)}, dtype={self.tensor.dtype})"
            )
        # Only the occupied span matters. A view may include trailing padding.
        if self.tensor.shape[0] > 1 and page_stride_bytes < min_page_bytes:
            raise ValueError(
                f"kv-canary: RealKvSource pages overlap: {page_stride_bytes}-byte "
                f"stride for a {min_page_bytes}-byte page"
            )


@dataclass(frozen=True, slots=True, kw_only=True)
class VerifyOrWriteContext:
    """Shared launch context for canary verify/write kernels.

    Fields:
        canary_buf: Label rows this launch verifies or writes, uint8: a [num_slots, label_bytes] buffer
            or a [pages, page_size, label_bytes] paged view, with non-overlapping, 8-byte aligned labels (see
            :func:`sglang.kernels.ops.kv_canary.label_rows.as_label_rows`).
        kernel_kind: CanaryLaunchTag identifying which launch fired. Stamped (as int) into every violation row
            so host can attribute a violation back to its source launch.
        violation_ring: Global append-only sink, shape [ring_capacity, VIOLATION_FIELDS], int64. Shared across
            all canary launches; fill-once.
        violation_write_index: Global monotonic violation counter, shape [1], int32.
        slot_run_counter: Health counter, shape [1], int64. Verify increments by active entries processed;
            write increments by write entries processed.
        kernel_run_counter: Health counter, shape [1], int64. Incremented by 1 per call.
        real_kv_sources: Real KV pieces folded into each slot's real_kv_hash, as a tuple of RealKvSource. Empty
            tuple disables the mixin. Multiple sources are folded sequentially via splitmix64 to produce one
            int64 fingerprint per slot.
        real_kv_hash_mode: RealKvHashMode (NONE / PARTIAL / ALL). Applies uniformly across all sources.
        enable_chain_position_assert: int32 [1] device flag gating the write kernel's chain-step
            write_position assert. 0 during warmup / cuda-graph capture; flipped to 1 in
            CanaryManager.mark_init_finished().
    """

    canary_buf: torch.Tensor
    kernel_kind: CanaryLaunchTag
    violation_ring: torch.Tensor
    violation_write_index: torch.Tensor
    slot_run_counter: torch.Tensor
    kernel_run_counter: torch.Tensor
    real_kv_sources: tuple[RealKvSource, ...]
    real_kv_hash_mode: consts.RealKvHashMode
    enable_chain_position_assert: torch.Tensor


@dataclass(frozen=True, slots=True, kw_only=True)
class ForwardChecks:
    """One record per request. The unbound workspace owns no physical IDs.

    The bound instance holds attention's storage through both HEAD and TAIL.
    Logical work is bounded independently of the number of physical pages.
    """

    verify_expected_tokens: torch.Tensor
    verify_expected_positions: torch.Tensor
    verify_prev_slot_indices: torch.Tensor
    verify_num_valid: torch.Tensor
    enable: torch.Tensor
    offsets: torch.Tensor
    history_offsets: torch.Tensor
    token_shift: int
    reference_limit: int
    address_lanes: torch.Tensor
    prepared: PreparedRead | None = None

    @property
    def verify_slot_indices(self):
        if self.prepared is None:
            raise RuntimeError("Forward checks require an active attention binding")
        return self.prepared.rows.flat()

    @property
    def page_size(self):
        if self.prepared is None:
            raise RuntimeError("Missing physical row layout")
        return self.prepared.rows.page_size

    @classmethod
    def allocate(
        cls,
        *,
        capacity: int,
        lanes: int,
        history: torch.Tensor,
        history_offsets: torch.Tensor,
        token_shift: int,
    ) -> ForwardChecks:
        if not 0 < capacity <= 2**31 - 1:
            raise ValueError(f"kv-canary: invalid forward row capacity {capacity}")
        device = history.device
        return cls(
            reference_limit=capacity,
            address_lanes=torch.empty((lanes, 8), dtype=torch.int64, device=device),
            verify_expected_tokens=history,
            verify_expected_positions=torch.empty(
                lanes, dtype=torch.int64, device=device
            ),
            verify_prev_slot_indices=torch.empty(
                lanes, dtype=torch.int64, device=device
            ),
            verify_num_valid=torch.zeros(1, dtype=torch.int32, device=device),
            enable=torch.ones(1, dtype=torch.int32, device=device),
            offsets=torch.zeros(lanes + 1, dtype=torch.int64, device=device),
            history_offsets=history_offsets,
            token_shift=token_shift,
        )

    @staticmethod
    def allocation_bytes(lanes: int) -> int:
        # History and its offsets belong to the runner.
        return (
            2 * torch.int32.itemsize
            + (3 * lanes + 1) * torch.int64.itemsize
            + PreparedRead.status_bytes(lanes)
        )


@dataclass(frozen=True, slots=True, kw_only=True)
class VerifyPlan:
    """Explicit tree entries. Adjacent rows can be siblings."""

    verify_slot_indices: torch.Tensor
    verify_expected_tokens: torch.Tensor
    verify_expected_positions: torch.Tensor
    verify_prev_slot_indices: torch.Tensor
    verify_num_valid: torch.Tensor
    enable: torch.Tensor
    offsets = None

    @staticmethod
    def allocation_bytes(verify_capacity: int) -> int:
        return 4 * verify_capacity * torch.int64.itemsize + 2 * torch.int32.itemsize

    @classmethod
    def allocate(cls, *, verify_capacity: int, device: torch.device) -> VerifyPlan:
        if verify_capacity <= 0:
            raise ValueError(
                f"kv-canary: VerifyPlan verify_capacity must be positive, got {verify_capacity}"
            )
        return cls(
            verify_slot_indices=torch.empty(
                verify_capacity, dtype=torch.int64, device=device
            ),
            verify_expected_tokens=torch.empty(
                verify_capacity, dtype=torch.int64, device=device
            ),
            verify_expected_positions=torch.empty(
                verify_capacity, dtype=torch.int64, device=device
            ),
            verify_prev_slot_indices=torch.empty(
                verify_capacity, dtype=torch.int64, device=device
            ),
            verify_num_valid=torch.empty(1, dtype=torch.int32, device=device),
            # enable defaults to 1 ("run verify") so test helpers that build a VerifyPlan
            # directly (no plan kernel) don't have to remember to set it. Plan kernel always
            # overwrites this so the default is observable only when no plan kernel runs.
            enable=torch.ones(1, dtype=torch.int32, device=device),
        )

    def zero_for_testing_(self) -> VerifyPlan:
        """WARN: ONLY use it when testing plan kernel. Do not use it when testing verify or
        write kernel to avoid hiding bugs."""
        self.verify_slot_indices.zero_()
        # Test helpers expect the "skip token check" sentinel after zero-out, matching
        # the verify-kernel contract.
        self.verify_expected_tokens.fill_(-1)
        self.verify_expected_positions.zero_()
        self.verify_prev_slot_indices.zero_()
        self.verify_num_valid.zero_()
        self.enable.zero_()
        return self


def launch_canary_verify_kernel(
    *,
    context: VerifyOrWriteContext,
    plan: VerifyPlan | ForwardChecks,
    check_verify_expected_token: bool,
    check_fingerprint: bool = True,
    skip_unknown_stored_token: bool = False,
) -> None:
    """Verify one canary buffer against a VerifyPlan.

    A fixed persistent grid of `kPersistentBlocks * kVerifyBlockSize` CUDA threads grid-strides over active
    verify entries. Each thread reads the slot's 4 stored int64 fields (token_id, position, prefix_hash,
    real_kv_hash), recomputes the expected prefix_hash from the predecessor slot (or from
    splitmix64(CANARY_CHAIN_ANCHOR) for chain heads, signaled by prev_slot_idx == -1), and atomically appends
    any mismatch (chain hash / position / real_kv_hash) to violation_ring. Read-only on canary_buf.

    Each label holds four int64 fields (token_id, position, prefix_hash, real_kv_hash).
    The chain link is next.prefix_hash == splitmix64_mix3(this.prefix_hash, this.token_id, this.position),
    where splitmix64_mix3 folds each input into a running accumulator
    via ``acc = splitmix64(acc ^ next)`` starting from ``splitmix64(prefix_hash)``. ``real_kv_hash`` is NOT
    folded into the chain (see ``compute_slot_hash`` rationale: keeps chain content-only and immune to
    legitimate radix prefix folding). Chain head anchors on
    splitmix64(CANARY_CHAIN_ANCHOR), where CANARY_CHAIN_ANCHOR is a hardcoded module-level constant (no
    runtime seed parameter — the canary is for bug detection, not adversarial security, so a fixed anchor
    is sufficient).

    Args:
        context: Shared verify/write launch context, including canary buffer, launch tag, violation sink,
            health counters, and real KV fingerprint sources.
        plan: Pre-allocated VerifyPlan; addresses baked into cuda-graph capture.
        check_fingerprint: Compare each row's real_kv_hash with its bytes. Off for the head pass: the
            rows a forward's head stamps carry no fingerprint until its tail seals them.
        skip_unknown_stored_token: Do not compare a row whose stored token is ``UNKNOWN_TOKEN`` with
            the request's: a draft step whose rows can hold its own guesses labels them so. Off, an
            unknown stored token against a known expected one is a token mismatch.

    Token-to-KV slot 0 is unconditionally skipped by the verify kernel: SGLang's TokenToKVPoolAllocator
    reserves it for padded-token dummy writes, and zero-initialized req_to_token entries therefore point to
    a non-real KV slot. Canary-attached pools mirror that contract by reserving canary slot 0.

    Implementation:
        - CUDA __global__ `canary_verify_kernel`: fixed 1-D grid `(kPersistentBlocks=64, 1, 1)` blocks ×
          `(kVerifyBlockSize=512, 1, 1)` threads (= 32768 threads total). Each thread grid-strides over
          verify entries `entry_idx ∈ [tid, tid + grid_threads, ...)` until
          `min(plan.verify_num_valid[0], verify_capacity)`.
        - Per thread, gather:
          (a) Load the four fields of the current slot through its label view.
          (b) Compute the chain hash from the predecessor label's token, position and previous
              hash. A predecessor of -1 starts the chain at splitmix64(CANARY_CHAIN_ANCHOR).
          (c) For each src in real_kv_sources: read the slot's segments from src.tensor (per the
              RealKvSource access invariant) and splitmix64-fold them into running_real_kv_hash.
        - Compare expected vs stored (chain hash, position, real_kv_hash) and accumulate fail_reason bits; if
          non-zero → record_violation().
        - record_violation(): idx = atomicAdd(violation_write_index, 1); if idx < ring_capacity, atomic-write
          the 8 int64 fields to violation_ring[idx] (kernel_kind, slot_idx, position, stored vs expected
          fields, fail_reason).
        - Counters: each thread maintains a local count of active entries it processed, warp-reduces via
          ``__shfl_down_sync`` (offsets 16..1), then the warp leader (lane 0) does a single atomicAdd of the
          warp's summed count into slot_run_counter. kernel_run_counter += 1: single thread (tid == 0) does an
          atomicAdd once per launch.

    Calling contract:
        - Pure side-effect; never raises. Host polls violation_write_index[0] > 0 for is_errored and
          violation_ring[0] for the first violation.
        - kernel_run_counter is bumped every call (canary-ran health signal).
        - Safe in cuda-graph capture; caller refills plan in-place before replay. The reference
          path is not (host work, D2H) and must not be launched under capture.

    Pinned by torch reference
    :func:`sglang.kernels.ops.kv_canary.verify_ref.launch_canary_verify_kernel_torch_reference`; CUDA must match
    byte-for-byte.
    """
    canary_buf = context.canary_buf
    real_kv_sources = context.real_kv_sources
    # Enforce the source-count cap before dispatching: the torch reference is
    # pinned to match the CUDA ABI byte-for-byte, so the limit is a cross-backend
    # contract, not a CUDA-only guard. Checking after the reference early-return
    # (XPU / CPU path) would silently skip it.
    if len(real_kv_sources) > consts.MAX_REAL_KV_SOURCES:
        raise ValueError(
            f"kv-canary: at most {consts.MAX_REAL_KV_SOURCES} RealKvSource entries supported by the CUDA ABI, "
            f"got {len(real_kv_sources)}"
        )

    if use_torch_reference(canary_buf.device):
        from sglang.kernels.ops.kv_canary.verify_ref import (
            launch_canary_verify_kernel_torch_reference,
        )

        launch_canary_verify_kernel_torch_reference(
            context=context,
            plan=plan,
            check_verify_expected_token=check_verify_expected_token,
            check_fingerprint=check_fingerprint,
            skip_unknown_stored_token=skip_unknown_stored_token,
        )
        return

    label_rows = as_label_rows(canary_buf)
    forward = isinstance(plan, ForwardChecks)
    slots = plan.verify_slot_indices
    _assert_contiguous(slots, "plan.verify_slot_indices")
    _assert_contiguous(plan.verify_expected_tokens, "plan.verify_expected_tokens")
    _assert_contiguous(plan.verify_expected_positions, "plan.verify_expected_positions")
    _assert_contiguous(plan.verify_prev_slot_indices, "plan.verify_prev_slot_indices")
    _assert_contiguous(plan.verify_num_valid, "plan.verify_num_valid")
    _assert_contiguous(plan.enable, "plan.enable")
    _assert_contiguous(context.violation_ring, "violation_ring")
    _assert_contiguous(context.violation_write_index, "violation_write_index")
    _assert_contiguous(context.slot_run_counter, "slot_run_counter")
    _assert_contiguous(context.kernel_run_counter, "kernel_run_counter")

    padded_bufs, source_params = _build_real_kv_source_abi(
        real_kv_sources=real_kv_sources, device=canary_buf.device
    )

    module = _jit_canary_verify_module(
        check_verify_expected_token,
        needs_page_addressing(label_rows),
        check_fingerprint,
        forward,
        check_verify_expected_token and skip_unknown_stored_token,
    )
    module.canary_verify_step_cuda(
        label_rows,
        slots,
        plan.verify_expected_tokens,
        plan.verify_expected_positions,
        plan.verify_prev_slot_indices,
        plan.offsets,
        plan.history_offsets if forward else None,
        plan.token_shift if forward else 0,
        plan.address_lanes if forward else None,
        plan.page_size if forward else 1,
        slots.dtype == torch.int64,
        plan.reference_limit if forward else 0,
        plan.verify_num_valid,
        plan.enable,
        int(context.kernel_kind),
        context.violation_ring,
        context.violation_write_index,
        context.slot_run_counter,
        context.kernel_run_counter,
        padded_bufs[0],
        padded_bufs[1],
        padded_bufs[2],
        padded_bufs[3],
        source_params,
        len(real_kv_sources),
        int(context.real_kv_hash_mode),
    )


@cache_once
def _jit_canary_verify_module(
    check_verify_expected_token: bool,
    paged: bool,
    check_fingerprint: bool,
    compact: bool = False,
    skip_unknown_stored_token: bool = False,
) -> Module:
    args = make_cpp_args(
        check_verify_expected_token,
        paged,
        check_fingerprint,
        compact,
        skip_unknown_stored_token,
    )
    return load_jit(
        "kv_canary_verify",
        *args,
        cuda_files=["kv_canary/canary_verify.cuh"],
        cuda_wrappers=[
            (
                "canary_verify_step_cuda",
                f"canary::CanaryVerifyKernel<{args}>::run",
            ),
        ],
    )


def _build_real_kv_source_abi(
    *,
    real_kv_sources: tuple[RealKvSource, ...],
    device: torch.device,
) -> tuple[list[torch.Tensor], torch.Tensor]:
    padded_bufs: list[torch.Tensor] = []
    params = torch.zeros(
        (consts.MAX_REAL_KV_SOURCES, consts.REAL_KV_SOURCE_FIELDS_PER_ENTRY),
        dtype=torch.int32,
        device="cpu",
    )

    for i, source in enumerate(real_kv_sources):
        padded_bufs.append(source.tensor.view(torch.uint8))
        params[i, consts.REAL_KV_SOURCE_FIELD_PAGE_SIZE] = source.page_size
        params[i, consts.REAL_KV_SOURCE_FIELD_TOKEN_STRIDE_BYTES] = (
            source.token_stride_bytes
        )
        params[i, consts.REAL_KV_SOURCE_FIELD_READ_BYTES_PER_SEGMENT] = (
            source.read_bytes_per_segment
        )
        params[i, consts.REAL_KV_SOURCE_FIELD_NUM_SEGMENTS] = source.num_segments
        params[i, consts.REAL_KV_SOURCE_FIELD_SEGMENT_STRIDE_BYTES] = (
            source.segment_stride_bytes
        )

    # Pad bufs (never read by the kernel — num_sources bounds the iteration); params already zero.
    dummy = torch.empty((1, 1), dtype=torch.uint8, device=device)
    for _ in range(len(real_kv_sources), consts.MAX_REAL_KV_SOURCES):
        padded_bufs.append(dummy)

    return padded_bufs, params
