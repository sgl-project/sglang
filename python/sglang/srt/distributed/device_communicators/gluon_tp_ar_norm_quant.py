# SPDX-License-Identifier: Apache-2.0
"""Fused TP all-reduce + residual add + Gemma RMSNorm + per-1x128 FP8 quant.

Single-kernel replacement for the three-kernel decode sequence

    all_reduce(hidden) -> + residual -> Gemma RMSNorm -> per-1x128 FP8 quant

on gfx950 at TP4. The kernel reads peers' staging buffers directly over HIP IPC
and performs its own arrival/completion handshake, so there is no separate
collective launch.

Scope, enforced by :func:`is_supported`:
  * gfx950 (CDNA4) only -- the kernel uses cdna4 ``buffer_load``/``buffer_store``
    and wave64 GCN assembly.
  * TP world size exactly 4 -- the reduction is hand-unrolled over 4 peers and
    the epoch protocol counts in units of 3 remote peers.
  * hidden size exactly 2048, eps 1e-6, and M in {1,2,4,8,16}.
  * contiguous activations, residual and weight -- the kernel addresses
    them as ``row * 2048 + column`` from the data pointer and never reads
    strides.
ROCm >= 7.2 is supported: there SGLang preshuffles FP8 weights and the gfx95
bpreshuffle GEMM reads the activation scale column-major, so the scale this
kernel writes row-major is relayed out through upstream's
``materialize_bpreshuffle_fp8_scale`` before it is returned. The weights
themselves are never touched by this path.

Anything outside that envelope returns False and the caller keeps the stock
path. The existing ``SGLANG_DISABLE_FUSED_AR_QUANT`` opts out of the whole
fused AR+quant path, this backend included; no separate flag is introduced.

The kernel body lives in ``gluon_tp_ar_norm_quant_kernel.py``. It is tuned per
token count M; see ``SUPPORTED_M``.
"""

from __future__ import annotations

import heapq
import logging
from typing import Dict, List, Optional, Tuple

import torch
import torch.distributed as dist
from torch.distributed import ProcessGroup

from sglang.srt.distributed.device_communicators.hip_ipc import (
    SharedSetupError,
    agree,
    close_shared_tensor,
    create_shared_tensor,
    register_peer_pointers,
)
from sglang.srt.utils import is_hip

logger = logging.getLogger(__name__)

_is_hip = is_hip()

TP_SIZE = 4
HIDDEN_SIZE = 2048
EPS = 1.0e-6
# Tuned decode shapes. Above M=16 aiter's allreduce_fusion_kernel_1stage_per_group
# is faster than this kernel (measured -0.1% at M=32, -2.0% at M=64), so those
# shapes are declined and the caller keeps the existing path.
SUPPORTED_M = (1, 2, 4, 8, 16)
GROUP_SIZE = 128
# Words 0/1 count arrivals / completed reads; word 2 is local CTA progress;
# word 3 is unused. They must start at zero and persist across calls.
SYNC_WORDS = 4
# One lock row per CUDA-graph call site, reserved before capture so the pointer
# table baked into the captured launch stays valid. Rows are returned when their
# graphs are retired; a captured call that finds none free copies through the
# staging buffer instead.
CAPTURE_SITE_CAPACITY = 2048


def _gluon_available() -> bool:
    """Probe for Gluon + the CDNA4 intrinsics the kernel needs.

    Mirrors the probe idiom in ``aiter_mla_gluon.py``: SGLang does not pin a
    Triton version that guarantees Gluon (the published ROCm wheel declares
    triton 3.5.1), so this must be a runtime capability check, never an import
    dependency.
    """
    try:
        import triton.experimental.gluon  # noqa: F401
        from triton.experimental.gluon.language.amd.cdna4 import (  # noqa: F401
            buffer_load,
            buffer_store,
        )
    except Exception as exc:  # pragma: no cover - depends on installed triton
        logger.debug("Gluon TP AR+norm+quant unavailable: %s", exc)
        return False
    return True


def _arch_is_gfx950(device: torch.device) -> bool:
    try:
        name = torch.cuda.get_device_properties(device).gcnArchName
    except Exception:  # pragma: no cover
        return False
    return name.split(":", 1)[0] == "gfx950"


def is_available(world_size: int, device: torch.device) -> bool:
    """Shape-independent half of :func:`is_supported`.

    Lets the CUDA-graph capture path decide whether to build the rendezvous
    state *before* capture starts. The state must exist by then: it is created
    lazily on first use, and a state created mid-capture would not have its
    capture bookkeeping armed, silently falling back to the staging copy.
    """
    if not _is_hip or world_size != TP_SIZE:
        return False
    return _arch_is_gfx950(device) and _gluon_available()


def is_supported(
    hidden_states: torch.Tensor,
    residual: Optional[torch.Tensor],
    weight: torch.Tensor,
    eps: float,
    world_size: int,
    group_size: int = GROUP_SIZE,
) -> bool:
    """Support predicate. False means "caller should use the stock path"."""
    if not _is_hip or residual is None:
        return False
    if world_size != TP_SIZE:
        return False
    if hidden_states.dim() != 2 or hidden_states.shape[-1] != HIDDEN_SIZE:
        return False
    if hidden_states.shape[0] not in SUPPORTED_M:
        return False
    if group_size != GROUP_SIZE:
        return False
    if hidden_states.dtype is not torch.bfloat16:
        return False
    if residual.shape != hidden_states.shape or residual.dtype is not torch.bfloat16:
        return False
    if weight.numel() != HIDDEN_SIZE:
        return False
    # The kernel indexes all three from their data pointers as dense row-major
    # storage. A sliced or strided view passes every check above and would be
    # read at the wrong offsets, so decline it rather than produce wrong output.
    if not (
        hidden_states.is_contiguous()
        and residual.is_contiguous()
        and weight.is_contiguous()
    ):
        return False
    # The kernel bakes eps into the launch; only the Qwen3-Next value is tuned.
    if abs(eps - EPS) > 1e-12:
        return False
    if not _arch_is_gfx950(hidden_states.device):
        return False
    return _gluon_available()


class _SiteAllocator:
    """Hands out capture-site rows and takes them back.

    Pure bookkeeping, and deterministic: every rank performs the same sequence
    of captures, aborts and releases, so every rank hands out the same row for
    the same call site. That matters because row ``n`` of one rank's lock table
    is what its peers signal for call site ``n``.
    """

    def __init__(self, capacity: int):
        self.capacity = capacity
        self._next = 0
        self._returned: List[int] = []

    def take(self) -> Optional[int]:
        """The lowest free row, or None when every row is in use."""
        if self._returned:
            return heapq.heappop(self._returned)
        if self._next < self.capacity:
            site = self._next
            self._next += 1
            return site
        return None

    def give_back(self, sites) -> None:
        for site in sites:
            heapq.heappush(self._returned, site)

    @property
    def in_use(self) -> int:
        return self._next - len(self._returned)


class _Capture:
    """What one finished capture session registered: its rows, the peer
    mappings opened for it, and the activation buffers it keeps alive."""

    __slots__ = ("sites", "opened_bases", "inputs")

    def __init__(self, sites: List[int], opened_bases: List[int], inputs: list):
        self.sites = sites
        self.opened_bases = opened_bases
        self.inputs = inputs


class GluonTpArNormQuantState:
    """Rendezvous + peer pointer tables for the fused collective.

    Allocates, once per TP group:
      * a staging buffer that peers read this rank's pre-reduction activations from
      * one 4-word synchronization row for eager calls
      * ``capture_sites`` further rows, one per CUDA-graph call site

    and publishes the peer pointer tables the kernel indexes.

    Two table orderings, both load-bearing:
      * ``input_ptrs`` is in **global rank order** -- entry i is rank i's staging
        buffer, and the kernel sums entries 0..3 in that order to preserve the
        production reduction tree.
      * ``lock_ptrs`` is rotated **local-rank-first** -- entry 0 is always this
        rank's own lock row, entries 1..3 the three remote peers. The kernel
        relies on this: it notifies lanes 1..3 (the peers that are not self) and
        polls entry 0 for its own arrival counter.

    Construction is collective. Use :meth:`create`, which makes it a group
    decision: every rank gets a state, or every rank gets ``None``. Calling the
    constructor directly is safe only where a failure may abort the whole job.
    """

    def __init__(
        self,
        group: ProcessGroup,
        device: torch.device,
        max_rows: int,
        capture_sites: int = CAPTURE_SITE_CAPACITY,
    ):
        self.group = group
        self.device = device
        self.rank = dist.get_rank(group=group)
        self.world_size = dist.get_world_size(group=group)
        if self.world_size != TP_SIZE:
            raise ValueError(f"expected TP{TP_SIZE}, got {self.world_size}")
        self.max_rows = max_rows
        self._closed = False
        self._opened_bases: List[int] = []
        self._sites = _SiteAllocator(capture_sites)
        self._capturing = False
        self._capture_owner = None
        self._pending: list = []
        # Finished captures by owner; see release_captures().
        self._captures: Dict[Optional[int], List[_Capture]] = {}
        self._warned_full = False
        lock_bytes = SYNC_WORDS * torch.int32.itemsize

        try:
            self.staging, staging_peers, opened = create_shared_tensor(
                (max_rows, HIDDEN_SIZE), torch.bfloat16, device, group=group
            )
            self._opened_bases.extend(opened)
            self._lock, lock_peers, opened = create_shared_tensor(
                (SYNC_WORDS,), torch.int32, device, group=group
            )
            self._opened_bases.extend(opened)
            self._capture_locks, capture_peers, opened = create_shared_tensor(
                (capture_sites, SYNC_WORDS), torch.int32, device, group=group
            )
            self._opened_bases.extend(opened)

            self.input_ptr_table = torch.tensor(
                staging_peers, dtype=torch.uint64, device=device
            )
            self.lock_ptr_table = torch.tensor(
                self._rotate(lock_peers), dtype=torch.uint64, device=device
            )
            # Row `site` of every peer's capture-lock allocation, rotated the
            # same way.
            self.capture_lock_tables = torch.tensor(
                [
                    self._rotate([base + site * lock_bytes for base in capture_peers])
                    for site in range(capture_sites)
                ],
                dtype=torch.uint64,
                device=device,
            )
            # Per-call-site peer pointer rows for captured activations. Contents
            # are written after capture; the captured launch only bakes in the
            # address.
            self.capture_input_tables = torch.zeros(
                (capture_sites, TP_SIZE), dtype=torch.uint64, device=device
            )
            self._null_row = torch.zeros(TP_SIZE, dtype=torch.uint64, device=device)
            torch.cuda.synchronize(device)
        except BaseException:
            # Leave nothing mapped behind a failed construction.
            self.close()
            raise

    @classmethod
    def create(
        cls,
        group: ProcessGroup,
        device: torch.device,
        max_rows: int,
        capture_sites: int = CAPTURE_SITE_CAPACITY,
    ) -> Optional[GluonTpArNormQuantState]:
        """Build the state on every rank of ``group``, or on none of them.

        Collective: every rank of the group must call it at the same point.
        Returns ``None`` on every rank if any rank cannot serve the kernel or
        fails to set up, with nothing left mapped. A rank that kept a state
        while a peer fell back would launch the kernel and wait forever on
        counters that peer never signals, so the verdict has to be shared.
        """
        world_size = dist.get_world_size(group=group)
        unavailable = (
            None
            if is_available(world_size, device)
            else "Gluon TP AR+norm+quant is unavailable on this rank"
        )
        try:
            agree(group, unavailable, "Gluon TP AR+norm+quant readiness")
        except SharedSetupError as exc:
            logger.info("Gluon TP AR+norm+quant not used by this group: %s", exc)
            return None

        state, error = None, None
        try:
            state = cls(group, device, max_rows, capture_sites)
        except Exception as exc:  # noqa: BLE001 - reported to the group below
            error = exc
        try:
            agree(group, error, "Gluon TP AR+norm+quant setup")
        except SharedSetupError as exc:
            if state is not None:
                state.close()
            # A failed exchange already raised the same error on every rank;
            # report that rather than four copies of it.
            reason = error if isinstance(error, SharedSetupError) else exc
            logger.warning(
                "Gluon TP AR+norm+quant setup failed, disabled on every rank: %s",
                reason,
            )
            return None
        return state

    def _rotate(self, ptrs: List[int]) -> Tuple[int, ...]:
        """Reorder global-rank-ordered pointers to local-rank-first."""
        return tuple(
            ptrs[(self.rank + offset) % self.world_size]
            for offset in range(self.world_size)
        )

    # ---- CUDA-graph capture -------------------------------------------------
    #
    # Outside capture the caller must copy its activations into `staging`, which
    # peers already have mapped. That copy is a separate kernel launch per call
    # (~4.2 us, ~95x per decode step) and dominates the fused kernel's own cost.
    #
    # Inside capture we avoid it: the activation tensor at a given call site is
    # the *same buffer* on every replay, so we can publish that buffer over IPC
    # and have peers read it directly. The exchange is a collective and cannot
    # run mid-capture, but it does not need to: the kernel reads its peer
    # pointers out of a table *tensor*, and the captured launch bakes in that
    # table's address, not its contents. So we record pointers during capture
    # and fill the table after capture ends, before any replay.
    #
    # A capture session runs from begin_capture() to finish_capture() (or
    # abort_capture()). What a finished session registered stays until its
    # owner's graphs are retired with release_captures().

    @property
    def capturing(self) -> bool:
        return self._capturing

    @property
    def sites_in_use(self) -> int:
        return self._sites.in_use

    def begin_capture(self, owner=None) -> None:
        """Start a capture session.

        ``owner`` identifies whoever holds the graphs captured in this session,
        typically the graph runner. Pass it again to :meth:`release_captures`
        when those graphs are freed. Sessions without an owner are kept until
        :meth:`close`.
        """
        if self._capturing:
            raise RuntimeError("nested Gluon TP AR+norm+quant capture")
        self._capturing = True
        self._capture_owner = None if owner is None else id(owner)
        self._pending = []

    def record_site(self, hidden_states: torch.Tensor) -> Optional[int]:
        """Claim a row for this captured call and remember its input buffer.

        Returns None when every row is in use; the caller then captures the
        staging copy for this call instead, which is slower but correct.
        """
        site = self._sites.take()
        if site is None:
            if not self._warned_full:
                self._warned_full = True
                logger.warning(
                    "Gluon TP AR+norm+quant: all %d capture sites are in use; "
                    "further captured calls copy through the staging buffer.",
                    self._sites.capacity,
                )
            return None
        self._pending.append((site, hidden_states))
        return site

    def abort_capture(self) -> None:
        """Drop a capture session that will never be replayed."""
        pending, self._pending = self._pending, []
        self._capturing = False
        self._capture_owner = None
        self._sites.give_back(site for site, _ in pending)

    def finish_capture(self) -> None:
        """Exchange the captured buffers' pointers and fill their table rows.

        Collective, and every rank takes part even with nothing captured: the
        check that all ranks captured the same number of sites runs on the
        gathered lists, so a rank that returned early would leave its peers
        waiting for it instead of reporting the mismatch.
        """
        pending, self._pending = self._pending, []
        owner, self._capture_owner = self._capture_owner, None
        self._capturing = False
        sites = [site for site, _ in pending]
        opened: List[int] = []
        try:
            rows, opened = register_peer_pointers(
                [t for _, t in pending], group=self.group
            )
            if not pending:
                return
            for site, row in zip(sites, rows):
                self.capture_input_tables[site].copy_(
                    torch.tensor(row, dtype=torch.uint64, device=self.device)
                )
            # Peers must see the filled tables before the first replay.
            torch.cuda.synchronize(self.device)
        except BaseException:
            close_shared_tensor(opened)
            self._sites.give_back(sites)
            raise
        self._captures.setdefault(owner, []).append(
            _Capture(sites, opened, [t for _, t in pending])
        )

    def release_captures(self, owner) -> int:
        """Release what the capture sessions of ``owner`` registered.

        Call it once the graphs captured in those sessions are freed and can no
        longer be replayed, on every rank at the same point. It closes the peer
        mappings opened for them, drops the activation buffers they kept alive
        and returns their rows for reuse. Other owners' captures are untouched.

        The rows' synchronization words are left as they are. Every rank ran
        the same number of launches at each site, so the counters agree across
        ranks, and the kernel compares them with wrapping arithmetic; a later
        capture simply continues the sequence.

        Returns the number of rows released.
        """
        if owner is None:
            return 0
        released = 0
        for capture in self._captures.pop(id(owner), []):
            released += len(capture.sites)
            self._release(capture)
        return released

    def _release(self, capture: _Capture) -> None:
        if capture.sites and not self._closed:
            # A stale replay must fault on a null pointer rather than read
            # memory that has been handed back.
            for site in capture.sites:
                self.capture_input_tables[site].copy_(self._null_row)
        close_shared_tensor(capture.opened_bases)
        capture.inputs.clear()
        self._sites.give_back(capture.sites)

    def close(self) -> None:
        """Close every peer mapping this state opened. Idempotent."""
        if self._closed:
            return
        self._closed = True
        for captures in self._captures.values():
            for capture in captures:
                self._release(capture)
        self._captures.clear()
        self._pending = []
        close_shared_tensor(self._opened_bases)
        self._opened_bases = []


def fused_tp_ar_add_gemma_rmsnorm_group_fp8_quant(
    state: GluonTpArNormQuantState,
    hidden_states: torch.Tensor,
    residual: torch.Tensor,
    weight: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run the fused collective.

    Returns ``(fp8_out, scale_out, residual_out, bf16_out)``. ``bf16_out`` is the
    pre-quantization normed activation, which GDN-style layers need for their
    bf16 gating projection (``keep_bf16=True`` in the caller); it is produced by
    the same kernel, so obtaining it costs nothing extra.
    """
    from sglang.srt.distributed.device_communicators.gluon_tp_ar_norm_quant_kernel import (
        tp4_allreduce_add_gemma_rmsnorm_group_fp8_quant_gluon,
    )

    rows = hidden_states.shape[0]
    # `state.capturing` only says we are inside the graph_capture *context*.
    # That context also brackets real eager warmup executions (the CUDA graph
    # runner calls forward_fn() twice before torch.cuda.graph), and those must
    # use the staging copy: the per-site peer table is not filled until capture
    # finishes, so taking the no-copy path there dereferences a zeroed table.
    # Gate on the actual stream-capture state, the same way aiter's
    # custom_fused_ar_rms_* entry points do.
    site = None
    if state.capturing and torch.cuda.is_current_stream_capturing():
        site = state.record_site(hidden_states)
    if site is not None:
        # Publish this call site's own activation buffer instead of copying into
        # staging; peers will read it directly on every replay.
        local_input = hidden_states
        input_table = state.capture_input_tables[site]
        lock_table = state.capture_lock_tables[site]
    else:
        local_input = state.staging[:rows]
        local_input.copy_(hidden_states)
        input_table = state.input_ptr_table
        lock_table = state.lock_ptr_table
    normalized, residual_out, quantized, scales, _reduced = (
        tp4_allreduce_add_gemma_rmsnorm_group_fp8_quant_gluon(
            local_input,
            input_table,
            lock_table,
            residual,
            weight,
            eps=EPS,
        )
    )
    from sglang.srt.layers.quantization.fp8_utils import (
        _use_aiter_bpreshuffle_gfx95,
        materialize_bpreshuffle_fp8_scale,
    )

    if _use_aiter_bpreshuffle_gfx95:
        # On ROCm >= 7.2 the gfx95 bpreshuffle GEMM reads the activation scale
        # column-major; the kernel writes it row-major. Relayout with
        # upstream's own helper so both the CK and the Triton branch of
        # w8a8_block_fp8_linear interpret it correctly. G == 16 at hidden
        # 2048, so this copy is negligible.
        scales = materialize_bpreshuffle_fp8_scale(scales)
    return quantized, scales, residual_out, normalized
