"""ROCm Inkling2 prefill sequence parallelism of the residual stream.

Rank r owns rows [r * S, (r + 1) * S) of the step's Tpad = W * S rows (T padded up to a multiple of W). Between the
collectives each rank keeps a window of S + HALO rows: HALO rows before its block (rank 0: after it), so the causal
short convolution of its block sees three rows of history. The attention and MoE outputs are reduced with a
row-block reduce-scatter (QuickReduce at the ROCM_QUICK_REDUCE_QUANTIZATION level: INT4 / INT6 / INT8; unquantized
for NONE or unset) into the window instead of an all-reduce; the attention input is computed
on the block and all-gathered (in FP8 with per-128-channel scales at a quantized level, exactly otherwise), the MoE
input is routed and MX-quantized on the block and its packed rows are all-gathered exactly. Conv states are updated
by the rank owning each sequence's last row and synchronized across ranks once at the end of the forward (decode
runs replicated).

It applies on gfx950 with the experts of every layer on AITER's fused MoE, EP over the attention TP ranks (today
TP8/EP8, where AITER's fused MoE is enabled) on one node with custom all-reduce enabled, to plain extend steps of
MIN_TOKENS up to the chunked-prefill size whose rows per rank give every part of the MoE gather a multiple of 16
bytes (``wanted`` and ``applies``). At a quantized level it changes the numerics: one quantization per sum instead
of two per all-reduce, and the attention input passes through FP8; with ROCM_QUICK_REDUCE_QUANTIZATION unset or
NONE the gathers are exact and the reduce-scatter is unquantized (QuickRsAg: fp16 transport and sum; AITER's: bf16
transport and fp32 sum).

The layers' reduce-scatters and gathers run on AITER's FlyDSL row-block collectives (FlyDSLQuickRsAg) where every
rank's AITER has them and they serve the group, else on QuickRsAg (``_Comms``).
"""

import logging
import math
import os
from contextlib import contextmanager

import msgspec
import torch

from sglang.kernels.ops.communication import quick_rs_ag_hip
from sglang.kernels.ops.communication.quick_rs_ag_hip import (
    FP,
    INT4,
    INT6,
    INT8,
    RAW,
    QuickRsAg,
)
from sglang.kernels.ops.quantization import inkling2_fp8_rows
from sglang.srt.distributed.parallel_state import in_the_same_node_as
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_exec, get_parallel, get_schedule
from sglang.srt.utils import is_gfx95_supported, is_hip

logger = logging.getLogger(__name__)

# Short-convolution width - 1: the rows of history a window carries before its block.
HALO = 3
# Shorter extend steps keep the all-reduces: the gathers and the conv-state sync cost more than they save there.
MIN_TOKENS = 8192
# The q / k / v gather of a global layer (3 bf16 rows per token) is the largest call on the layers' instance.
_GATHER_ROW_BYTES = 3 * 2
# The level names of AITER's FlyDSLQuickRsAg for QuickRsAg's level numbers.
_AITER_LEVELS = {FP: "FP", INT8: "INT8", INT6: "INT6", INT4: "INT4", RAW: "RAW"}


def _moe_rows_multiple(hidden: int, top_k: int) -> int:
    """The rows per rank a step's MoE gather needs: gather_rows moves each part in 16-byte atoms, so S rows of every
    part must be a multiple of 16 bytes. Per row the parts (inkling2_hip.sp_moe) take hidden / 2 bytes (the MXFP4
    input; MXFP8 takes hidden), hidden / 32 (its e8m0 scales) and 4 * top_k (the FP32 weights, the INT32 ids).
    Inkling-2-Small (hidden 4608, top-8): any S; top-k 2: an even S."""
    return max(
        16 // math.gcd(16, row) for row in (hidden // 2, hidden // 32, 4 * top_k)
    )


_QUICK_REDUCE_LEVELS = {"INT4": INT4, "INT6": INT6, "INT8": INT8}


def quick_reduce_level() -> int:
    """The reduce-scatter level SP runs at, from ROCM_QUICK_REDUCE_QUANTIZATION like the quick all-reduce: INT4 /
    INT6 / INT8 as set, anything else (unset or NONE included) FP (unquantized), so a server that asked for no
    quantized quick reduce gets no quantized reduces."""
    return _QUICK_REDUCE_LEVELS.get(
        os.environ.get("ROCM_QUICK_REDUCE_QUANTIZATION", "NONE"), FP
    )


class _Comms:
    """The layers' collectives (per layer AG RS AG RS) run on AITER's FlyDSLQuickRsAg where ``_aiter_layers``
    finds it, else on one QuickRsAg, whose calls must alternate. The gathers of the final hidden and of any
    captured hidden states (extra all-gathers per step) go through PyNccl, which has no alternation rule."""

    def __init__(self, max_tokens: int, hidden: int, top_k: int):
        group = get_parallel().attn_tp_group
        self.world, self.rank = group.world_size, group.rank_in_group
        # PyNccl: exact collectives that CUDA graphs can capture (a torch.distributed collective inside a captured
        # prefill graph trips the NCCL watchdog's event queries: hipErrorCapturedEvent).
        self.pynccl = group.require_pynccl_comm("Inkling2 prefill SP")
        self.level = quick_reduce_level()
        max_bytes = max_tokens * hidden * _GATHER_ROW_BYTES
        layers = _aiter_layers(group.cpu_group, self.world, max_bytes, self.level)
        self.layers = layers or QuickRsAg(group.cpu_group, max_bytes, self.level)
        self.max_tokens = max_tokens
        self.rows_multiple = _moe_rows_multiple(hidden, top_k)


class _AiterRsAg:
    """AITER's FlyDSLQuickRsAg (ROCm/aiter#9522) behind the QuickRsAg calls SpStep makes. Its calls need not
    alternate. Its INT4 reduce-scatter quantizes in groups of 16 with an E5M2 scale (QuickRsAg: 32 with an fp16
    scale), so its sums are not bitwise QuickRsAg's; the RAW gathers are exact on both."""

    def __init__(self, engine):
        self.engine = engine

    def reduce_scatter(self, full: torch.Tensor, halo_rows: int = 0) -> torch.Tensor:
        return self.engine.reduce_scatter(full, halo_rows=halo_rows)

    def all_gather(self, shard: torch.Tensor, level: int) -> torch.Tensor:
        return self.engine.all_gather(shard, level=_AITER_LEVELS[level])

    def all_gather_parts(self, *parts: torch.Tensor) -> tuple[torch.Tensor, ...]:
        return self.engine.all_gather_parts(*parts)


def _aiter_layers(group, world: int, max_bytes: int, level: int) -> _AiterRsAg | None:
    """AITER's FlyDSLQuickRsAg at reduce-scatter ``level`` if every rank's AITER has it and serves ``world`` ranks
    here (FlyDSL, gfx950, xGMI, 2, 4 or 8 ranks), else None. Collective over ``group``: the import and ``supported``
    are rank-local, so the ranks vote on them before the constructor, itself collective, which raises on every rank
    if any rank cannot build. So all ranks take the same collectives."""
    try:
        from aiter.dist.device_communicators.flydsl_backends import FlyDSLQuickRsAg

        ready = FlyDSLQuickRsAg.supported(world)
    except Exception:  # no AITER / FlyDSL on this rank: vote no
        ready = False
    votes = [None] * world
    torch.distributed.all_gather_object(votes, ready, group=group)
    if not all(votes):
        if any(votes):
            logger.warning(
                "Inkling2 prefill SP: AITER's FlyDSLQuickRsAg is unavailable on some ranks; using QuickRsAg"
            )
        return None
    try:
        engine = FlyDSLQuickRsAg(group, level=_AITER_LEVELS[level], max_bytes=max_bytes)
    except Exception:
        logger.warning(
            "Inkling2 prefill SP: AITER's FlyDSLQuickRsAg failed to build; using QuickRsAg",
            exc_info=True,
        )
        return None
    logger.info(
        "Inkling2 prefill SP: reduce-scatters and gathers on AITER's FlyDSLQuickRsAg (%s, %.1f MiB inbox)",
        _AITER_LEVELS[level],
        engine.inbox_bytes / 2**20,
    )
    return _AiterRsAg(engine)


_COMMS: _Comms | None = None
_ACTIVE: "SpStep | None" = None


def _max_tokens(hidden: int, world: int) -> int:
    """The largest step SP serves: the chunked-prefill size, within QuickRsAg's 1 GiB per call, a multiple of
    the world size (the padded step fills the buffer); 0 without chunked prefill."""
    chunk = get_schedule().chunked_prefill_size or 0
    if chunk <= 0:
        return 0
    cap = quick_rs_ag_hip._MAX_BYTES // (hidden * _GATHER_ROW_BYTES)
    return min(chunk, cap) // world * world


def wanted(hidden: int, conv_width: int, aiter_experts: bool) -> bool:
    """Whether a model of this shape runs prefill SP on this rank's setup: gfx950, every layer's experts on
    AITER's fused MoE (it takes the pre-quantized packed input), EP over the attention TP ranks of a world quick
    RS/AG serves with a PyNccl communicator, width-4 short convolutions, chunked prefill of at least MIN_TOKENS,
    and custom all-reduce's terms (not disabled, the TP group on one node): QuickRsAg exchanges HIP IPC handles.
    Every rank decides the same."""
    if not (
        is_hip() and is_gfx95_supported() and aiter_experts and conv_width == HALO + 1
    ):
        return False
    from sglang.srt.models.inkling_common import inkling2_moe_aiter

    parallel = get_parallel()
    world = parallel.attn_tp_size
    return (
        world > 1
        and parallel.moe_tp_size == 1
        and parallel.moe_ep_size == world
        and quick_rs_ag_hip.supported(world)
        and parallel.attn_tp_group.get_available_pynccl_comm() is not None
        and inkling2_moe_aiter.takes_quantized_input()
        and _max_tokens(hidden, world) >= MIN_TOKENS
        and not get_exec().comm.disable_custom_all_reduce
        # A collective, so last: every rank reaches it or none does.
        and all(in_the_same_node_as(parallel.attn_tp_group.cpu_group, source_rank=0))
    )


def init(hidden: int, top_k: int) -> None:
    """At model init, before the KV pool is sized: allocate the communication buffers."""
    global _COMMS
    if _COMMS is None:
        world = get_parallel().attn_tp_size
        _COMMS = _Comms(_max_tokens(hidden, world), hidden, top_k)


def active() -> "SpStep | None":
    return _ACTIVE


class SpStep(msgspec.Struct):
    """One SP forward: the row layout, the window's conv metadata and the conv-state staging."""

    comms: _Comms
    tokens: int
    shard: int
    offset: int  # first window row in the padded step
    block_start: int  # the block's first row within the window
    conv: dict  # SconvExtendMetadata for the window
    query_start_loc: torch.Tensor  # window-clamped, int32
    slots: (
        torch.Tensor
    )  # conv-state slots written this step (sequences, then track snapshots), int64
    owned: torch.Tensor  # slots whose source rows this rank owns, bool
    track_rows: torch.Tensor | None  # window rows of the track snapshots
    staged: list = []  # the conv caches this step wrote, in order

    @property
    def padded(self) -> int:
        return self.shard * self.comms.world

    @property
    def window_rows(self) -> int:
        return self.shard + HALO

    def block(self, window: torch.Tensor) -> torch.Tensor:
        return window[self.block_start : self.block_start + self.shard]

    def window(self, full: torch.Tensor) -> torch.Tensor:
        """This rank's window of a (T, ...) tensor every rank holds."""
        if full.shape[0] != self.padded:
            full = torch.nn.functional.pad(full, (0, 0, 0, self.padded - full.shape[0]))
        return full[self.offset : self.offset + self.window_rows].contiguous()

    def gather(self, block: torch.Tensor) -> torch.Tensor:
        """Exact all-gather of this rank's block rows ((S, H) or stacked (n, S, H)) -> (T, H) / (n, T, H)."""
        full = self.comms.layers.all_gather(block.contiguous(), level=RAW)
        return full[..., : self.tokens, :]

    def gather_hidden(self, block: torch.Tensor) -> torch.Tensor:
        """The step's rows of a hidden state (the final one, or a captured one) from every rank's (S, H) block
        -> (T, H), exactly. Not on the layers' QuickRsAg: an extra all-gather would break its RS / AG alternation
        from the next step on."""
        full = block.new_empty((self.padded, *block.shape[1:]))
        with self.comms.pynccl.change_state(enable=True):
            self.comms.pynccl.all_gather(full, block.contiguous())
        return full[: self.tokens]

    def gather_attention_input(self, block: torch.Tensor) -> torch.Tensor:
        """gather() of the attention input through FP8 e4m3 rows with per-128-channel scales where the packed format
        takes it (bf16, hidden a multiple of 512): quantized here, the packed bytes all-gathered exactly, the step's
        rows dequantized to bf16 (n, T, H) / (T, H). Exact bf16 when the quick reduce level is FP (see
        ``quick_reduce_level``)."""
        hidden = block.shape[-1]
        if (
            self.comms.level == FP
            or block.dtype != torch.bfloat16
            or not inkling2_fp8_rows.fits(hidden)
        ):
            return self.gather(block)
        packed = self.comms.layers.all_gather(
            inkling2_fp8_rows.quantize_rows(block.contiguous()), level=RAW
        )
        return inkling2_fp8_rows.dequantize_rows(packed, hidden)[..., : self.tokens, :]

    def gather_rows(self, *parts: torch.Tensor) -> tuple[torch.Tensor, ...]:
        """Exact all-gather of up to 4 per-row tensors of this rank's block (each (S, ...), any dtype, a multiple
        of 16 bytes) in one call, straight from and into the parts -> (T, ...) each."""
        full = self.comms.layers.all_gather_parts(*(p.contiguous() for p in parts))
        return tuple(f[: self.tokens] for f in full)

    def reduce_scatter(self, partial_sums: torch.Tensor) -> torch.Tensor:
        """(T, H) per-rank partial sums -> this rank's window of the sum (quantized levels: one quantization per sum)."""
        if partial_sums.dtype != torch.bfloat16:
            partial_sums = partial_sums.to(torch.bfloat16)
        if partial_sums.shape[0] != self.padded:
            partial_sums = torch.nn.functional.pad(
                partial_sums, (0, 0, 0, self.padded - partial_sums.shape[0])
            )
        return self.comms.layers.reduce_scatter(
            partial_sums.contiguous(), halo_rows=HALO
        )

    def stage_conv_state(self, cache: torch.Tensor) -> None:
        """After a conv module updated its cache from the window: its slots are read at sync time (each module
        writes its cache once per forward, so they hold the same bytes then)."""
        self.staged.append(cache)

    def sync_conv_states(self) -> None:
        """Every rank's caches get every owner's states: one exact sum (one owner + zeros) over all modules. The
        caches are grouped into strided views of their conv-state pools, so each group takes one gather of the
        slots and one write back instead of several kernels per module."""
        if not self.staged:
            return
        slots = self.slots.clamp(min=0)
        live = self.slots >= 0
        # index_select, not a 0-d tensor index: that reads the index on the host, which graph capture forbids.
        first = torch.argmax(live.to(torch.int32)).view(1)
        # Dead entries (padding sequences, untracked snapshots) rewrite the first live entry with its own value:
        # an index_put with duplicate indices is only deterministic when the duplicates carry equal values.
        index = torch.where(live, self.slots, self.slots.index_select(0, first))
        pools = _pool_views(self.staged)
        rows = (
            torch.cat([pool[:, slots] for pool in pools])
            if len(pools) > 1
            else pools[0][:, slots]
        )
        extra = (1,) * (rows.dim() - 2)
        # Exact zeros from non-owners, whatever their slot holds, so the sum is the owner's value.
        zero = torch.zeros((), dtype=rows.dtype, device=rows.device)
        rows = torch.where(self.owned.view(1, -1, *extra), rows, zero)
        with self.comms.pynccl.change_state(enable=True):
            self.comms.pynccl.all_reduce(rows)
        rows = torch.where(live.view(1, -1, *extra), rows, rows.index_select(1, first))
        start = 0
        for pool in pools:
            pool[:, index] = rows[start : start + pool.shape[0]]
            start += pool.shape[0]


def _pool_views(caches: list[torch.Tensor]) -> list[torch.Tensor]:
    """Strided (L, slots, ...) views covering the caches: caches sharing storage, shape, strides and dtype (one
    conv-state pool stream; the staging order interleaves the streams) whose storage offsets, in staging order,
    step by one fixed positive stride (the pool's layer stride) form one view; any other cache is a view of its
    own. Rows are gathered from and written back through the same views, so the grouping changes no value."""
    groups: dict = {}
    for cache in caches:
        key = (
            cache.untyped_storage().data_ptr(),
            tuple(cache.shape),
            cache.stride(),
            cache.dtype,
        )
        groups.setdefault(key, []).append(cache)
    views = []
    for run in groups.values():
        offsets = [cache.storage_offset() for cache in run]
        stride = offsets[1] - offsets[0] if len(run) > 1 else 0
        if (
            len(run) > 1
            and stride > 0
            and all(b - a == stride for a, b in zip(offsets, offsets[1:]))
        ):
            head = run[0]
            views.append(
                head.as_strided(
                    (len(run), *head.shape),
                    (stride, *head.stride()),
                    head.storage_offset(),
                )
            )
        else:
            views.extend(cache.unsqueeze(0) for cache in run)
    return views


def _owner_mask(last_rows: torch.Tensor, shard: int, rank: int) -> torch.Tensor:
    return (last_rows // shard) == rank


def _build_step(comms, tokens, meta, track_dst, track_mask):
    world, rank = comms.world, comms.rank
    shard = -(-tokens // world)
    offset = 0 if rank == 0 else rank * shard - HALO
    block_start = 0 if rank == 0 else HALO
    rows = shard + HALO
    pre = meta.precomputed
    si = pre["si"]
    if (
        si.shape[0] < shard * world
    ):  # eager steps of T % W != 0 tokens: the padding rows extend the last sequence
        si = torch.cat([si, si[-1:].expand(shard * world - si.shape[0])])
    conv = dict(
        safe_idx=pre["safe_idx"],
        cache_mask=pre["cache_mask"],
        cu=(pre["cu"] - offset).clamp(0, rows),
        si=si[offset : offset + rows],
    )
    qsl = meta.query_start_loc.long()
    seq_lens = qsl[1:] - qsl[:-1]
    # A sequence's state comes from its last row; zero-length (slot-padding) sequences keep their state.
    seq_owned = _owner_mask(qsl[1:] - 1, shard, rank) & (seq_lens > 0)
    slots = meta.cache_indices.long().clone()
    slots = torch.where(seq_lens > 0, slots, torch.full_like(slots, -1))
    owned = seq_owned
    track_rows = None
    if meta.track_conv_indices is not None:
        last = meta.track_conv_indices[:, -1].long()
        track_owned = _owner_mask(last, shard, rank) & track_mask
        dst = torch.where(
            track_mask, track_dst.long(), torch.full_like(track_dst.long(), -1)
        )
        slots, owned = torch.cat([slots, dst]), torch.cat([owned, track_owned])
        track_rows = (meta.track_conv_indices.long() - offset).clamp(0, rows - 1)
    return SpStep(
        comms=comms,
        tokens=tokens,
        shard=shard,
        offset=offset,
        block_start=block_start,
        conv=conv,
        query_start_loc=(qsl - offset).clamp(0, rows).to(torch.int32),
        slots=slots,
        owned=owned,
        track_rows=track_rows,
        staged=[],
    )


def applies(forward_batch, tokens: int) -> bool:
    # Plain extend only: no mixed decode rows, no speculative verify / draft or dLLM steps. Rows per rank (the
    # step's shard) a multiple of rows_multiple, or the MoE gather refuses the step; every rank decides the same.
    return (
        _COMMS is not None
        and forward_batch.forward_mode == ForwardMode.EXTEND
        and MIN_TOKENS <= tokens <= _COMMS.max_tokens
        and -(-tokens // _COMMS.world) % _COMMS.rows_multiple == 0
    )


@contextmanager
def step(forward_batch, tokens: int, conv_meta):
    """Run the body as one SP forward; conv states are synchronized when it ends."""
    global _ACTIVE
    _ACTIVE = _build_step(
        _COMMS,
        tokens,
        conv_meta,
        conv_meta.track_cache_indices,
        forward_batch.mamba_track_mask,
    )
    try:
        yield _ACTIVE
        _ACTIVE.sync_conv_states()
    finally:
        _ACTIVE = None
