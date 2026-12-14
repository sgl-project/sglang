# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
"""Ergo-1 decode steps of at most 8 rows on a Persistent experts kernel (SGLANG_OPT_ERGO_PERSISTENT_EXPERTS).

Applies to all-reduce EP (--moe-a2a-backend none) over exactly 8 ranks with MXFP4 experts on sm_107 (VR) or sm_103
(GB300, the kernel's own K32 build, ERGO_PE_SM103), with SGLANG_OPT_ERGO_PERSISTENT_EXPERTS_FAST (the kernel's FAST control-loop build, the only one in this tree). Every rank
keeps, besides the regular expert stack the other paths use, a ring window of expert blocks [own | r-1 | ...]
(SGLANG_OPT_ERGO_PERSISTENT_EXPERTS_WINDOWS blocks of 32) as contiguous unit images homed in each die's memory; the
kernel places each step's picks on that window so that no rank streams more than the balanced share, runs the experts
with the norm and the weighted sum, and all-reduces the routed output (and the shared expert's partial) itself.

Unit image (17408 B): two SW64 K-major boxes of 128 weight rows x 64 B of packed E2M1 (the unit's two halves of
K 256; 16-byte piece j of row r stored at j ^ ((r >> 1) & 3)), then the two 512 B UE8M0 scale chunks (128x4 layout).
On sm_103 the weight half is instead the unit's two K-halves, each 128 rows x 64 B of packed E2M1 row-major, which
one load of the kernel's 16U4_ALIGN16B tensor map unpacks and swizzles on the way into shared memory.
Die d holds FC1 tiles [16 d, 16 d + 16) as units [0, 512) and FC2 tiles [32 d, 32 d + 32) as units [512, 1024) of
every window expert. Layout contract with csrc/moe/ergo_persistent_experts.cuh.
"""

from __future__ import annotations

import logging
from typing import Optional

import torch
import torch.distributed as dist

from sglang.srt.environ import envs

logger = logging.getLogger(__name__)

_HIDDEN = 8192
_INTER = 4096
_EXPERTS = 256
_RANKS = 8
_BLOCK = _EXPERTS // _RANKS
_MAX_ROWS = 8
_UNIT_BYTES = 17408
_UNITS_PER_EXPERT_DOMAIN = 1024
_CAPABILITIES = ((10, 7), (10, 3))

# sm_103: the kernel reads bits 0-7 of l2_ahead as the lookahead and needs lookahead + its 4 ring stages <= its 256
# threads, so the server only passes 0..252.
_L2_AHEAD_MAX = 252
_L2_AHEAD_DEFAULT = 4
_L2_AHEAD: Optional[int] = None


def _row_major_units() -> bool:
    """sm_103 (GB300) takes the weight half of a unit image row-major; sm_107 pre-swizzled SW64 boxes."""
    return torch.cuda.get_device_capability() == (10, 3)


def _l2_ahead() -> int:
    """SGLANG_OPT_ERGO_PERSISTENT_EXPERTS_L2_AHEAD (sm_103), checked once; an out-of-range value falls back to the
    default."""
    global _L2_AHEAD
    if _L2_AHEAD is None:
        value = envs.SGLANG_OPT_ERGO_PERSISTENT_EXPERTS_L2_AHEAD.get()
        if not 0 <= value <= _L2_AHEAD_MAX:
            logger.warning(
                "SGLANG_OPT_ERGO_PERSISTENT_EXPERTS_L2_AHEAD=%d is outside 0..%d; using %d",
                value,
                _L2_AHEAD_MAX,
                _L2_AHEAD_DEFAULT,
            )
            value = _L2_AHEAD_DEFAULT
        _L2_AHEAD = value
    return _L2_AHEAD


def _fast_flags() -> int:
    """The kernel's l2_ahead word: the L2 lookahead in bits 0-7 (sm_107: SGLANG_OPT_ERGO_PERSISTENT_EXPERTS_L2_AHEAD_SM107,
    0..248; sm_103: SGLANG_OPT_ERGO_PERSISTENT_EXPERTS_L2_AHEAD, 0..252), log2 of the MMA warp's unit group in bits
    20-21 (..._FAST_GROUP: 1, 2 or 4)."""
    group = envs.SGLANG_OPT_ERGO_PERSISTENT_EXPERTS_FAST_GROUP.get()
    group_log = {1: 0, 2: 1, 4: 2}.get(group, 0)
    if _row_major_units():
        ahead = _l2_ahead()
    else:
        ahead = envs.SGLANG_OPT_ERGO_PERSISTENT_EXPERTS_L2_AHEAD_SM107.get()
        ahead = ahead if 0 <= ahead <= 248 else 0
    return ahead | (group_log << 20)


def _pdl() -> int:
    """SGLANG_OPT_ERGO_PERSISTENT_EXPERTS_PDL: 0 off, 1 the kernel's ERGO_PE_PDL build."""
    value = envs.SGLANG_OPT_ERGO_PERSISTENT_EXPERTS_PDL.get()
    if value not in (0, 1):
        logger.warning(
            "SGLANG_OPT_ERGO_PERSISTENT_EXPERTS_PDL=%d is not 0 or 1; using 0", value
        )
        return 0
    return value


def ergo_persistent_experts_supported(
    *,
    hidden_size: int,
    intermediate_size: int,
    num_experts: int,
    top_k: int,
    ep_size: int,
) -> bool:
    if not envs.SGLANG_OPT_ERGO_PERSISTENT_EXPERTS.get():
        return False
    if not envs.SGLANG_OPT_ERGO_PERSISTENT_EXPERTS_FAST.get():
        logger.warning(
            "SGLANG_OPT_ERGO_PERSISTENT_EXPERTS needs SGLANG_OPT_ERGO_PERSISTENT_EXPERTS_FAST (the only kernel "
            "build in this tree); using the regular MoE path"
        )
        return False
    if (
        not torch.cuda.is_available()
        or torch.cuda.get_device_capability() not in _CAPABILITIES
    ):
        logger.warning(
            "SGLANG_OPT_ERGO_PERSISTENT_EXPERTS needs sm_107 or sm_103; using the regular MoE path"
        )
        return False
    shape_ok = (hidden_size, intermediate_size, num_experts, top_k, ep_size) == (
        _HIDDEN,
        _INTER,
        _EXPERTS,
        8,
        _RANKS,
    )
    if not shape_ok:
        logger.warning(
            "SGLANG_OPT_ERGO_PERSISTENT_EXPERTS needs Ergo-1 shapes on 8 EP ranks; using the regular MoE path"
        )
    return shape_ok


def _alloc_domains(nbytes: int) -> torch.Tensor:
    """[2, nbytes] uint8, slice d homed in die d when DeepGEMM can localize, else plain device memory."""
    try:
        import deep_gemm

        ld = deep_gemm.locality_domain
        if ld.is_localization_available():
            return ld.empty_per_domain([nbytes], torch.uint8)
    except Exception as exc:  # noqa: BLE001
        logger.warning(
            f"Persistent experts: no die-local weight allocation ({exc!r}); using plain memory"
        )
    return torch.empty(2, nbytes, dtype=torch.uint8, device="cuda")


_SWIZZLE: Optional[torch.Tensor] = None


def _weight_boxes(w: torch.Tensor) -> torch.Tensor:
    """Packed E2M1 [rows, row_bytes] -> [tiles, units, 16384]: per unit the two SW64 boxes of its K 256 (sm_103:
    its two K-halves, 128 rows x 64 B each, row-major)."""
    global _SWIZZLE
    rows, row_bytes = w.shape
    tiles, units = rows // 128, row_bytes // 128
    if _row_major_units():
        return (
            w.view(tiles, 128, units, 2, 64)
            .permute(0, 2, 3, 1, 4)
            .reshape(tiles, units, 16384)
        )
    if _SWIZZLE is None or _SWIZZLE.device != w.device:
        r = torch.arange(128, device=w.device)
        _SWIZZLE = (
            torch.arange(4, device=w.device)[None, :] ^ ((r[:, None] >> 1) & 3)
        ).view(1, 1, 1, 128, 4, 1)
    boxes = w.view(tiles, 128, units, 2, 4, 16).permute(0, 2, 3, 1, 4, 5)
    return torch.gather(boxes, 4, _SWIZZLE.expand(tiles, units, 2, 128, 4, 16)).reshape(
        tiles, units, 16384
    )


def _scale_chunks(s: torch.Tensor) -> torch.Tensor:
    """UE8M0 [rows, K / 32] -> [tiles, units, 1024]: per unit its two 128x4 chunks (row r of a tile at byte
    (r % 32) * 16 + (r / 32) * 4 + k)."""
    rows, groups = s.shape
    t = s.view(rows // 128, 4, 32, groups // 4, 4).permute(0, 3, 2, 1, 4).contiguous()
    return t.view(rows // 128, groups // 8, 1024)


class ErgoPersistentExpertsWeights:
    """One MoE layer's window: unit images of experts in blocks rank, rank - 1, ... (mod 8) and their gains."""

    _LEAVES = ("up_proj", "up_proj_scale", "down_proj", "down_proj_scale")

    def __init__(self, *, rank: int, windows: int) -> None:
        self.rank = rank
        self.windows = windows
        self.window_experts = [
            ((rank - d) % _RANKS) * _BLOCK + i
            for d in range(windows)
            for i in range(_BLOCK)
        ]
        self._window_of = {e: w for w, e in enumerate(self.window_experts)}
        num_window = windows * _BLOCK
        self.images = _alloc_domains(
            num_window * _UNITS_PER_EXPERT_DOMAIN * _UNIT_BYTES
        )
        # Read on the host by the launcher; explicit CPU because model init runs under a CUDA default device.
        self.wimg_ptrs = torch.tensor(
            [self.images[0].data_ptr(), self.images[1].data_ptr()],
            dtype=torch.int64,
            device="cpu",
        )
        self.gain: Optional[torch.Tensor] = None
        self._loaded = {leaf: 0 for leaf in self._LEAVES}

    def _units(self) -> torch.Tensor:
        return self.images.view(
            2, self.windows * _BLOCK, _UNITS_PER_EXPERT_DOMAIN, _UNIT_BYTES
        )

    def load_slab(
        self, *, leaf_name: str, experts: torch.Tensor, first_expert_id: int
    ) -> None:
        """Copy the window experts among checkpoint experts [first_expert_id, + len) of one stack into the images."""
        if leaf_name not in self._LEAVES:
            return
        units = self._units()
        for k in range(experts.shape[0]):
            win = self._window_of.get(first_expert_id + k)
            if win is None:
                continue
            piece = (
                experts[k].to("cuda", non_blocking=True).view(torch.uint8).contiguous()
            )
            if leaf_name == "up_proj":
                part, half, cols = _weight_boxes(piece), 0, slice(0, 16384)
            elif leaf_name == "up_proj_scale":
                part, half, cols = _scale_chunks(piece), 0, slice(16384, _UNIT_BYTES)
            elif leaf_name == "down_proj":
                part, half, cols = _weight_boxes(piece), 1, slice(0, 16384)
            else:
                part, half, cols = _scale_chunks(piece), 1, slice(16384, _UNIT_BYTES)
            tiles = part.shape[0] // 2
            rows = slice(512 * half, 512 * half + 512)
            for d in range(2):
                units[d, win, rows, cols] = part[tiles * d : tiles * (d + 1)].reshape(
                    512, -1
                )
            self._loaded[leaf_name] += 1

    def finalize(self, *, output_norm_scale: torch.Tensor) -> None:
        """The window experts' gains; the first call also checks that every window expert's four leaves loaded
        (none at all: dummy weights, a warning). Later calls (weight reloads, possibly partial) only refresh the
        gains."""
        if self.gain is None and not any(self._loaded.values()):
            # dummy weights (--load-format dummy): post_load_weights without slabs
            logger.warning(
                "Persistent experts window of rank %d: no checkpoint experts loaded; images left uninitialized",
                self.rank,
            )
        elif self.gain is None:
            missing = {
                leaf: n
                for leaf, n in self._loaded.items()
                if n != len(self.window_experts)
            }
            if missing:
                raise ValueError(
                    f"Persistent experts window of rank {self.rank}: loaded {missing} of "
                    f"{len(self.window_experts)}"
                )
        self._loaded = {leaf: 0 for leaf in self._LEAVES}
        index = torch.tensor(self.window_experts, device=output_norm_scale.device)
        self.gain = output_norm_scale.float().index_select(0, index).contiguous()


class ErgoPersistentExpertsRuntime:
    """Process-wide state shared by every layer: the kernel's workspace, the per-die SM table and the symmetric
    all-reduce receive area. Created collectively on every rank of the attention-TP (= EP) group."""

    def __init__(self, *, group, ep_rank: int) -> None:
        import torch.distributed._symmetric_memory as symm_mem

        if group.world_size != _RANKS or group.rank_in_group != ep_rank:
            raise ValueError(
                f"Persistent experts need the attention-TP group to be the EP group in rank order "
                f"(world {group.world_size}, rank {group.rank_in_group}, EP rank {ep_rank})"
            )
        self.rank = ep_rank
        dev = torch.device("cuda", torch.cuda.current_device())
        self.sm_dom, self.num_sms_per_domain = self._sm_domains(dev)
        i32 = dict(dtype=torch.int32, device=dev)
        self.workspace = {
            "part": torch.empty(2 * 128 * 4 * 128 * 8, dtype=torch.float32, device=dev),
            "part_flag": torch.zeros(2 * 128 * 4, **i32),
            "h": torch.empty(64 * 32 * 1024, dtype=torch.uint8, device=dev),
            # zero pads are part of the image
            "hsf": torch.zeros(64 * 2048, dtype=torch.uint8, device=dev),
            "h_flag": torch.zeros(64 * 32, **i32),
            "y": torch.empty(64 * 8 * _HIDDEN, dtype=torch.bfloat16, device=dev),
            "ssq": torch.empty(64 * 8 * 64, dtype=torch.float32, device=dev),
            "y_flag": torch.zeros(64 * 64, **i32),
            "epoch": torch.zeros(4, **i32),
        }
        self.fast_flags = _fast_flags()
        self.pdl = _pdl()
        # SGLANG_OPT_ERGO_PE_RAW_TAIL: the tokens' picks for the push boundary's prologue
        self.raw_tail = bool(
            envs.SGLANG_OPT_ERGO_PE_RAW_TAIL.get()
            and envs.SGLANG_OPT_ERGO_PE_PUSH_BOUNDARY.get()
        )
        if self.raw_tail:
            self.workspace["meta"] = torch.zeros(_MAX_ROWS * 8 * 4, **i32)
            logger.info(
                "Persistent experts raw tail: the weighted sum runs in the push MoE boundary"
            )
        # Lamport receive area: [3 copies][2 planes][8 sources][8 rows][4096 words], every word empty (all ones).
        num_words = 3 * 2 * _RANKS * _MAX_ROWS * (_HIDDEN // 2)
        self._ar = symm_mem.empty((num_words,), dtype=torch.int32, device=dev)
        self._ar.fill_(-1)
        self._ar_handle = symm_mem.rendezvous(self._ar, group=group.device_group)
        self.ar_peers = torch.tensor(
            [
                self._ar_handle.get_buffer(r, [num_words], torch.int32).data_ptr()
                for r in range(_RANKS)
            ],
            dtype=torch.int64,
            device="cpu",
        )
        torch.cuda.synchronize()
        dist.barrier(group=group.cpu_group)
        logger.info(
            f"Persistent experts runtime: {sum(self.num_sms_per_domain)} SMs over dies {self.num_sms_per_domain}, "
            f"all-reduce area {num_words * 4 / (1 << 20):.1f} MiB, PDL {self.pdl}"
        )

    @staticmethod
    def _sm_domains(dev: torch.device) -> tuple[torch.Tensor, tuple[int, int]]:
        num_sms = torch.cuda.get_device_properties(dev).multi_processor_count
        dmap = None
        try:
            import deep_gemm

            dmap = (
                deep_gemm.locality_domain.get_balanced_sm_locality_domains()
                .cpu()
                .long()
                .tolist()
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning(
                f"Persistent experts: no SM die map from DeepGEMM ({exc!r}); splitting TPCs evenly"
            )
        if dmap is None or len(dmap) != num_sms:
            dmap = [(i // 2) % 2 for i in range(num_sms)]
        counts = [0, 0]
        table = []
        for d in dmap:
            table.append((d << 8) | counts[d])
            counts[d] += 1
        return torch.tensor(table, dtype=torch.int16, device=dev), (
            counts[0],
            counts[1],
        )


_RUNTIME: Optional[ErgoPersistentExpertsRuntime] = None


def init_ergo_persistent_experts_runtime(*, group, ep_rank: int) -> None:
    global _RUNTIME
    if _RUNTIME is None:
        _RUNTIME = ErgoPersistentExpertsRuntime(group=group, ep_rank=ep_rank)


def forward_ergo_persistent_experts(
    *,
    weights: ErgoPersistentExpertsWeights,
    hidden_states: torch.Tensor,
    router_logits: torch.Tensor,
    router_bias: torch.Tensor,
    shared_partial: Optional[torch.Tensor],
    routed_scaling_factor: float,
    eps: float,
) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
    """The routed output summed over the 8 ranks, and the shared partial summed over them (when given)."""
    from sglang.kernels.ops.communication.ergo_persistent_experts import (
        ergo_persistent_experts,
    )

    rt = _RUNTIME
    x = hidden_states.contiguous()
    out = torch.empty_like(x)
    shared = shared_partial.contiguous() if shared_partial is not None else None
    shared_out = torch.empty_like(shared) if shared is not None else None
    ergo_persistent_experts(
        wimg_ptrs=weights.wimg_ptrs,
        sm_dom=rt.sm_dom,
        num_sms_per_domain=rt.num_sms_per_domain,
        logits=router_logits.contiguous(),
        bias=router_bias,
        x=x,
        gain=weights.gain,
        workspace=rt.workspace,
        out=out,
        ar_peers=rt.ar_peers,
        shared=shared,
        shared_out=shared_out,
        rank=rt.rank,
        windows=weights.windows,
        routed_scaling_factor=routed_scaling_factor,
        eps=eps,
        l2_ahead=rt.fast_flags,
        pdl=rt.pdl,
    )
    return out, shared_out


def forward_ergo_persistent_experts_partial(
    *,
    weights: ErgoPersistentExpertsWeights,
    hidden_states: torch.Tensor,
    router_logits: torch.Tensor,
    router_bias: torch.Tensor,
    routed_scaling_factor: float,
    eps: float,
) -> torch.Tensor:
    """This rank's routed partial [T, 8192] bf16 from the kernel without its exchange, for the AR_NORM_FUSION push
    MoE boundary to all-reduce together with the shared expert's partial (SGLANG_OPT_ERGO_PE_PUSH_BOUNDARY). Same
    partial as the one the kernel's own exchange sums."""
    from sglang.kernels.ops.communication.ergo_persistent_experts import (
        ergo_persistent_experts_local,
    )

    rt = _RUNTIME
    x = hidden_states.contiguous()
    out = torch.empty_like(x)
    ergo_persistent_experts_local(
        wimg_ptrs=weights.wimg_ptrs,
        sm_dom=rt.sm_dom,
        num_sms_per_domain=rt.num_sms_per_domain,
        logits=router_logits.contiguous(),
        bias=router_bias,
        x=x,
        gain=weights.gain,
        workspace=rt.workspace,
        out=out,
        ar_peers=rt.ar_peers,
        rank=rt.rank,
        windows=weights.windows,
        routed_scaling_factor=routed_scaling_factor,
        eps=eps,
        l2_ahead=rt.fast_flags,
        pdl=rt.pdl,
    )
    return out


def forward_ergo_persistent_experts_raw(
    *,
    weights: ErgoPersistentExpertsWeights,
    hidden_states: torch.Tensor,
    router_logits: torch.Tensor,
    router_bias: torch.Tensor,
    routed_scaling_factor: float,
    eps: float,
) -> dict:
    """`forward_ergo_persistent_experts_partial` without the weighted sum (SGLANG_OPT_ERGO_PE_RAW_TAIL): runs the
    experts and returns what the push MoE boundary's raw-tail prologue reads ({y, ssq, gain, meta, eps, rows}); valid
    until the next persistent experts launch."""
    from sglang.kernels.ops.communication.ergo_persistent_experts import (
        ergo_persistent_experts_local_raw,
    )

    rt = _RUNTIME
    x = hidden_states.contiguous()
    ergo_persistent_experts_local_raw(
        wimg_ptrs=weights.wimg_ptrs,
        sm_dom=rt.sm_dom,
        num_sms_per_domain=rt.num_sms_per_domain,
        logits=router_logits.contiguous(),
        bias=router_bias,
        x=x,
        gain=weights.gain,
        workspace=rt.workspace,
        ar_peers=rt.ar_peers,
        rank=rt.rank,
        windows=weights.windows,
        routed_scaling_factor=routed_scaling_factor,
        eps=eps,
        l2_ahead=rt.fast_flags,
        pdl=rt.pdl,
    )
    w = rt.workspace
    return {
        "y": w["y"],
        "ssq": w["ssq"],
        "gain": weights.gain,
        "meta": w["meta"],
        "eps": eps,
        "rows": x.shape[0],
    }


def persistent_experts_raw_tail() -> bool:
    """SGLANG_OPT_ERGO_PE_RAW_TAIL is active on this process's runtime (push boundary)."""
    return _RUNTIME is not None and _RUNTIME.raw_tail
