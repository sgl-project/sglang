"""K4 NVSwitch Hardware Multicast & Sentinel One-Shot A2A Runtime (Target L3A).

Env gates (all default 0; pure FP8 KV, pure-BF16 draft, lossless BF16/FP32-exact):
  - SGLANG_K4_MULTICAST_DRAFT_LM_HEAD=1 : NVSwitch multicast all-gather (multimem.st.v4.f32)
                                          + fused FP32 shard argmax + 16B sentinel one-shot A2A
                                          emitting SGLang's [num_rows, 4] partial ABI
                                          (supports both DEP16 attn_tp=1 and EP=32 attn_tp=4).
  - SGLANG_K4_MULTICAST_DENSE_MLP=1     : NVSwitch multicast all-gather + NVSwitch hardware
                                          FP32-acc BF16 multimem.ld_reduce reduce-scatter
                                          for Dense Layers 0, 1, 2 (DEP16 & EP=32).
  - SGLANG_K4_DVP_MAX_DENSE_ROWS        : Max local rows/rank for Dense MLP AG/RS (default auto:
                                          224 for world<=16, 64 for world>16).
  - SGLANG_K4_DVP_MAX_DRAFT_ROWS        : Max local rows/rank for Draft LM Head (default 64).
"""

from __future__ import annotations

import functools
import hashlib
import logging
import os
from pathlib import Path
from typing import Optional

import torch
import torch.distributed as dist

logger = logging.getLogger(__name__)

_THIS_DIR = Path(__file__).resolve().parent
_DVP_CSRC = _THIS_DIR / "k4_dvp_comm.cu"
_SENTINEL_U32 = 0x80008000
_LOGGED_KEYS: set[str] = set()


def _log_once(key: str, msg: str, *args) -> None:
    if key in _LOGGED_KEYS:
        return
    _LOGGED_KEYS.add(key)
    logger.info(msg, *args)


def multicast_draft_lm_head_enabled() -> bool:
    return os.environ.get("SGLANG_K4_MULTICAST_DRAFT_LM_HEAD", "0") == "1"


def multicast_dense_mlp_enabled() -> bool:
    return os.environ.get("SGLANG_K4_MULTICAST_DENSE_MLP", "0") == "1"


def multicast_dense_rs_enabled(world: int) -> bool:
    if not multicast_dense_mlp_enabled():
        return False
    v = os.environ.get("SGLANG_K4_MULTICAST_DENSE_RS", "auto").strip().lower()
    if v in ("1", "true", "yes"):
        return True
    if v in ("0", "false", "no"):
        return False
    # Auto: beats NCCL RING by -45 to -50 us on DEP16 (world<=16); on EP=32 (world=32),
    # stock nvlink_push_kernel RS is already 49 us vs 76 us so keep RS on nvlink_push.
    return world <= 16


@functools.cache
def _dvp_module():
    from flashinfer.jit import env as jit_env
    from flashinfer.jit.core import current_compilation_context, gen_jit_spec

    digest = hashlib.sha256(_DVP_CSRC.read_bytes()).hexdigest()[:10]
    spec = gen_jit_spec(
        f"k4_dvp_comm_{digest}",
        [_DVP_CSRC],
        extra_cuda_cflags=current_compilation_context.get_nvcc_flags_list(),
        extra_include_paths=[str(jit_env.FLASHINFER_CSRC_DIR)],
    )
    return spec.build_and_load()


def _align(n: int, a: int = 4096) -> int:
    return (n + a - 1) // a * a


class _K4SymmChannel:
    """One 3-stage torch.distributed._symmetric_memory channel on a ProcessGroup."""

    def __init__(
        self,
        pg,
        world: int,
        rank: int,
        stage_bytes: int,
        *,
        sentinel_init: bool = True,
        with_barrier: bool = False,
    ):
        import torch.distributed._symmetric_memory as symm_mem

        self.world = int(world)
        self.rank = int(rank)
        self.stage_bytes = _align(int(stage_bytes), 4096)
        self.data_bytes = 3 * self.stage_bytes
        self.bar_bytes = 4096 if with_barrier else 0
        self.total_bytes = self.data_bytes + self.bar_bytes

        self.buf = symm_mem.empty(
            (self.total_bytes // 4,), dtype=torch.int32, device="cuda"
        )
        self.hdl = symm_mem.rendezvous(self.buf, pg)
        if sentinel_init:
            # Fill data region with exact sentinel 0xFFFFFFFF (-1 in int32, matching k4_dvp::kSentinel)
            self.buf[: self.data_bytes // 4].fill_(-1)
        else:
            self.buf[: self.data_bytes // 4].zero_()
        if with_barrier:
            self.buf[self.data_bytes // 4 :].zero_()

        self.local_base = int(self.buf.data_ptr())
        self.mc_base = int(self.hdl.multicast_ptr) if self.hdl.multicast_ptr else 0
        self.use_mc = self.mc_base != 0
        self.loc_barrier = self.local_base + self.data_bytes if with_barrier else 0
        self.mc_barrier = (
            (self.mc_base + self.data_bytes) if (with_barrier and self.use_mc) else 0
        )
        self.peers = torch.tensor(
            [int(p) for p in self.hdl.buffer_ptrs], dtype=torch.uint64, device="cuda"
        )
        self.state = torch.zeros(8, dtype=torch.int32, device="cuda")
        torch.cuda.synchronize()
        dist.barrier(group=pg)


class _K4DvpPlanes:
    """Dedicated 3-stage channels per collective kind for one TP GroupCoordinator."""

    def __init__(self, group, hidden_size: int = 4096):
        pg = group.device_group
        world = int(group.world_size)
        rank = int(group.rank_in_group)
        self.world = world
        self.rank = rank
        self.hidden_size = int(hidden_size)
        self.mod = _dvp_module()
        self.sm_count = int(torch.cuda.get_device_properties(torch.cuda.current_device()).multi_processor_count)

        max_draft_rows = int(os.environ.get("SGLANG_K4_DVP_MAX_DRAFT_ROWS", "64"))
        default_dense_rows = 224 if world <= 16 else 64
        max_dense_rows = int(
            os.environ.get("SGLANG_K4_DVP_MAX_DENSE_ROWS", str(default_dense_rows))
        )

        # Row byte size for BF16 hidden_size (e.g. 4096 * 2 = 8192 bytes)
        row_bytes = self.hidden_size * 2

        self.ag_draft: Optional[_K4SymmChannel] = None
        self.argmax_a2a: Optional[_K4SymmChannel] = None
        self.ag_dense: Optional[_K4SymmChannel] = None
        self.rs_dense: Optional[_K4SymmChannel] = None

        if multicast_draft_lm_head_enabled():
            draft_stage_bytes = world * max_draft_rows * row_bytes
            self.ag_draft = _K4SymmChannel(
                pg, world, rank, draft_stage_bytes, sentinel_init=True, with_barrier=False
            )
            # 16 bytes (uint4) per (src_rank, row)
            argmax_stage_bytes = max(4096, world * max_draft_rows * 16)
            self.argmax_a2a = _K4SymmChannel(
                pg, world, rank, argmax_stage_bytes, sentinel_init=True, with_barrier=False
            )

        if multicast_dense_mlp_enabled():
            dense_stage_bytes = world * max_dense_rows * row_bytes
            self.ag_dense = _K4SymmChannel(
                pg, world, rank, dense_stage_bytes, sentinel_init=True, with_barrier=False
            )
            if multicast_dense_rs_enabled(world):
                self.rs_dense = _K4SymmChannel(
                    pg, world, rank, dense_stage_bytes, sentinel_init=False, with_barrier=True
                )

        if rank == 0:
            logger.info(
                "k4_dvp: initialized planes (world=%d, H=%d, draft=%s mc=%s, dense=%s mc=%s, sm=%d)",
                world,
                self.hidden_size,
                self.ag_draft is not None,
                self.ag_draft.use_mc if self.ag_draft is not None else False,
                self.ag_dense is not None,
                self.rs_dense.use_mc if self.rs_dense is not None else False,
                self.sm_count,
            )


_PLANES: dict[int, Optional[_K4DvpPlanes]] = {}


def ensure_planes(group, hidden_size: int = 4096) -> Optional[_K4DvpPlanes]:
    """Lazily initialize symmetric planes BEFORE CUDA graph capture."""
    if not (multicast_draft_lm_head_enabled() or multicast_dense_mlp_enabled()):
        return None
    if group is None or group.world_size <= 1:
        return None
    key = id(group)
    if key in _PLANES:
        return _PLANES[key]
    if torch.cuda.is_current_stream_capturing():
        _log_once("k4_dvp_skip_cap", "k4_dvp: cannot initialize during CUDA graph capture")
        return None
    try:
        planes = _K4DvpPlanes(group, hidden_size=hidden_size)
        _PLANES[key] = planes
        return planes
    except Exception as exc:
        logger.warning("k4_dvp: init failed, falling back to stock collectives: %s", exc)
        _PLANES[key] = None
        return None


def warm_k4_dvp(group=None, hidden_size: int = 4096) -> None:
    """Warm K4 symmetric-memory planes eagerly before CUDA graph capture."""
    if not (multicast_draft_lm_head_enabled() or multicast_dense_mlp_enabled()):
        return
    if group is None:
        try:
            from sglang.srt.distributed.parallel_state import get_tp_group

            group = get_tp_group()
        except Exception:
            return
    ensure_planes(group, hidden_size=hidden_size)


def try_draft_all_gather(group, local: torch.Tensor) -> Optional[torch.Tensor]:
    """NVSwitch multicast all-gather for draft LM head rows. Returns [world*r, H] or None."""
    if not multicast_draft_lm_head_enabled():
        return None
    planes = ensure_planes(group, hidden_size=int(local.shape[-1]))
    if planes is None or planes.ag_draft is None:
        return None
    ch = planes.ag_draft
    if not local.is_contiguous():
        local = local.contiguous()
    nbytes = int(local.nbytes)
    if nbytes <= 0 or (nbytes % 16) != 0 or nbytes * planes.world > ch.stage_bytes:
        return None
    out = torch.empty(
        (planes.world * local.shape[0], local.shape[1]),
        dtype=local.dtype,
        device=local.device,
    )
    planes.mod.k4_dvp_all_gather(
        local,
        out,
        ch.mc_base,
        ch.local_base,
        ch.state,
        ch.stage_bytes,
        planes.rank,
        planes.world,
        nbytes,
        ch.peers,
        ch.use_mc,
        True,
    )
    _log_once(
        f"k4_draft_ag_{nbytes}",
        "k4_dvp: draft LM head AG engaged (world=%d, nbytes=%d, use_mc=%s)",
        planes.world,
        nbytes,
        ch.use_mc,
    )
    return out


def try_draft_argmax_partials(
    group,
    logits: torch.Tensor,
    *,
    num_rows: int,
    chunk: int,
    attn_tp_size: int,
    attn_dp_size: int,
    vocab_shard_rank: int,
    vocab_size: int,
    logit_scale: Optional[float],
) -> Optional[torch.Tensor]:
    """Fused local-shard FP32 argmax + 16B sentinel one-shot A2A returning [num_rows, 4] fp32 partials."""
    if not multicast_draft_lm_head_enabled():
        return None
    if (
        num_rows <= 0
        or logits.dtype != torch.bfloat16
        or logits.ndim != 2
        or not logits.is_contiguous()
    ):
        return None
    planes = ensure_planes(group)
    if planes is None or planes.argmax_a2a is None:
        return None
    ch = planes.argmax_a2a
    if (
        logits.shape[0] != planes.world * chunk
        or num_rows * planes.world * 16 > ch.stage_bytes
    ):
        return None
    out_partials = torch.empty((num_rows, 4), dtype=torch.float32, device=logits.device)
    scale = 1.0 if logit_scale is None else float(logit_scale)
    planes.mod.k4_dvp_draft_argmax_partials_a2a(
        logits,
        out_partials,
        ch.local_base,
        ch.peers,
        ch.state,
        ch.stage_bytes,
        int(num_rows),
        int(chunk),
        int(attn_tp_size),
        int(attn_dp_size),
        int(vocab_shard_rank),
        int(vocab_size),
        planes.rank,
        planes.world,
        scale,
        int(min(planes.sm_count * 4, 608)),
        True,
    )
    _log_once(
        f"k4_draft_argmax_{num_rows}_{attn_tp_size}",
        "k4_dvp: draft argmax partials A2A engaged (world=%d, rows=%d, chunk=%d, attn_tp=%d)",
        planes.world,
        num_rows,
        chunk,
        attn_tp_size,
    )
    return out_partials


def try_dense_all_gather(
    group, out: torch.Tensor, inp: torch.Tensor
) -> bool:
    """NVSwitch multicast all-gather for Dense MLP layers. Returns True if handled."""
    if not multicast_dense_mlp_enabled():
        return False
    if inp.ndim < 2:
        return False
    planes = ensure_planes(group, hidden_size=int(inp.shape[-1]))
    if planes is None or planes.ag_dense is None:
        return False
    ch = planes.ag_dense
    if not inp.is_contiguous() or not out.is_contiguous():
        return False
    nbytes = int(inp.nbytes)
    if (
        nbytes <= 0
        or (nbytes % 16) != 0
        or out.nbytes != nbytes * planes.world
        or out.nbytes > ch.stage_bytes
    ):
        return False
    planes.mod.k4_dvp_all_gather(
        inp,
        out,
        ch.mc_base,
        ch.local_base,
        ch.state,
        ch.stage_bytes,
        planes.rank,
        planes.world,
        nbytes,
        ch.peers,
        ch.use_mc,
        True,
    )
    _log_once(
        f"k4_dense_ag_{nbytes}",
        "k4_dvp: dense MLP AG engaged (world=%d, nbytes=%d, use_mc=%s)",
        planes.world,
        nbytes,
        ch.use_mc,
    )
    return True


def try_dense_reduce_scatter(
    group, out: torch.Tensor, inp: torch.Tensor
) -> bool:
    """NVSwitch hardware FP32-acc BF16 multimem.ld_reduce ReduceScatter. Returns True if handled."""
    if not multicast_dense_mlp_enabled():
        return False
    if inp.dtype != torch.bfloat16 or out.dtype != torch.bfloat16:
        return False
    if inp.ndim < 2 or not inp.is_contiguous() or not out.is_contiguous():
        return False
    planes = ensure_planes(group, hidden_size=int(inp.shape[-1]))
    if planes is None or planes.rs_dense is None or not planes.rs_dense.use_mc:
        return False
    ch = planes.rs_dense
    slice_bytes = int(out.nbytes)
    if (
        slice_bytes <= 0
        or (slice_bytes % 16) != 0
        or inp.nbytes != slice_bytes * planes.world
        or inp.nbytes > ch.stage_bytes
    ):
        return False
    # Co-resident grid <= sm_count (required by grid barrier inside dvp_rs_bf16_kernel!)
    ctas = min(planes.sm_count, 128)
    planes.mod.k4_dvp_reduce_scatter_bf16(
        inp,
        out,
        ch.mc_base,
        ch.local_base,
        ch.mc_barrier,
        ch.loc_barrier,
        ch.state,
        ch.stage_bytes,
        planes.rank,
        planes.world,
        slice_bytes,
        ctas,
        True,
    )
    _log_once(
        f"k4_dense_rs_{slice_bytes}",
        "k4_dvp: dense MLP MC RS engaged (world=%d, slice_bytes=%d, ctas=%d)",
        planes.world,
        slice_bytes,
        ctas,
    )
    return True
