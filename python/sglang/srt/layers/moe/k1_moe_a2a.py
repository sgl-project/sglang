"""GLM-5.3-Flash NVFP4 Port of K1/K4 MoE A2A: Multi-CTA Fused Dispatch/Route + Fused Finalize/Combine.

Supports DEP4 (num_local=72), DEP8 (num_local=36), DEP16 (num_local=18), and EP=32 (num_local=9)
via k4_frecv_mcta.cu (kMaxLocal=128, kScratchWords=320, 4-chunk warp scan 0..127) and
k1_moex_tail.cu (H % 1024 == 0 -> H=4096, lossless BF16 combine, FOLD_SHARED=1).

Env gates (all default 0; lossless BF16 combine, pure-BF16 draft preserved):
  - SGLANG_EP_K1_MOEX_TAIL=1       : Fuse CuteDSL MoeFinalizeKernel + FlashInfer sentinel one-shot BF16
                                       combine into a single SM100/SM103 kernel (k1_moex_fin_push)
                                       with side-stream round close.
  - SGLANG_EP_K1_FOLD_SHARED=1     : Fold shared_output + routed_output BF16 add directly into
                                       k1_moex_fin_push (requires SGLANG_EP_K1_MOEX_TAIL=1).
  - SGLANG_EP_K1_FRECV=1           : Fused NVFP4 sentinel one-shot dispatch landing directly in 3-buffered
                                       MNNVL tensors + concurrent multi-CTA routing writing CuteDSL
                                       moe_sort metadata (skipping routingIndicesClusterKernel) +
                                       side-stream frecv_close (requires SGLANG_EP_K1_MOEX_TAIL=1).
  - SGLANG_K4_FRECV_MCTA=1           : Multi-CTA routing (R>1) in k4_frecv_mcta.cu (default 1 when
                                       SGLANG_EP_K1_FRECV=1; set 0 to force R=1 single-CTA route).
  - SGLANG_K4_FRECV_ROUTE_CTAS       : Override routing CTA count R (must divide ep_size; default
                                       auto: 4 for ep=4, 8 for ep=8/16/32).
  - SGLANG_K4_FRECV_THREADS          : Threads/CTA for k4_frecv_mcta (256 or 128; default 256).
  - SGLANG_EP_K1_FRECV_MAX_TOKENS  : Max tokens per EP rank for frecv (default 256).
  - SGLANG_EP_K1_SOURCE_LANES     : Source lanes for k1_moex_fin_push (valid values 1, 2, 4).
  - SGLANG_EP_K1_OVERLAP_FP4_QUANT : Overlap NVFP4 activation quant on alt_stream with topk.
"""

from __future__ import annotations

import functools
import hashlib
import logging
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Optional

import torch

logger = logging.getLogger(__name__)

_THIS_DIR = Path(__file__).resolve().parent
_MOEX_CSRC = _THIS_DIR / "k1_moex_tail.cu"
_FRECV_MCTA_CSRC = _THIS_DIR / "k4_frecv_mcta.cu"

_ASSUMED_CLOCK_HZ = 2_000_000_000
_NUM_BUFFERS = 3
_ALIGN = 1 << 16
_MAX_LOCAL_EXPERTS = 128
_K4_SCRATCH_WORDS = 320
_SUPPORTED_TILES = (16, 32, 64, 128, 256)


def moex_tail_enabled() -> bool:
    return os.environ.get("SGLANG_EP_K1_MOEX_TAIL", "0") == "1"


def fold_shared_enabled() -> bool:
    return moex_tail_enabled() and os.environ.get("SGLANG_EP_K1_FOLD_SHARED", "0") == "1"


def frecv_enabled() -> bool:
    return moex_tail_enabled() and os.environ.get("SGLANG_EP_K1_FRECV", "0") == "1"


def frecv_mcta_enabled() -> bool:
    return frecv_enabled() and os.environ.get("SGLANG_K4_FRECV_MCTA", "1") == "1"


def overlap_fp4_quant_enabled() -> bool:
    return os.environ.get("SGLANG_EP_K1_OVERLAP_FP4_QUANT", "0") == "1"


def frecv_max_tokens() -> int:
    return int(os.environ.get("SGLANG_EP_K1_FRECV_MAX_TOKENS", "256"))


def frecv_mcta_route_ctas(ep: int) -> int:
    if not frecv_mcta_enabled():
        return 1
    v = int(os.environ.get("SGLANG_K4_FRECV_ROUTE_CTAS", "0"))
    if v > 0 and (ep % v) == 0:
        return v
    # Default: 4 for EP4 (DEP4), 8 for EP=8/16/32
    for cand in (8, 16, 4, 2, 1):
        if cand <= ep and (ep % cand) == 0:
            return cand
    return 1


def frecv_mcta_threads() -> int:
    v = int(os.environ.get("SGLANG_K4_FRECV_THREADS", "256"))
    return 256 if v >= 256 else 128


def moex_source_lanes(ep_size: int, tokens_per_rank: int, hidden_size: int = 4096) -> int:
    # Wave-0 co-residency guard on GB300 (152 SMs * 8 = 1216 CTAs max).
    # For H=4096: blocks_per_token = 4 -> with CHUNKS_PER_CTA=2 (T>64), 2 CTAs/tok per lane.
    # For H=6144: blocks_per_token = 6 -> with CHUNKS_PER_CTA=2 (T>64), 3 CTAs/tok per lane.
    chunks_per_cta = 2 if tokens_per_rank > 64 else 1
    ctas_per_tok = max(1, (hidden_size // 1024) // chunks_per_cta)
    max_resident = 1216

    def _safe(sl: int) -> int:
        while sl > 1 and sl * ctas_per_tok * tokens_per_rank > max_resident:
            sl //= 2
        return sl

    env_val = os.environ.get("SGLANG_EP_K1_SOURCE_LANES", "").strip()
    if env_val:
        v = int(env_val)
        if v in (1, 2, 4):
            return _safe(v)
    if ep_size <= 4:
        return 1
    if ep_size <= 16:
        return _safe(2)
    return _safe(4 if tokens_per_rank <= 64 else 1)


def _align(n: int, a: int = _ALIGN) -> int:
    return (n + a - 1) // a * a


# ---------------------------------------------------------------------------
# JIT compilation (built eagerly BEFORE any CUDA graph capture)
# ---------------------------------------------------------------------------

@functools.cache
def _moex_module():
    from flashinfer.jit import env as jit_env
    from flashinfer.jit.core import current_compilation_context, gen_jit_spec

    digest = hashlib.sha256(_MOEX_CSRC.read_bytes()).hexdigest()[:10]
    spec = gen_jit_spec(
        f"k1_moex_tail_flash_{digest}",
        [_MOEX_CSRC],
        extra_cuda_cflags=current_compilation_context.get_nvcc_flags_list(),
        extra_include_paths=[str(jit_env.FLASHINFER_CSRC_DIR)],
    )
    return spec.build_and_load()


@functools.cache
def _frecv_mcta_module():
    from flashinfer.jit import env as jit_env
    from flashinfer.jit.core import current_compilation_context, gen_jit_spec

    digest = hashlib.sha256(_FRECV_MCTA_CSRC.read_bytes()).hexdigest()[:10]
    spec = gen_jit_spec(
        f"k4_frecv_mcta_flash_{digest}",
        [_FRECV_MCTA_CSRC],
        extra_cuda_cflags=current_compilation_context.get_nvcc_flags_list(),
        extra_include_paths=[str(jit_env.FLASHINFER_CSRC_DIR)],
    )
    return spec.build_and_load()


# ---------------------------------------------------------------------------
# FlashInfer sentinel one-shot workspace byte layout
# ---------------------------------------------------------------------------

class _FiLayout(SimpleNamespace):
    pass


def _comm_sentinel_enabled(comm) -> bool:
    return bool(getattr(comm, "sentinel_enabled", False))


def _comm_sentinel_format(comm) -> Optional[str]:
    return getattr(comm, "_sentinel_format", None)


def _comm_sentinel_max_tokens(comm) -> int:
    mt = getattr(comm, "sentinel_max_tokens", None)
    return int(mt) if mt is not None else 0


def _idx_attr(idx, sentinel_name: str) -> int:
    return int(getattr(idx, sentinel_name))


def fi_layout(comm, top_k: int, hidden: int) -> _FiLayout:
    cached = getattr(comm, "_k1_fi_layout", None)
    if cached is not None:
        return cached
    idx = comm._index
    meta = comm.metainfo
    max_t = int(meta[_idx_attr(idx, "SENTINEL_MAX_NUM_TOKENS_INDEX")])
    rows = comm.ep_size * max_t
    a = int(idx.WORKSPACE_ALIGNMENT)
    topk_row = 16 * ((top_k + 3) // 4)
    # NVFP4 row geometry (payload = H/2, wire_scale = H/16)
    payload = _align(rows * (hidden // 2), a)
    scale = _align(rows * (hidden // 16), a)
    weights = _align(rows * topk_row, a)
    ids_set = _align(rows * topk_row, a)
    landing = int(meta[_idx_attr(idx, "SENTINEL_LANDING_OFFSET_INDEX")])
    combine_landing = int(
        meta[_idx_attr(idx, "SENTINEL_COMBINE_LANDING_OFFSET_INDEX")]
    )
    weights_off = landing + payload + scale
    ids_off = weights_off + weights
    if _comm_sentinel_format(comm) == "NVFP4" and ids_off + 2 * ids_set != combine_landing:
        raise RuntimeError(
            f"k1_moe_a2a: FlashInfer sentinel landing layout mismatch "
            f"(ids end {ids_off + 2 * ids_set} vs combine landing {combine_landing})"
        )
    state = int(meta[_idx_attr(idx, "SENTINEL_STATE_OFFSET_INDEX")])
    lay = _FiLayout(
        ids_off=ids_off,
        ids_set=ids_set,
        weights_off=weights_off,
        state=state,
        mask=state + 128,  # kSentinelSourceMaskOffset = kCachelineAlignment
        ttr=int(meta[idx.TOPK_TARGET_RANKS_OFFSET_INDEX]),
        combine_landing=combine_landing,
        combine_input=int(meta[idx.COMBINE_INPUT_OFFSET_INDEX]),
        timeout=int(comm.config.timeout_sec) * _ASSUMED_CLOCK_HZ,
        pdl=bool(getattr(comm, "_enable_pdl", True)),
    )
    comm._k1_fi_layout = lay
    return lay


# ---------------------------------------------------------------------------
# Persistent CuteSlot pools & 3-buffered MNNVL frecv landing workspace
# ---------------------------------------------------------------------------

class _CuteSlotView:
    __slots__ = ("m", "top_k", "tile", "tile2e", "lim", "e2p", "p2e", "total", "nne", "w", "ntpe", "rlist")

    def __init__(self, m, top_k, tile, tile2e, lim, e2p, p2e, total, nne, w, ntpe, rlist):
        self.m = m
        self.top_k = top_k
        self.tile = tile
        self.tile2e = tile2e
        self.lim = lim
        self.e2p = e2p
        self.p2e = p2e
        self.total = total
        self.nne = nne
        self.w = w
        self.ntpe = ntpe
        self.rlist = rlist

    def kernel_args(self):
        return (self.total, self.e2p, self.p2e, self.w, self.ntpe, self.tile2e, self.lim, self.nne)

    def routing(self):
        return (self.tile2e, self.lim, self.e2p, self.p2e, self.total, self.nne)


class _CuteSlotPool:
    """Pre-allocated persistent routing buffers for one tile size up to max_m rows."""

    def __init__(self, max_m: int, top_k: int, num_experts: int, num_local: int, tile: int, dev):
        from flashinfer.fused_moe.cute_dsl.moe_utils import get_max_num_tiles

        self.max_m = max_m
        self.top_k = top_k
        self.num_experts = num_experts
        self.num_local = num_local
        self.tile = tile
        max_tiles = get_max_num_tiles(max_m, top_k, num_local, tile)
        i32 = dict(dtype=torch.int32, device=dev)
        self.tile2e = torch.empty(max_tiles, **i32)
        self.lim = torch.empty(max_tiles, **i32)
        self.e2p = torch.empty((max_m, top_k), **i32)
        self.p2e = torch.empty(max_tiles * tile, **i32)
        self.total = torch.zeros(1, **i32)
        self.nne = torch.zeros(1, **i32)
        self.w = torch.empty(max_m * top_k, dtype=torch.float32, device=dev)
        self.ntpe = torch.empty(num_experts, **i32)
        self.rlist = torch.empty(2 * max_m * top_k, **i32)
        self._views: dict[int, _CuteSlotView] = {}

    def view(self, m: int) -> _CuteSlotView:
        v = self._views.get(m)
        if v is None:
            from flashinfer.fused_moe.cute_dsl.moe_utils import get_max_num_tiles

            mt = get_max_num_tiles(m, self.top_k, self.num_local, self.tile)
            v = _CuteSlotView(
                m=m,
                top_k=self.top_k,
                tile=self.tile,
                tile2e=self.tile2e[:mt],
                lim=self.lim[:mt],
                e2p=self.e2p[:m],
                p2e=self.p2e[: mt * self.tile],
                total=self.total,
                nne=self.nne,
                w=self.w[: m * self.top_k],
                ntpe=self.ntpe,
                rlist=self.rlist[: 2 * m * self.top_k],
            )
            self._views[m] = v
        return v


class FrecvBuffers:
    """3-buffered MNNVL landing workspace for NVFP4 rows + per-tile CuteSlot pools."""

    def __init__(
        self,
        ws: torch.Tensor,
        ep: int,
        rank: int,
        tcap: int,
        hidden: int,
        top_k: int,
        num_experts: int,
        mem=None,
    ):
        self.mem = mem  # keep MNNVL allocation alive
        self.ws = ws  # [ep, slice_bytes] uint8
        self.ep = ep
        self.rank = rank
        self.tcap = tcap
        self.hidden = hidden
        self.top_k = top_k
        self.num_experts = num_experts
        self.num_local = num_experts // ep
        self.pay_bytes = hidden // 2
        self.sc_bytes = hidden // 16
        self.pay_region = _align(ep * tcap * self.pay_bytes)
        self.sc_region = _align(ep * tcap * self.sc_bytes)
        self.pay_off = [b * (self.pay_region + self.sc_region) for b in range(_NUM_BUFFERS)]
        self.sc_off = [o + self.pay_region for o in self.pay_off]
        dev = ws.device
        self.recv_ids = torch.empty((ep * tcap, top_k), dtype=torch.int32, device=dev)
        self.recv_w = torch.empty((ep * tcap, top_k), dtype=torch.float32, device=dev)
        self.rearm = [torch.zeros(tcap, dtype=torch.int64, device=dev) for _ in range(_NUM_BUFFERS)]
        self.k4_scratch = torch.zeros(_K4_SCRATCH_WORDS, dtype=torch.int32, device=dev)
        self._views: dict = {}
        self._slot_pools: dict[int, _CuteSlotPool] = {}
        if self.num_local <= _MAX_LOCAL_EXPERTS:
            max_m = ep * tcap
            for tile in _SUPPORTED_TILES:
                self._slot_pools[tile] = _CuteSlotPool(
                    max_m, top_k, num_experts, self.num_local, tile, dev
                )

    @staticmethod
    def nbytes(ep: int, tcap: int, hidden: int) -> int:
        return _NUM_BUFFERS * (_align(ep * tcap * (hidden // 2)) + _align(ep * tcap * (hidden // 16)))

    def arm(self) -> None:
        mine = self.ws[self.rank]
        for b in range(_NUM_BUFFERS):
            mine.narrow(0, self.pay_off[b], self.pay_region).fill_(0x88)
            mine.narrow(0, self.sc_off[b], self.sc_region).fill_(0xFF)

    def views(self, beta: int, T: int, x_dtype: torch.dtype, sf_dtype: torch.dtype):
        key = (beta, T, x_dtype, sf_dtype)
        got = self._views.get(key)
        if got is None:
            mine = self.ws[self.rank]
            m = self.ep * T
            x = mine.narrow(0, self.pay_off[beta], m * self.pay_bytes).view(m, self.pay_bytes)
            sf = mine.narrow(0, self.sc_off[beta], m * self.sc_bytes).view(m, self.sc_bytes)
            got = (x.view(x_dtype), sf.view(sf_dtype), self.recv_ids[:m], self.recv_w[:m])
            self._views[key] = got
        return got

    def cute_slot(self, m: int, tile: int) -> Optional[_CuteSlotView]:
        pool = self._slot_pools.get(tile)
        if pool is None or m > pool.max_m:
            return None
        return pool.view(m)


# ---------------------------------------------------------------------------
# Process-global state (single GPU process per EP rank)
# ---------------------------------------------------------------------------

_FRECV_BUFS: dict[tuple[int, int, int], FrecvBuffers] = {}
_DISPATCHER_BETAS: dict[int, int] = {}
_REGISTERED_DISPATCHERS: list[Any] = []

_COUNTERS: dict[int, torch.Tensor] = {}
_EMPTY_OUT: dict[tuple[int, int, torch.dtype], torch.Tensor] = {}
_SIDE_STREAMS: dict[int, torch.cuda.Stream] = {}

_PENDING_CLOSES: list[Callable[[], None]] = []
_PENDING_EV: list[torch.cuda.Event] = []

_ACTIVE_DISPATCHER: list[Any] = [None]
_STASHED_UNFINALIZED: dict[int, tuple] = {}
_SHARED_CTX: list[Any] = [None]  # (shared_tensor, shared_event_or_None)
_SHARED_FOLDED: list[bool] = [False]
_STASHED_FP4_QUANT: list[Any] = [None]  # (src_data_ptr, x_fp4, x_sf, event)

_LEARNED_TILE: dict[int, int] = {}
_PENDING_CUTE_SLOT: list[Any] = [None]  # (ids_data_ptr, m, tile, _CuteSlotView)

_HOOKS_INSTALLED = False
_ORIG_MOE_UNPERMUTE = None
_ORIG_MOE_SORT = None
_LOGGED_EVENTS: set[str] = set()


def _log_once(key: str, msg: str, *args) -> None:
    if key not in _LOGGED_EVENTS:
        _LOGGED_EVENTS.add(key)
        logger.info(msg, *args)


def _counters_for(device: torch.device, min_t: int) -> torch.Tensor:
    idx = device.index
    t = _COUNTERS.get(idx)
    if t is None or t.shape[0] < min_t:
        size = max(512, min_t)
        t = torch.zeros(size, dtype=torch.int32, device=device)
        _COUNTERS[idx] = t
    return t


def _empty_for(device: torch.device, hidden: int, dtype: torch.dtype) -> torch.Tensor:
    key = (device.index, hidden, dtype)
    t = _EMPTY_OUT.get(key)
    if t is None:
        t = torch.empty((0, hidden), dtype=dtype, device=device)
        _EMPTY_OUT[key] = t
    return t


def _side_stream(device: torch.device) -> torch.cuda.Stream:
    idx = device.index
    s = _SIDE_STREAMS.get(idx)
    if s is None:
        s = torch.cuda.Stream(device=device)
        _SIDE_STREAMS[idx] = s
    return s


# ---------------------------------------------------------------------------
# Side-stream round-close lifecycle
# ---------------------------------------------------------------------------

def _run_pending_closes() -> None:
    while _PENDING_CLOSES:
        fn = _PENDING_CLOSES.pop(0)
        fn()


def _launch_closes_on_side(device: torch.device) -> None:
    if not _PENDING_CLOSES:
        return
    import tvm_ffi

    main = torch.cuda.current_stream(device)
    side = _side_stream(device)
    fork = torch.cuda.Event()
    fork.record(main)
    side.wait_event(fork)
    with tvm_ffi.use_torch_stream(torch.cuda.stream(side)):
        _run_pending_closes()
    done = torch.cuda.Event()
    done.record(side)
    _PENDING_EV.append(done)


def join_pending() -> None:
    """Join any deferred round close before the next dispatch or end of forward."""
    if _PENDING_CLOSES:
        _run_pending_closes()
    if _PENDING_EV:
        stream = torch.cuda.current_stream()
        for ev in _PENDING_EV:
            stream.wait_event(ev)
        _PENDING_EV.clear()


# ---------------------------------------------------------------------------
# Registration & eager pre-build (called from FlashinferDispatcher.__init__)
# ---------------------------------------------------------------------------

def register_dispatcher(dispatcher, group) -> None:
    """Register a target NVFP4 FlashinferDispatcher; allocate frecv MNNVL & build JIT kernels."""
    # Always warm K4 DVP planes eagerly (independent of K1 MoE flags)
    try:
        from sglang.srt.distributed.k4_dvp_runtime import warm_k4_dvp

        warm_k4_dvp(hidden_size=int(dispatcher.hidden_size))
    except Exception as _k4_exc:
        logger.warning("k4_dvp warm skipped: %s", _k4_exc)

    if not (moex_tail_enabled() or frecv_enabled()):
        return
    install_hooks()
    from sglang.srt.layers.moe import sm103_moe_fc1_prefetch as _fc1_pf

    _fc1_pf.warm()
    comm = getattr(dispatcher, "moe_a2a", None)
    if comm is None or not _comm_sentinel_enabled(comm):
        return
    # Pre-compile JIT extensions eagerly (outside CUDA graph capture).
    if moex_tail_enabled():
        _moex_module()
        _counters_for(torch.device("cuda", torch.cuda.current_device()), 512)
        _side_stream(torch.device("cuda", torch.cuda.current_device()))
        from sglang.srt.layers.moe import sm103_moe_fc2_lamport_push as _fc2_push

        _fc2_push.warm()
    if frecv_enabled() and _comm_sentinel_format(comm) == "NVFP4":
        _frecv_mcta_module()
        key = (comm.ep_rank, comm.ep_size, int(dispatcher.hidden_size))
        if key not in _FRECV_BUFS:
            from flashinfer.comm.mnnvl import MnnvlMemory
            import torch.distributed as dist

            tcap = min(frecv_max_tokens(), _comm_sentinel_max_tokens(comm))
            size = FrecvBuffers.nbytes(comm.ep_size, tcap, int(dispatcher.hidden_size))
            mem = MnnvlMemory(comm._state["mnnvl_mem"].mapping, size)
            ws = mem.as_torch_strided_tensor(torch.uint8)
            buf = FrecvBuffers(
                ws=ws,
                ep=comm.ep_size,
                rank=comm.ep_rank,
                tcap=tcap,
                hidden=int(dispatcher.hidden_size),
                top_k=int(dispatcher.router_topk),
                num_experts=int(dispatcher.num_experts),
                mem=mem,
            )
            buf.arm()
            torch.cuda.synchronize()
            dist.barrier(group=group)
            _FRECV_BUFS[key] = buf
            if comm.ep_rank == 0:
                logger.info(
                    "k4_frecv: allocated %d MNNVL landing buffers (tcap=%d, %d rows/rank, %.1f MiB/rank, ep=%d, num_local=%d, H=%d)",
                    _NUM_BUFFERS,
                    tcap,
                    comm.ep_size * tcap,
                    size / (1 << 20),
                    comm.ep_size,
                    buf.num_local,
                    dispatcher.hidden_size,
                )
        # Assign rotating 3-buffer slot (0, 1, 2, ...); ensure last layer != first layer.
        idx = len(_REGISTERED_DISPATCHERS)
        _REGISTERED_DISPATCHERS.append(dispatcher)
        _DISPATCHER_BETAS[id(dispatcher)] = idx % _NUM_BUFFERS
        if len(_REGISTERED_DISPATCHERS) >= 2:
            prev_last = _REGISTERED_DISPATCHERS[-2]
            if len(_REGISTERED_DISPATCHERS) >= 3:
                _DISPATCHER_BETAS[id(prev_last)] = (idx - 1) % _NUM_BUFFERS
            b_last = idx % _NUM_BUFFERS
            if b_last == _DISPATCHER_BETAS[id(_REGISTERED_DISPATCHERS[0])]:
                b_prev = _DISPATCHER_BETAS[id(prev_last)]
                b_last = next(b for b in range(_NUM_BUFFERS) if b not in (0, b_prev))
            _DISPATCHER_BETAS[id(dispatcher)] = b_last


# ---------------------------------------------------------------------------
# Hooks on FlashInfer CuteDSL moe_unpermute & moe_sort
# ---------------------------------------------------------------------------

_AUTOTUNER_REF: list[Any] = [None]


def _is_tuning() -> bool:
    at = _AUTOTUNER_REF[0]
    if at is None:
        try:
            from flashinfer.autotuner import AutoTuner

            at = AutoTuner.get()
            _AUTOTUNER_REF[0] = at
        except Exception:
            return False
    return bool(at.is_tuning_mode)


def _fits_moex_tail(
    permuted_input: torch.Tensor,
    output: torch.Tensor,
    expanded_idx_to_permuted_idx: torch.Tensor,
    topk_scales: torch.Tensor,
    num_tokens: int,
    top_k: int,
    input_is_expanded: bool,
    comm,
    rnd: dict,
) -> bool:
    if input_is_expanded:
        return False
    if not rnd.get("sentinel", False):
        return False
    # Lossless BF16 combine only
    if comm.config.enable_rank_mask or comm.config.use_low_precision_combine:
        return False
    if permuted_input.dtype != torch.bfloat16 or output.dtype != torch.bfloat16:
        return False
    if permuted_input.dim() != 2 or permuted_input.stride(1) != 1:
        return False
    if expanded_idx_to_permuted_idx.dtype != torch.int32 or not expanded_idx_to_permuted_idx.is_contiguous():
        return False
    if topk_scales.dtype not in (torch.float32, torch.bfloat16) or not topk_scales.is_contiguous():
        return False
    H = output.shape[1]
    if H % 1024 != 0 or permuted_input.shape[1] < H:
        return False
    if top_k not in (1, 2, 4, 6, 8):
        return False
    T = int(rnd["tokens_per_rank"])
    if num_tokens != comm.ep_size * T:
        return False
    if expanded_idx_to_permuted_idx.shape != (num_tokens, top_k):
        return False
    if topk_scales.shape != (num_tokens, top_k):
        return False
    return True


def _hooked_moe_unpermute(
    permuted_input: torch.Tensor,
    output: torch.Tensor,
    expanded_idx_to_permuted_idx: torch.Tensor,
    topk_scales: torch.Tensor,
    num_tokens: int,
    top_k: int,
    input_is_expanded: bool = False,
    enable_pdl: bool = True,
):
    if moex_tail_enabled() and not _is_tuning():
        disp = _ACTIVE_DISPATCHER[0]
        if disp is not None:
            comm = getattr(disp, "active_moe_a2a", None)
            rnd = getattr(comm, "_round", None) if comm is not None else None
            _fits = rnd is not None and _fits_moex_tail(
                permuted_input,
                output,
                expanded_idx_to_permuted_idx,
                topk_scales,
                num_tokens,
                top_k,
                input_is_expanded,
                comm,
                rnd,
            )
            from sglang.srt.layers.moe import sm103_moe_fc2_lamport_push as _fc2_push

            _fc2_push.on_moe_unpermute(
                disp, permuted_input, expanded_idx_to_permuted_idx, fits_moex_tail=_fits
            )
            if _fits:
                _STASHED_UNFINALIZED[id(disp)] = (
                    permuted_input,
                    expanded_idx_to_permuted_idx,
                    topk_scales,
                    bool(enable_pdl),
                )
                return output
    return _ORIG_MOE_UNPERMUTE(
        permuted_input=permuted_input,
        output=output,
        expanded_idx_to_permuted_idx=expanded_idx_to_permuted_idx,
        topk_scales=topk_scales,
        num_tokens=num_tokens,
        top_k=top_k,
        input_is_expanded=input_is_expanded,
        enable_pdl=enable_pdl,
    )


def _hooked_moe_sort(*args, **kwargs):
    pending = _PENDING_CUTE_SLOT[0]
    _PENDING_CUTE_SLOT[0] = None
    tse = kwargs.get("token_selected_experts", args[0] if len(args) > 0 else None)
    tile_dim = kwargs.get("tile_tokens_dim", 128)
    if tse is not None:
        m = int(tse.shape[0])
        if not _is_tuning():
            _LEARNED_TILE[m] = int(tile_dim)
        if (
            pending is not None
            and frecv_enabled()
            and not _is_tuning()
            and pending[0] == tse.data_ptr()
            and pending[1] == m
            and pending[2] == int(tile_dim)
        ):
            _log_once(
                f"cuteslot_{m}_{tile_dim}",
                "k4_frecv: CuteSlot engaged (m=%d, tile=%d; moe_sort skipped)",
                m,
                tile_dim,
            )
            _sort_res = pending[3].routing()
            from sglang.srt.layers.moe import sm103_moe_fc2_lamport_push as _fc2_push

            _fc2_push.record_moe_sort_result(_sort_res[2], _sort_res[3])
            return _sort_res
    _sort_res = _ORIG_MOE_SORT(*args, **kwargs)
    from sglang.srt.layers.moe import sm103_moe_fc2_lamport_push as _fc2_push

    _fc2_push.record_moe_sort_result(_sort_res[2], _sort_res[3])
    return _sort_res


def install_hooks() -> None:
    global _HOOKS_INSTALLED, _ORIG_MOE_UNPERMUTE, _ORIG_MOE_SORT
    if _HOOKS_INSTALLED:
        return
    if not (moex_tail_enabled() or frecv_enabled()):
        return
    import flashinfer.fused_moe.cute_dsl.blackwell.moe_finalize as fi_fin
    import flashinfer.fused_moe.cute_dsl.fused_moe as fi_fused

    from sglang.srt.layers.moe import sm103_moe_fc2_lamport_push as _fc2_push

    if moex_tail_enabled() and _ORIG_MOE_UNPERMUTE is None:
        _ORIG_MOE_UNPERMUTE = fi_fin.moe_unpermute
        fi_fin.moe_unpermute = _hooked_moe_unpermute
    if (frecv_enabled() or _fc2_push.fc2_push_enabled()) and _ORIG_MOE_SORT is None:
        _ORIG_MOE_SORT = fi_fused.moe_sort
        fi_fused.moe_sort = _hooked_moe_sort
    if moex_tail_enabled() and _fc2_push.fc2_push_enabled():
        _fc2_push.install_fc2_push_hook()
    _HOOKS_INSTALLED = True


# ---------------------------------------------------------------------------
# Dispatcher context, FP4 overlap quant, & shared-output folding helpers
# ---------------------------------------------------------------------------

def set_active_dispatcher(dispatcher) -> None:
    _ACTIVE_DISPATCHER[0] = dispatcher


def clear_active_dispatcher() -> None:
    _ACTIVE_DISPATCHER[0] = None
    _PENDING_CUTE_SLOT[0] = None
    from sglang.srt.layers.moe import sm103_moe_fc2_lamport_push as _fc2_push

    _fc2_push.clear_step_state()


def has_stashed_unfinalized(dispatcher) -> bool:
    return id(dispatcher) in _STASHED_UNFINALIZED


def set_shared_context(
    shared_output: Optional[torch.Tensor],
    shared_event: Optional[torch.cuda.Event],
) -> None:
    _SHARED_FOLDED[0] = False
    if fold_shared_enabled() and shared_output is not None:
        _SHARED_CTX[0] = (shared_output, shared_event)
    else:
        _SHARED_CTX[0] = None


def consume_shared_folded() -> bool:
    folded = _SHARED_FOLDED[0]
    _SHARED_FOLDED[0] = False
    _SHARED_CTX[0] = None
    return folded


def stash_fp4_quant(
    src_hidden: torch.Tensor,
    x_fp4: torch.Tensor,
    x_sf: torch.Tensor,
    event: torch.cuda.Event,
) -> None:
    _STASHED_FP4_QUANT[0] = (src_hidden.data_ptr(), x_fp4, x_sf, event)


def pop_fp4_quant(src_hidden: torch.Tensor):
    entry = _STASHED_FP4_QUANT[0]
    _STASHED_FP4_QUANT[0] = None
    if entry is None or entry[0] != src_hidden.data_ptr():
        return None
    _, x_fp4, x_sf, ev = entry
    torch.cuda.current_stream().wait_event(ev)
    return x_fp4, x_sf


# ---------------------------------------------------------------------------
# K1/K4: Fused NVFP4 sentinel one-shot dispatch + multi-CTA routing (k4_frecv_mcta.cu)
# ---------------------------------------------------------------------------

def try_frecv_dispatch(
    dispatcher,
    x: torch.Tensor,
    x_sf: Optional[torch.Tensor],
    topk_ids: torch.Tensor,
    topk_weights: Optional[torch.Tensor],
    tokens_per_rank: int,
):
    """Run k4_frecv_dispatch on eligible NVFP4 sentinel one-shot steps; return dispatch result or None."""
    if not frecv_enabled() or _is_tuning():
        return None
    comm = getattr(dispatcher, "active_moe_a2a", None)
    if comm is None or not _comm_sentinel_enabled(comm):
        return None
    if _comm_sentinel_format(comm) != "NVFP4":
        return None
    beta = _DISPATCHER_BETAS.get(id(dispatcher))
    if beta is None:
        return None
    buf = _FRECV_BUFS.get((comm.ep_rank, comm.ep_size, int(dispatcher.hidden_size)))
    T = int(tokens_per_rank)
    if (
        buf is None
        or T <= 0
        or T > buf.tcap
        or T > _comm_sentinel_max_tokens(comm)
        or comm.config.enable_rank_mask
        or x_sf is None
        or x.dim() != 2
        or x_sf.dim() != 2
        or not x.is_contiguous()
        or not x_sf.is_contiguous()
        or topk_weights is None
        or not topk_weights.is_contiguous()
        or not topk_ids.is_contiguous()
        or topk_weights.dtype != torch.float32
        or topk_ids.dtype != torch.int32
        or x.element_size() != 1
        or x.shape[1] != buf.pay_bytes
        or x_sf.shape[1] * x_sf.element_size() != buf.sc_bytes
        or topk_ids.shape[1] != buf.top_k
    ):
        return None

    lay = fi_layout(comm, buf.top_k, buf.hidden)
    ep, rank = comm.ep_size, comm.ep_rank
    m = ep * T
    x_view, sf_view, ids_view, w_view = buf.views(beta, T, x.dtype, x_sf.dtype)
    params = comm.params
    num_experts = int(params.num_experts)
    num_local = num_experts // ep

    # Determine CuteSlot if tile_size has been learned for this m (supports up to 128 local experts!).
    slot = None
    tile = 0
    slot_flags = 0
    learned_tile = _LEARNED_TILE.get(m)
    if (
        learned_tile is not None
        and (learned_tile & (learned_tile - 1)) == 0
        and num_local <= _MAX_LOCAL_EXPERTS
    ):
        cslot = buf.cute_slot(m, learned_tile)
        if cslot is not None:
            slot = cslot
            tile = learned_tile
            slot_flags = 1  # p2_expanded=1 (CuteDSL moe_sort ABI)

    x_u8 = x.view(torch.uint8) if x.dtype != torch.uint8 else x
    sf_u8 = x_sf.view(torch.uint8) if x_sf.dtype != torch.uint8 else x_sf

    from sglang.srt.layers.moe import sm103_moe_fc1_prefetch as _fc1_pf
    from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import (
        is_in_breakable_cuda_graph as _is_brk_cg,
    )

    _fc1_pf.launch_for_dispatcher(
        dispatcher,
        T,
        _PENDING_EV,
        allow_side_stream=not _is_brk_cg(),
    )

    r_ctas = frecv_mcta_route_ctas(ep)
    r_thr = frecv_mcta_threads()
    _frecv_mcta_module().k4_frecv_dispatch(
        x_u8,
        sf_u8,
        topk_ids,
        topk_weights,
        comm.workspace,
        lay.ids_off,
        lay.ids_set,
        lay.weights_off,
        lay.state,
        lay.mask,
        lay.ttr,
        buf.ws,
        buf.pay_off[beta],
        buf.sc_off[beta],
        buf.recv_ids,
        buf.recv_w,
        buf.rearm[beta],
        buf.k4_scratch,
        *((None,) * 8 if slot is None else slot.kernel_args()),
        int(tile),
        rank,
        T,
        num_experts,
        rank * num_local,
        num_local,
        int(params.invalid_expert_id),
        lay.timeout,
        lay.pdl,
        slot_flags,
        slot.rlist if slot is not None else None,
        r_ctas,
        r_thr,
    )
    if slot is not None:
        _PENDING_CUTE_SLOT[0] = (ids_view.data_ptr(), m, tile, slot)
    else:
        _PENDING_CUTE_SLOT[0] = None

    comm._round = {
        "tokens_per_rank": T,
        "local_num_tokens": int(topk_ids.shape[0]),
        "combine_offset": lay.combine_input,
        "sentinel": True,
        "frecv": (beta, T, int(dispatcher.hidden_size)),
    }
    comm._state["round_owner"] = comm
    _log_once(
        f"k4_frecv_mcta_{ep}_{T}_{r_ctas}_{r_thr}_{slot is not None}",
        "k4_frecv_mcta: ENGAGED (ep=%d, num_local=%d, T=%d, m=%d, R=%d, threads=%d, slot=%s, tile=%d)",
        ep,
        num_local,
        T,
        m,
        r_ctas,
        r_thr,
        slot is not None,
        tile,
    )
    return SimpleNamespace(
        hidden_states=x_view,
        hidden_states_scale=sf_view,
        topk_ids=ids_view,
        topk_weights=w_view,
        tokens_per_rank=T,
        eplb_gathered_stats=None,
    )


def _make_frecv_close(comm, rnd: dict) -> Callable[[], None]:
    beta, T, hidden = rnd["frecv"]
    buf = _FRECV_BUFS[(comm.ep_rank, comm.ep_size, hidden)]
    lay = fi_layout(comm, buf.top_k, buf.hidden)
    mod = _frecv_mcta_module()
    r_thr = frecv_mcta_threads()

    def close() -> None:
        mod.k4_frecv_close(
            comm.workspace,
            lay.ids_off,
            lay.ids_set,
            lay.state,
            buf.ws,
            buf.pay_off[beta],
            buf.sc_off[beta],
            buf.rearm[beta],
            comm.ep_rank,
            T,
            buf.top_k,
            buf.pay_bytes,
            buf.sc_bytes,
            lay.pdl,
            r_thr,
        )

    return close


# ---------------------------------------------------------------------------
# K1-C: Fused MoeFinalizeKernel + sentinel one-shot BF16 combine + shared add + side close
# ---------------------------------------------------------------------------

def try_fused_combine(
    dispatcher,
    expert_output: torch.Tensor,
    *,
    allow_side_close: bool = True,
) -> Optional[torch.Tensor]:
    """Run k1_moex_fin_push (FULL, lossless BF16) if moe_unpermute was stashed."""
    entry = _STASHED_UNFINALIZED.pop(id(dispatcher), None)
    if entry is None:
        return None

    permuted_input, e2p, topk_scales, enable_pdl = entry
    comm = dispatcher.active_moe_a2a
    rnd = comm._round
    T = int(rnd["tokens_per_rank"])
    local_num_tokens = int(rnd["local_num_tokens"])
    H = int(comm.params.hidden_size)
    lay = fi_layout(comm, comm.params.top_k, H)

    own_out = comm.get_combine_input_buffer(torch.bfloat16)
    output = torch.empty((local_num_tokens, H), dtype=torch.bfloat16, device=permuted_input.device)
    counters = _counters_for(permuted_input.device, T)

    shared_tensor = None
    sh_ctx = _SHARED_CTX[0]
    if sh_ctx is not None:
        sh_t, sh_ev = sh_ctx
        if (
            sh_t is not None
            and sh_t.dtype == torch.bfloat16
            and sh_t.dim() == 2
            and sh_t.shape[0] >= local_num_tokens
            and sh_t.shape[1] == H
            and sh_t.stride(1) == 1
        ):
            if sh_ev is not None:
                torch.cuda.current_stream().wait_event(sh_ev)
            shared_tensor = sh_t
            _SHARED_FOLDED[0] = True

    sl = moex_source_lanes(comm.ep_size, T, H)
    from sglang.srt.layers.moe import sm103_moe_fc2_lamport_push as _fc2_push

    _fc2_push_info = _fc2_push.pop_stashed_fc2_push(dispatcher)
    if _fc2_push_info is not None:
        _fc2_push_own, _fc2_push_frecv = _fc2_push_info
        if int(own_out.data_ptr()) != _fc2_push_own:
            raise RuntimeError(
                "sm103_moe_fc2_lamport_push: FC2 pushed own rows into a different combine input buffer"
            )
        _tail_kind = _fc2_push.run_fin_push_skip_single(
            permuted_input=permuted_input,
            topk_scales=topk_scales,
            e2p=e2p,
            own_out=own_out,
            workspace=comm.workspace,
            combine_landing=lay.combine_landing,
            mask_offset=lay.mask,
            counters=counters,
            ep_rank=comm.ep_rank,
            ep_size=comm.ep_size,
            tokens_per_rank=T,
            enable_pdl=enable_pdl and lay.pdl,
            output=output,
            local_num_tokens=local_num_tokens,
            state_offset=lay.state,
            ttr_offset=lay.ttr,
            timeout_cycles=lay.timeout,
            shared_tensor=shared_tensor,
            skip_single=True,
        )
        _log_once(
            f"fc2_push_tail_{T}_{_tail_kind}_{shared_tensor is not None}_{_fc2_push_frecv}",
            "sm103_moe_fc2_lamport_push: skip_single finPush engaged (kind=%s, T=%d, local=%d, fold_shared=%s, frecv=%s)",
            _tail_kind,
            T,
            local_num_tokens,
            shared_tensor is not None,
            _fc2_push_frecv,
        )
    else:
        _moex_module().k1_moex_fin_push(
            permuted_input,
            topk_scales,
            e2p,
            own_out,
            comm.workspace,
            lay.combine_landing,
            lay.mask,
            counters,
            comm.ep_rank,
            comm.ep_size,
            T,
            1,  # KSPLIT=1: exact ascending k=0..7 FP32 FMA matching MoeFinalizeKernel
            own_out,  # unused when dry=False
            False,  # dry
            enable_pdl and lay.pdl,
            output,
            local_num_tokens,
            True,  # full=True (fused push + receive + reduce + optional shared add)
            lay.state,
            lay.ttr,
            lay.timeout,
            shared_tensor,
            sl,
        )
    _log_once(
        f"moex_tail_{T}_{H}_{shared_tensor is not None}_{'frecv' in rnd}_{sl}",
        "k1_moex_tail: fused finalize+combine engaged (ep=%d, T=%d, H=%d, local=%d, sl=%d, fold_shared=%s, frecv=%s)",
        comm.ep_size,
        T,
        H,
        local_num_tokens,
        sl,
        shared_tensor is not None,
        "frecv" in rnd,
    )

    # Schedule round close (re-arm ids [+ landed frecv rows] + advance epoch).
    if "frecv" in rnd:
        close_fn = _make_frecv_close(comm, rnd)
    else:
        empty = _empty_for(output.device, H, torch.bfloat16)
        payload = own_out.view(comm.ep_size, T, H)
        combine_offset = int(rnd["combine_offset"])

        def close_fn() -> None:
            comm._module.moe_a2a_combine(
                payload,
                0,
                comm.workspace,
                comm.metainfo,
                T,
                comm.ep_rank,
                comm.ep_size,
                comm.params.top_k,
                combine_offset,
                False,
                False,  # strictly lossless BF16 combine
                False,
                comm.config.enable_rank_mask,
                None,
                empty,
                comm.config.timeout_sec,
                comm._enable_pdl,
                True,
            )

    comm._round = None
    comm._state["round_owner"] = None

    _PENDING_CLOSES.append(close_fn)
    if allow_side_close:
        _launch_closes_on_side(output.device)
    else:
        _run_pending_closes()

    return output
