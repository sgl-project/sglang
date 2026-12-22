# SPDX-License-Identifier: Apache-2.0
"""Experimental sequence-parallel MiniMax-M3.1 Flash prefill on ROCm TP4.

The collective contract comes from amd_kernels' TP4 H6144 handoffs and the
vLLM M3.1 route at dda655355e8244a6f58ef737d83abd0a12f7765d. Keep *one*
attention call with SGLang's original positions, prefix metadata and KV slots.
Split only the token-local part from attention's output to the next QKV. This
keeps chronology intact even when a chunk straddles a single long sequence.
"""
import logging
import os
import threading

_IN_SP_DBO = threading.local()
_SP_DBO_HOOKED = False


def _ensure_sp_dbo_query():
    global _SP_DBO_HOOKED
    if _SP_DBO_HOOKED or os.getenv("M31_V3_SP_DBO_QUERY", "1") == "0":
        return
    try:
        from sglang.kernels.plugin_kernels.amd.ops import require_op as _require_amd_op
        _moe = _require_amd_op("moe.minimax_m31.mxfp4.h6144_i768_e128_top4")
        _q = lambda: getattr(_IN_SP_DBO, "on", False)
        _moe.set_dbo_query(_q)
        if os.getenv("M31_V11_GEMM_DBO_QUERY", "0") != "0":
            from sglang.kernels.plugin_kernels.amd.ops import require_op as _require_amd_op
            _gemm = _require_amd_op("gemm.common.mxfp8")
            if hasattr(_gemm, "set_dbo_query"):
                _gemm.set_dbo_query(_q)
        _SP_DBO_HOOKED = True
    except Exception:
        pass


def _sp_qkv_spans(n: int, cut: int):
    if not (16384 <= n <= 32768 and 0 < cut < n and cut % 128 == 0 and max(cut, n - cut) <= 16384):
        return None
    end = (n + 127) // 128 * 128
    return (slice(0, cut), slice(cut, end))


def _sp_project_into(codes, scales, weights, out):
    from sglang.kernels.plugin_kernels.amd.ops import require_op as _require_amd_op
    g = _require_amd_op("gemm.common.mxfp8")
    w, ws = weights
    m, k = codes.shape
    n = w.shape[0]
    if not (0 < m <= 16384 and m % 128 == 0 and (n, k) == (2560, 6144) and w.shape == (n, k)
            and out.shape == (m, n) and out.dtype == torch.bfloat16 and out.is_contiguous()
            and out.data_ptr() % 256 == 0 and codes.dtype == w.dtype == torch.float8_e4m3fn):
        return None
    cfg = g._select_config(m, n, k, out.dtype, allow_decode=False)
    if cfg.kernel in g._SHUFFLED_A_KERNELS:
        return None
    launch = g._shape_launcher(cfg.kernel)
    if launch is None:
        if cfg.kernel in g._FOURWAVE_KERNELS:
            launch = g._launch_fourwave
        elif n % cfg.tile_n == 0:
            launch = g._launch_tiled
        else:
            return None
    launch(cfg, codes, scales, w, ws, out)
    return out


import torch
import torch.distributed as dist

from sglang.srt.distributed.parallel_state import get_attn_tp_group, get_tp_group
from sglang.srt.layers.aux_hidden_states import AuxHiddenStateList
from sglang.srt.layers.layernorm import GemmaRMSNorm
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    is_in_breakable_cuda_graph,
)
from sglang.srt.runtime_context import get_parallel

from .minimax_m3_sp_pair import MAX_BATCH, QUAD_MAX_LANE, TRI_MAX_LANE, Pair, partitions, sp_lane_mode

logger = logging.getLogger(__name__)


class _SubForwardBatch:
    """Lightweight microbatch view over a ForwardBatch for Full-Layer SP DBO."""

    __slots__ = (
        "_base",
        "out_cache_loc",
        "req_pool_indices",
        "extend_seq_lens",
        "extend_seq_lens_cpu",
        "extend_prefix_lens",
        "extend_prefix_lens_cpu",
        "seq_lens",
        "seq_lens_cpu",
        "batch_size",
        "extend_num_tokens",
        "minimax_m3_precached_sparse_layers",
    )

    def __init__(
        self,
        base,
        *,
        out_cache_loc,
        req_pool_indices,
        extend_seq_lens,
        extend_seq_lens_cpu,
        extend_prefix_lens,
        extend_prefix_lens_cpu,
        seq_lens,
        seq_lens_cpu,
        extend_num_tokens,
    ):
        self._base = base
        self.out_cache_loc = out_cache_loc
        self.req_pool_indices = req_pool_indices
        self.extend_seq_lens = extend_seq_lens
        self.extend_seq_lens_cpu = extend_seq_lens_cpu
        self.extend_prefix_lens = extend_prefix_lens
        self.extend_prefix_lens_cpu = extend_prefix_lens_cpu
        self.seq_lens = seq_lens
        self.seq_lens_cpu = seq_lens_cpu
        self.batch_size = len(extend_seq_lens_cpu)
        self.extend_num_tokens = extend_num_tokens
        self.minimax_m3_precached_sparse_layers = set()

    def __getattr__(self, name):
        return getattr(self._base, name)


def _build_sub_forward_batches(fb, cuts, n_tokens: int):
    """Build N (2 or 3) causally-ordered _SubForwardBatch views for Full-Layer SP DBO, or None."""
    if len(cuts) not in (2, 3, 4):
        return None
    ext_cpu = getattr(fb, "extend_seq_lens_cpu", None)
    seq_cpu = getattr(fb, "seq_lens_cpu", None)
    out_loc = getattr(fb, "out_cache_loc", None)
    req_pool = getattr(fb, "req_pool_indices", None)
    if (
        ext_cpu is None
        or seq_cpu is None
        or out_loc is None
        or req_pool is None
        or len(ext_cpu) == 0
        or sum(ext_cpu) != n_tokens
        or out_loc.shape[0] < n_tokens
    ):
        return None
    seq_list = seq_cpu.tolist()
    if len(seq_list) != len(ext_cpu):
        return None
    dev = out_loc.device
    req_dtype = req_pool.dtype
    seq_dtype = fb.seq_lens.dtype
    ext_dtype = fb.extend_seq_lens.dtype
    pref_dtype = (
        fb.extend_prefix_lens.dtype if fb.extend_prefix_lens is not None else seq_dtype
    )
    subs = []
    for s in cuts:
        c0, c1 = s.start, s.stop
        r_idx = []
        sub_ext = []
        sub_pref = []
        sub_seq = []
        tok_off = 0
        for r, (ql, sl) in enumerate(zip(ext_cpu, seq_list)):
            q_len = int(ql)
            s_len = int(sl)
            p_len = s_len - q_len
            lo = max(tok_off, c0)
            hi = min(tok_off + q_len, c1)
            if hi > lo:
                sq = hi - lo
                sp = p_len + (lo - tok_off)
                r_idx.append(r)
                sub_ext.append(sq)
                sub_pref.append(sp)
                sub_seq.append(sp + sq)
            tok_off += q_len
        if not r_idx or sum(sub_ext) != (c1 - c0):
            return None
        pin = dev.type == "cuda"

        def _h2d(vals, dtype):
            if pin:
                return torch.tensor(vals, dtype=dtype, pin_memory=True).to(
                    dev, non_blocking=True
                )
            return torch.tensor(vals, dtype=dtype, device=dev)

        r_idx_t = _h2d(r_idx, torch.int64)
        subs.append(
            _SubForwardBatch(
                fb,
                out_cache_loc=out_loc[s].contiguous(),
                req_pool_indices=req_pool.index_select(0, r_idx_t).to(req_dtype),
                extend_seq_lens=_h2d(sub_ext, ext_dtype),
                extend_seq_lens_cpu=sub_ext,
                extend_prefix_lens=_h2d(sub_pref, pref_dtype),
                extend_prefix_lens_cpu=sub_pref,
                seq_lens=_h2d(sub_seq, seq_dtype),
                seq_lens_cpu=torch.tensor(sub_seq, dtype=seq_cpu.dtype, device=seq_cpu.device),
                extend_num_tokens=c1 - c0,
            )
        )
    return tuple(subs)


def _require(ok, msg):
    if not ok:
        raise ValueError(f"MiniMax TP4 SP requires {msg}")


def _tp():
    tp, attn, p = get_tp_group(), get_attn_tp_group(), get_parallel()
    _require(
        tp.world_size == attn.world_size == 4
        and tp.ranks == attn.ranks
        and tp.rank_in_group == attn.rank_in_group
        and p.pp_group.world_size == p.moe_ep_size == 1
        and not p.enable_attn_tp_input_scattered,
        "unscattered TP4, EP1, PP1 and identical attention tensor ranks",
    )
    return tp


def _gather_k(t, tp):
    # RCCL stores rank-major rows, but the full projection joins K columns.
    n, k = t.shape
    packed = t.detach().contiguous().view(torch.uint8)
    buf = packed.new_empty((4 * n, k))
    dist.all_gather_into_tensor(buf, packed, group=tp.device_group)
    return buf.view(4, n, k).transpose(0, 1).reshape(n, 4 * k).view(t.dtype)


def _pack(layer, tp=None):
    from sglang.kernels.plugin_kernels.amd.ops import require_op as _require_amd_op
    gemm = _require_amd_op("gemm.common.mxfp8")

    w = layer.weight.detach()
    s = getattr(layer, "weight_scale_inv", None)
    if s is None:
        s = layer.weight_scale
    _require(
        w.dtype == torch.float8_e4m3fn
        and w.ndim == 2
        and s.element_size() == 1
        and s.shape == (w.shape[0], w.shape[1] // 32)
        and getattr(layer, "bias", None) is None
        and not getattr(layer, "_m31_akr_mxfp8", False),
        "row-major E4M3 weights with block-32 UE8M0 scales before reshuffling",
    )
    s = s.detach().view(torch.uint8)
    if tp is None:
        # Keep the unmodified, registered decode weights.
        w, s = w.contiguous().clone(), s.contiguous().clone()
    else:
        _require(w.shape == (6144, 2048), "a [6144, 2048] o_proj shard")
        w, s = _gather_k(w, tp), _gather_k(s, tp)
    _require(gemm.preshuffle_mxfp8_weight_(w, s), f"a tuned MXFP8 GEMM for {w.shape}")
    return w, s


def _gather_gate_up(t, tp):
    """Gather TP4 [2*768, K] gate+up shards into TP1 [2*3072, K] (3072 gate then 3072 up)."""
    two_i, k = t.shape
    half = two_i // 2
    packed = t.detach().contiguous().view(torch.uint8)
    buf = packed.new_empty((4 * two_i, k))
    dist.all_gather_into_tensor(buf, packed, group=tp.device_group)
    r4 = buf.view(4, 2, half, k)
    return torch.cat((r4[:, 0].reshape(4 * half, k), r4[:, 1].reshape(4 * half, k)), dim=0).contiguous().view(t.dtype)


def _pack_shared_full(mlp, tp):
    from sglang.kernels.plugin_kernels.amd.ops import require_op as _require_amd_op
    moe_op = _require_amd_op("moe.minimax_m31.mxfp4.h6144_i768_e128_top4")
    gate = mlp.shared_experts.gate_up_proj
    down = mlp.shared_experts.down_proj
    gs = getattr(gate, "weight_scale_inv", None)
    if gs is None:
        gs = gate.weight_scale
    ds = getattr(down, "weight_scale_inv", None)
    if ds is None:
        ds = down.weight_scale
    if (
        gate.weight.shape != (1536, 6144)
        or down.weight.shape != (6144, 768)
        or gate.weight.dtype != torch.float8_e4m3fn
        or down.weight.dtype != torch.float8_e4m3fn
    ):
        return None
    w13 = _gather_gate_up(gate.weight, tp)
    s13 = _gather_gate_up(gs.detach().view(torch.uint8), tp)
    w2 = _gather_k(down.weight, tp)
    s2 = _gather_k(ds.detach().view(torch.uint8), tp)
    return moe_op.SharedFullWeights.from_row_major(w13, s13, w2, s2)


@torch.no_grad()
def pack_before_quant(model):
    """Run before per-layer postprocessing can change the weight layouts."""
    tp = _tp()
    _require(model.start_layer == 0 and model.end_layer == 60, "the full 60-layer model")
    _require(model.use_gemma_norm and model.finalize_norm is None, "Gemma norms")
    _is_decode_only = False
    try:
        from sglang.srt.runtime_context import get_disagg
        _is_decode_only = get_disagg().disaggregation_mode == "decode"
    except Exception:
        pass
    use_local_shared = (os.getenv("M31_V33_SP_LOCAL_SHARED", "1") != "0") and not _is_decode_only
    for layer in model.layers:
        a = layer.self_attn
        _require(
            a.is_sparse_attention_layer
            and a.disable_index_value
            and a.q_size == 2048
            and a.head_dim == 128,
            "all sparse layers with 16 local query heads and no index value head",
        )
        for norm in (layer.input_layernorm, layer.post_attention_layernorm):
            _require(
                isinstance(norm, GemmaRMSNorm)
                and norm.weight.shape == (6144,)
                and norm.weight.dtype == torch.bfloat16,
                "BF16 Gemma RMSNorm weights of width 6144",
            )
        a._m31_sp_o = _pack(a.o_proj, tp)
        if not layer.is_layer_sparse:
            _require(layer.mlp.fuse_swiglu_oai_mxfp8, "the dense SwiGLU-OAI MLP")
            layer.mlp._m31_sp_up = _pack(layer.mlp.gate_up_proj)
            layer.mlp._m31_sp_down = _pack(layer.mlp.down_proj)
        elif use_local_shared and getattr(layer.mlp, "shared_experts", None) is not None:
            layer.mlp._m31_sp_shared_full = _pack_shared_full(layer.mlp, tp)


def _project(codes, scales, weights):
    from sglang.kernels.plugin_kernels.amd.ops import require_op as _require_amd_op
    mxfp8_gemm = _require_amd_op("gemm.common.mxfp8").mxfp8_gemm

    return mxfp8_gemm(
        codes, scales, *weights, torch.bfloat16, activation_scale_preshuffled=True
    )


def _dense(mlp, q, s, between=None):
    from sglang.kernels.plugin_kernels.amd.ops import require_op as _require_amd_op
    mxfp8_linear = _require_amd_op("gemm.common.mxfp8").mxfp8_linear

    from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe import (
        swiglu_no_interleaved_with_alpha_and_limit,
    )

    x = swiglu_no_interleaved_with_alpha_and_limit(
        _project(q, s, mlp._m31_sp_up), mlp.swiglu_alpha, mlp.swiglu_limit
    )
    if between is not None:
        between()
    return mxfp8_linear(x, *mlp._m31_sp_down)


def _restore(parts):
    return parts[0] if len(parts) == 1 else torch.cat(parts, dim=0)


def _verify_ipc_runtime(tp, device, paired):
    """Prove every AKR IPC helper uses torch's device and HIP library."""
    import ctypes
    import os

    from sglang.kernels.plugin_kernels.amd.ops import require_op as _require_amd_op
    host = _require_amd_op("comm.minimax_m31.int8.pull_collectives_ranks4_host")
    from sglang.kernels.plugin_kernels.amd.ops import require_op as _require_amd_op
    rt = _require_amd_op("comm.minimax_m31.bf16.sdma_push_ranks4_hsa")
    from sglang.kernels.plugin_kernels.amd.ops import require_op as _require_amd_op
    ops = _require_amd_op("common.hip_runtime")

    def address(symbol):
        return ctypes.cast(symbol, ctypes.c_void_p).value

    def check():
        torch_lib = ctypes.CDLL(torch._C.__file__, mode=os.RTLD_NOLOAD)
        handles = [ops._hip(), host._hip()]
        if paired:
            handles.append(rt.hip())
            if address(rt.hsa().hsa_init) != address(torch_lib.hsa_init):
                raise RuntimeError("AKR and torch selected different HSA runtimes")

        stream = torch.cuda.Stream(device=device)
        stream.synchronize()
        for lib in handles:
            # Checking ordinal alone misses the wrong library on device 0.
            if address(lib.hipGetDevice) != address(torch_lib.hipGetDevice):
                raise RuntimeError("AKR and torch selected different HIP runtimes")
            ordinal = ctypes.c_int(-1)
            rc = lib.hipGetDevice(ctypes.byref(ordinal))
            stream_rc = lib.hipStreamQuery(ctypes.c_void_p(stream.cuda_stream))
            if rc or ordinal.value != device.index or stream_rc:
                raise RuntimeError(
                    f"AKR HIP verification failed {rc=} {stream_rc=} "
                    f"ordinal={ordinal.value} expected={device.index}"
                )

    error = None
    try:
        check()
    except Exception as exc:
        error = repr(exc)
    # Use the package's inference-mode-safe CPU broadcasts before any
    # rank allocates IPC buffers or attempts to wait for peer signals.
    errors = host._exchange(error, tp.rank_in_group, 4, tp.cpu_group)
    _require(not any(errors), f"matching ROCm IPC runtimes on all ranks, got {errors}")
    logger.info("MiniMax SP verified torch HIP IPC on device %d", device.index)


class Prefill:
    """Collectively build all IPC pools before the server allocates the KV cache."""

    def __init__(self, model, paired):
        from sglang.kernels.plugin_kernels.amd.ops import require_op as _require_amd_op
        lib = _require_amd_op("comm.minimax_m31.int8.seq_parallel_handoffs_h6144_q2048_ranks4")
        from sglang.kernels.plugin_kernels.amd.ops import require_op as _require_amd_op
        warmup_mxfp8_gemm_weight = _require_amd_op("gemm.common.mxfp8").warmup_mxfp8_gemm_weight

        tp = _tp()
        self.lib = lib
        self.rank = tp.rank_in_group
        self.seen = set()
        moe = None
        self._use_qkv_a2a = os.getenv("M31_V21_QKV_A2A", "1") != "0"
        self._use_local_shared = os.getenv("M31_V33_SP_LOCAL_SHARED", "1") != "0"
        for layer in model.layers:
            a = layer.self_attn
            proj = a._fused_qkv_index
            _require(
                getattr(proj, "_m31_akr_mxfp8", False)
                and proj.weight.shape == (2560, 6144),
                "AKR fused QKV and index weights",
            )
            if self._use_qkv_a2a:
                w_full = torch.empty((4 * 2560, 6144), dtype=torch.uint8, device=proj.weight.device)
                dist.all_gather_into_tensor(
                    w_full, proj.weight.detach().contiguous().view(torch.uint8), group=tp.device_group
                )
                s_full = torch.empty((4 * 2560, 192), dtype=torch.uint8, device=proj.weight_scale_inv.device)
                dist.all_gather_into_tensor(
                    s_full, proj.weight_scale_inv.detach().contiguous().view(torch.uint8), group=tp.device_group
                )
                a._m31_sp_qkv_full = (w_full.view(torch.float8_e4m3fn), s_full)
            if layer.is_layer_sparse:
                moe = getattr(layer.mlp, "_mxfp4_weights", None)
                _require(
                    moe is not None and moe.shared_weights is not None,
                    "AKR MXFP4 MoE with separate shared experts",
                )
            else:
                for w in (layer.mlp._m31_sp_up, layer.mlp._m31_sp_down):
                    warmup_mxfp8_gemm_weight(*w, MAX_BATCH, torch.bfloat16)
        _require(moe is not None, "at least one MoE layer")
        first = model.layers[0].self_attn
        device = first._m31_sp_o[0].device
        from sglang.srt.environ import envs

        if envs.SGLANG_MINIMAX_M3_AMD_SP_TORCH_HIP.get():
            _verify_ipc_runtime(tp, device, paired)
        args = (self.rank, tp.cpu_group, device)
        ph = lib.SeqParallelHandoffs(*args, MAX_BATCH)
        ph.warm_up(*first._m31_sp_o, moe)
        if self._use_qkv_a2a:
            from sglang.kernels.plugin_kernels.amd.ops import require_op as _require_amd_op
            warmup_qkv_peer_slab = _require_amd_op("gemm.minimax_m31.mxfp8.qkv_peer_slab_n10240_k6144").warmup_qkv_peer_slab
            warmup_qkv_peer_slab(device)
        if self._use_local_shared:
            from sglang.kernels.plugin_kernels.amd.ops import require_op as _require_amd_op
            _moe_op = _require_amd_op("moe.minimax_m31.mxfp4.h6144_i768_e128_top4")
            _moe_op.warm_up_shared_dense_full(device)
            logger.info("M31_V33_SP_LOCAL_SHARED warmed replicated TP1 shared expert (I=3072)")
        self.single = (ph,)
        self.pair = None
        self.dual = ()
        self.tri = ()
        self.quad = ()
        if paired:
            _same_eng = os.getenv("M31_V5_SP_SAME_ENGINES", "0") != "0"
            _engs = ((2, 4, 6),) * 4 if _same_eng else ((2, 4, 6), (3, 5, 7), (8, 10, 12), (9, 11, 13))
            _mode = sp_lane_mode()
            if _mode >= 4:
                self.quad = tuple(
                    lib.SdmaSeqParallelHandoffs(*args, QUAD_MAX_LANE, preferred_engines=_engs[i])
                    for i in range(4)
                )
                self.tri = self.quad[:3]
                self.dual = self.quad[:2]
                self.pair = Pair(max_lanes=4)
            elif _mode >= 3:
                self.tri = tuple(
                    lib.SdmaSeqParallelHandoffs(*args, TRI_MAX_LANE, preferred_engines=_engs[i])
                    for i in range(3)
                )
                self.dual = self.tri[:2]
                self.pair = Pair(max_lanes=3)
            else:
                self.dual = tuple(
                    lib.SdmaSeqParallelHandoffs(*args, MAX_BATCH // 2, preferred_engines=_engs[i])
                    for i in range(2)
                )
                self.pair = Pair(max_lanes=2)
        logger.info("MiniMax TP4 SP ready, SDMA enabled=%s", paired)

    def lanes(self, fb, x):
        if (
            fb.forward_mode != ForwardMode.EXTEND
            or fb.can_run_tbo
            or x.dtype != torch.bfloat16
            or x.ndim != 2
            or x.shape[1] != self.lib.H
            or torch.cuda.is_current_stream_capturing()
            or is_in_breakable_cuda_graph()
        ):
            return ()
        return partitions(x.shape[0], self.pair is not None)

    def run(self, model, x, positions, fb, cuts):
        _ensure_sp_dbo_query()
        if len(cuts) in (2, 3, 4) and os.getenv("M31_V4_SP_FULL_DBO", "1") != "0":
            sub_fbs = _build_sub_forward_batches(fb, cuts, len(x))
            if sub_fbs is not None:
                return self._run_full_dbo(model, x, positions, sub_fbs, cuts, fb=fb)
        lanes = self.single if len(cuts) == 1 else (self.quad if len(cuts) == 4 else (self.tri if len(cuts) == 3 else self.dual))
        if len(cuts) not in self.seen:
            logger.info("MiniMax TP4 SP executing lanes=%d, tokens=%d", len(cuts), len(x))
            self.seen.add(len(cuts))
        stream = torch.cuda.current_stream(x.device)
        aux = AuxHiddenStateList()
        captures = set(model.layers_to_capture)
        _proj_fn = getattr(model, '_m31_dspark_projector', None)
        _draft_owner = getattr(_proj_fn, '__self__', None)
        _use_local_fc = (
            os.getenv('M31_V16_SP_LOCAL_FC', '1') != '0'
            and fb.forward_mode.is_extend()
            and fb.capture_hidden_mode.is_full()
            and _draft_owner is not None
            and getattr(_draft_owner, '_m31_fc_full_w', None) is not None
            and len(captures) == getattr(model, '_m31_dspark_num_features', 0) == 5
        )
        residuals = [self.lib.shard(x[s], self.rank) for s in cuts]
        local_taps = [[residuals[i]] if (0 in captures) else [] for i in range(len(cuts))] if _use_local_fc else None
        regions = (
            _sp_qkv_spans(len(x), cuts[0].stop)
            if (len(cuts) == 2 and os.getenv("M31_V3_SP_DIRECT_QKV", "1") != "0")
            else None
        )
        direct = regions is not None
        arena = None

        def emit(i, pair, idx):
            nonlocal arena
            if not direct:
                return pair
            proj = model.layers[idx].self_attn._fused_qkv_index
            weights = (proj.weight, proj.weight_scale_inv)
            if i == 0:
                arena = x.new_empty((regions[1].stop, 2560))
            res = _sp_project_into(*pair, weights, arena[regions[i]])
            if res is None:
                arena[regions[i]].copy_(_project(*pair, weights))
                return arena[regions[i]]
            return res

        def branch(fn):
            if len(cuts) == 1:
                return (fn(0, lanes[0], {}),)

            def run(i, switch):
                with torch.cuda.device(x.device), torch.cuda.stream(stream), torch.inference_mode():
                    _IN_SP_DBO.on = True
                    try:
                        return fn(i, lanes[i], {"between": switch})
                    finally:
                        _IN_SP_DBO.on = False

            return self.pair.run(run, n_lanes=len(cuts), shift=0)

        use_qkv_a2a = self._use_qkv_a2a and len(cuts) == 1 and os.getenv("M31_V21_QKV_A2A_SINGLE", "1") != "0"

        def initial(i, ph, kw):
            if use_qkv_a2a:
                return ph.input_gather_qkv(
                    model.layers[0].input_layernorm(residuals[i]),
                    *model.layers[0].self_attn._m31_sp_qkv_full,
                    **kw,
                )
            pair = ph.input_gather(model.layers[0].input_layernorm(residuals[i]), **kw)
            return emit(i, pair, 0)

        if 0 in captures and not _use_local_fc:
            aux.capture(x)
        packed = branch(initial)
        for li, layer in enumerate(model.layers):
            attn = layer.self_attn
            if use_qkv_a2a:
                projected = packed[0][: len(x)]
            elif direct:
                projected = arena[: len(x)]
                arena = None
            else:
                qkv = attn._fused_qkv_index
                wq = (qkv.weight, qkv.weight_scale_inv)
                projected = _restore(
                    [
                        _project(*p, wq)[: s.stop - s.start]
                        for p, s in zip(packed, cuts)
                    ]
                )
            prepared = attn.forward_prepare(positions, None, fb, sp_qkv=projected)
            out = attn.forward_core(prepared, sp_output=True)
            del projected, prepared, packed
            _require(out.shape == (len(x), 2048) and out.dtype == torch.bfloat16,
                     "a BF16 local attention output")
            last = li + 1 == model.end_layer

            def feed(i, ph, kw):
                mlp = layer.mlp
                post = layer.post_attention_layernorm
                args = (
                    out[cuts[i]], *attn._m31_sp_o, residuals[i],
                    post.weight, post.variance_epsilon,
                )
                shared_local = None
                if layer.is_layer_sparse:
                    weights = mlp._mxfp4_weights
                    sf = (
                        None
                        if (last or os.getenv("M31_V33_SP_LOCAL_SHARED", "1") == "0")
                        else getattr(mlp, "_m31_sp_shared_full", None)
                    )
                    if sf is not None:
                        features, res, shared_local = ph.attention_moe(
                            *args, weights, shared_full=sf, **kw
                        )
                    else:
                        features, res = ph.attention_moe(*args, weights, **kw)
                    partial = mlp._mxfp4_moe(features, weights, return_partials=True)
                    del features
                else:
                    q, s, res = ph.attention_dense(*args, **kw)
                    partial = _dense(mlp, q, s)
                    del q, s
                if last:
                    normed, res = model.norm(ph.ffn_reduce_scatter(partial, **kw), res)
                    value = ph.gather(normed, **kw)[: cuts[i].stop - cuts[i].start]
                elif use_qkv_a2a:
                    nxt_layer = model.layers[li + 1]
                    nxt = nxt_layer.input_layernorm
                    value, res = ph.ffn_norm_qkv_a2a(
                        partial, res, nxt.weight, nxt.variance_epsilon,
                        *nxt_layer.self_attn._m31_sp_qkv_full,
                        shared_local=shared_local, **kw,
                    )
                else:
                    nxt = model.layers[li + 1].input_layernorm
                    q, s, res = ph.ffn_norm_gather(
                        partial, res, nxt.weight, nxt.variance_epsilon,
                        shared_local=shared_local, **kw,
                    )
                    value = (q, s)
                del shared_local
                residuals[i] = res
                # DSpark reads the unnormalized residual *after* the layer.
                tap = None
                if _use_local_fc:
                    if li + 1 in captures:
                        local_taps[i].append(res)
                    if last:
                        _pl = _draft_owner.project_sp_local_taps(local_taps[i])
                        local_taps[i].clear()
                        tap = ph.gather(_pl, **kw)[: cuts[i].stop - cuts[i].start]
                elif li + 1 in captures:
                    tap = ph.gather(res, **kw)[: cuts[i].stop - cuts[i].start]
                if not last and not use_qkv_a2a:
                    value = emit(i, value, li + 1)
                return value, tap

            results = branch(feed)
            del out
            packed = tuple(part[0] for part in results)
            if _use_local_fc:
                if last:
                    _proj_out = _restore([part[1] for part in results])
            elif li + 1 in captures:
                aux.capture(_restore([part[1] for part in results]))
            del results
        hidden = _restore(packed)
        if _use_local_fc:
            return (hidden, _proj_out)
        return (hidden, aux) if aux else hidden

    def _run_full_dbo(self, model, x, positions, sub_fbs, cuts, fb=None):
        from sglang.kernels.ops.attention.minimax_sparse.prefill import m31_batch_packed

        n_lanes = len(cuts)
        lanes = self.quad if n_lanes == 4 else (self.tri if n_lanes == 3 else self.dual)
        dbo6 = (
            os.getenv("M31_V18_SP_DBO6", "0") != "0"
            and n_lanes == 2
            and all((s.stop - s.start) > 4096 for s in cuts)
        )
        dbo6_attn = dbo6 and (os.getenv("M31_V18_SP_DBO6_ATTN", "0") != "0")
        dbo6_moe = dbo6 and (os.getenv("M31_V18_SP_DBO6_MOE", "1") != "0")
        default_shift = (
            "4" if (dbo6_attn and dbo6_moe)
            else ("3" if (dbo6_attn or dbo6_moe)
            else ("2" if (n_lanes == 2 and self._use_local_shared) else "1"))
        )
        shift = max(0, min(5, int(os.getenv("M31_V5_SP_SHIFT", os.getenv("M31_V4_SP_PHASE_SHIFT", default_shift)))))
        use_pack_out = os.getenv("M31_V6_SP_PACK_OUT", "1") != "0"
        if ("full_dbo", n_lanes, shift, use_pack_out, dbo6) not in self.seen:
            logger.info(
                "M31_V6_SP_FULL_DBO active lanes=%d tokens=%d cuts=%s shift=%d pack_out=%s dbo6=%s",
                n_lanes, len(x), tuple(s.stop - s.start for s in cuts), shift, use_pack_out, dbo6,
            )
            self.seen.add(("full_dbo", n_lanes, shift, use_pack_out, dbo6))
        stream = torch.cuda.current_stream(x.device)
        aux = AuxHiddenStateList()
        captures = set(model.layers_to_capture)
        _proj_fn = getattr(model, '_m31_dspark_projector', None)
        _draft_owner = getattr(_proj_fn, '__self__', None)
        _use_local_fc = (
            os.getenv('M31_V16_SP_LOCAL_FC', '1') != '0'
            and fb is not None
            and fb.forward_mode.is_extend()
            and fb.capture_hidden_mode.is_full()
            and _draft_owner is not None
            and getattr(_draft_owner, '_m31_fc_full_w', None) is not None
            and len(captures) == getattr(model, '_m31_dspark_num_features', 0) == 5
        )
        residuals = [self.lib.shard(x[s], self.rank) for s in cuts]
        sub_pos = tuple(positions[s].contiguous() for s in cuts)
        tap_bufs = {} if _use_local_fc else {li + 1: x.new_empty(x.shape) for li in range(len(model.layers)) if (li + 1) in captures}
        proj_buf = x.new_empty(x.shape) if _use_local_fc else None
        hidden_buf = x.new_empty(x.shape)

        if 0 in captures and not _use_local_fc:
            aux.capture(x)

        use_qkv_a2a = self._use_qkv_a2a and os.getenv("M31_V21_QKV_A2A_DBO", "1") != "0"

        def lane_run(i, switch):
            ph = lanes[i]
            res = residuals[i]
            lane_taps = ([res] if (0 in captures) else []) if _use_local_fc else None
            fb_i = sub_fbs[i]
            pos_i = sub_pos[i]
            n_i = len(pos_i)
            padded_i = 4 * res.shape[0]
            kw = {"between": switch}
            with torch.cuda.device(x.device), torch.cuda.stream(stream), torch.inference_mode():
                _IN_SP_DBO.on = True
                try:
                    if use_qkv_a2a:
                        proj_full = ph.input_gather_qkv(
                            model.layers[0].input_layernorm(res),
                            *model.layers[0].self_attn._m31_sp_qkv_full,
                            **kw,
                        )
                        pair = None
                    else:
                        pair = ph.input_gather(model.layers[0].input_layernorm(res), **kw)
                        proj_full = None
                    for li, layer in enumerate(model.layers):
                        attn = layer.self_attn
                        if use_qkv_a2a:
                            projected = proj_full[:n_i]
                        else:
                            qkv = attn._fused_qkv_index
                            projected = _project(*pair, (qkv.weight, qkv.weight_scale_inv))[:n_i]
                        prepared = attn.forward_prepare(pos_i, None, fb_i, sp_qkv=projected)
                        if dbo6_attn:
                            switch()
                        send_buf = None
                        if use_pack_out and n_i >= 1024:
                            send_buf = torch.empty((padded_i, 2112), dtype=torch.uint8, device=x.device)
                            if n_i < padded_i:
                                send_buf[n_i:].zero_()
                            m31_batch_packed.set_pack_out(send_buf[:n_i])
                        try:
                            out_i = attn.forward_core(prepared, sp_output=True)
                        finally:
                            if send_buf is not None:
                                m31_batch_packed.clear_pack_out()
                        del projected, prepared, pair, proj_full
                        if send_buf is not None and out_i.dtype == torch.uint8 and out_i.shape == (n_i, 2112):
                            handoff_in = send_buf
                        else:
                            _require(
                                out_i.shape == (n_i, 2048) and out_i.dtype == torch.bfloat16,
                                "a BF16 local attention output",
                            )
                            handoff_in = out_i
                        mlp = layer.mlp
                        post = layer.post_attention_layernorm
                        last = li + 1 == model.end_layer
                        args = (handoff_in, *attn._m31_sp_o, res, post.weight, post.variance_epsilon)
                        shared_local = None
                        if layer.is_layer_sparse:
                            weights = mlp._mxfp4_weights
                            sf = (
                                getattr(mlp, "_m31_sp_shared_full", None)
                                if (self._use_local_shared and not last)
                                else None
                            )
                            if sf is not None:
                                features, res, shared_local = ph.attention_moe(
                                    *args, weights, shared_full=sf, **kw
                                )
                            else:
                                features, res = ph.attention_moe(*args, weights, **kw)
                            partial = mlp._mxfp4_moe(
                                features, weights, return_partials=True,
                                between=(switch if dbo6_moe else None),
                            )
                            del features
                        else:
                            q, s, res = ph.attention_dense(*args, **kw)
                            partial = _dense(mlp, q, s, between=(switch if dbo6_moe else None))
                            del q, s
                        del out_i, handoff_in, send_buf
                        if last:
                            normed, res = model.norm(ph.ffn_reduce_scatter(partial, **kw), res)
                            ph.gather(normed, out=hidden_buf[cuts[i]], **kw)
                            value = None
                            pair = None
                            proj_full = None
                        elif use_qkv_a2a:
                            nxt_layer = model.layers[li + 1]
                            nxt = nxt_layer.input_layernorm
                            proj_full, res = ph.ffn_norm_qkv_a2a(
                                partial, res, nxt.weight, nxt.variance_epsilon,
                                *nxt_layer.self_attn._m31_sp_qkv_full,
                                shared_local=shared_local, **kw,
                            )
                            pair = None
                        else:
                            nxt = model.layers[li + 1].input_layernorm
                            q, s, res = ph.ffn_norm_gather(
                                partial, res, nxt.weight, nxt.variance_epsilon,
                                shared_local=shared_local, **kw,
                            )
                            pair = (q, s)
                            proj_full = None
                        del shared_local
                        if _use_local_fc:
                            if li + 1 in captures:
                                lane_taps.append(res)
                            if last:
                                _pl = _draft_owner.project_sp_local_taps(lane_taps)
                                lane_taps.clear()
                                ph.gather(_pl, out=proj_buf[cuts[i]], **kw)
                        elif li + 1 in tap_bufs:
                            ph.gather(res, out=tap_bufs[li + 1][cuts[i]], **kw)
                    return value
                finally:
                    _IN_SP_DBO.on = False

        self.pair.run(lane_run, n_lanes=n_lanes, shift=shift)
        if _use_local_fc:
            return (hidden_buf, proj_buf)
        for li in range(len(model.layers)):
            if (li + 1) in tap_bufs:
                aux.capture(tap_bufs[li + 1], owned=True)
        return (hidden_buf, aux) if aux else hidden_buf
