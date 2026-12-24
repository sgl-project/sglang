# SPDX-License-Identifier: Apache-2.0
"""TP4 sequence-parallel MiniMax prefill on gfx950.

Each rank owns a quarter of the token rows through the FFN. A peer-slab
projection restores head parallelism for attention. Large batches interleave
two lanes on one stream, in causal order even across a split request.
"""

import ctypes
import os
from contextvars import ContextVar

import torch
import torch.distributed as dist

from sglang.kernels.ops.attention.minimax_sparse.prefill import m31_batch_packed
from sglang.kernels.plugin_kernels.amd.ops import require_op
from sglang.srt.distributed.parallel_state import get_attn_tp_group, get_tp_group
from sglang.srt.kernel_plugins.amd.minimax_m31 import tp4_enabled
from sglang.srt.layers.aux_hidden_states import AuxHiddenStateList
from sglang.srt.layers.layernorm import GemmaRMSNorm
from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe import (
    swiglu_no_interleaved_with_alpha_and_limit,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    is_in_breakable_cuda_graph,
)
from sglang.srt.runtime_context import get_disagg, get_parallel

from .minimax_m3_sp_pair import MAX_BATCH, Pair, can_split, partitions, split_batches

_OVERLAP = ContextVar("minimax_sp_overlap", default=False)
_GEMM = "gemm.minimax_m31.mxfp8"
_MOE = "moe.minimax_m31.mxfp4.h6144_i768_e128_top4"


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


def _gather(t, tp):
    # RCCL can gather both E4M3 weights and UE8M0 scales as bytes.
    n, k = t.shape
    local = t.detach().contiguous().view(torch.uint8)
    full = local.new_empty((4 * n, k))
    dist.all_gather_into_tensor(full, local, group=tp.device_group)
    return full


def _gather_k(t, tp):
    n, k = t.shape
    full = _gather(t, tp).view(4, n, k)
    return full.transpose(0, 1).reshape(n, 4 * k).view(t.dtype)


def _gather_gate_up(t, tp):
    # Restore all four gates, then all four up projections.
    n, k = t.shape
    full = _gather(t, tp).view(4, 2, n // 2, k)
    return full.transpose(0, 1).reshape(4 * n, k).view(t.dtype)


def _row_major(layer):
    w = layer.weight.detach()
    s = getattr(layer, "weight_scale_inv", None)
    if s is None:
        s = layer.weight_scale
    _require(
        w.dtype == torch.float8_e4m3fn
        and w.ndim == 2
        and s.element_size() == 1
        and s.shape == (w.shape[0], w.shape[1] // 32)
        and layer.bias is None
        and not getattr(layer, "_m31_akr_mxfp8", False),
        "row-major E4M3 weights with block-32 UE8M0 scales before reshuffling",
    )
    return w, s.detach().view(torch.uint8)


def _pack(gemm, layer, tp=None):
    w, s = _row_major(layer)
    if tp is None:
        # Preserve the original registered weights for the decode path.
        w = w.clone(memory_format=torch.contiguous_format)
        s = s.clone(memory_format=torch.contiguous_format)
    else:
        _require(w.shape == (6144, 2048), "a [6144, 2048] o_proj shard")
        w, s = _gather_k(w, tp), _gather_k(s, tp)
    _require(gemm.preshuffle_mxfp8_weight_(w, s), f"a tuned MXFP8 GEMM for {w.shape}")
    return w, s


def _pack_shared_full(moe, shared, tp):
    gate, down = shared.gate_up_proj, shared.down_proj
    if (
        gate.weight.shape != (1536, 6144)
        or down.weight.shape != (6144, 768)
        or gate.weight.dtype != torch.float8_e4m3fn
        or down.weight.dtype != torch.float8_e4m3fn
    ):
        return None
    w13, s13 = _row_major(gate)
    w2, s2 = _row_major(down)
    return moe.SharedFullWeights.from_row_major(
        _gather_gate_up(w13, tp),
        _gather_gate_up(s13, tp),
        _gather_k(w2, tp),
        _gather_k(s2, tp),
    )


def _prefills() -> bool:
    """A PD decode server takes no prompt, so it holds no full-width weights."""
    return tp4_enabled() and get_disagg().disaggregation_mode != "decode"


@torch.no_grad()
def pack_before_quant(model):
    """Materialize the SP copies before the decode path transforms its weights."""
    if not _prefills():
        return
    tp = _tp()
    _require(
        model.start_layer == 0 and model.end_layer == 60, "the full 60-layer model"
    )
    _require(model.use_gemma_norm and model.finalize_norm is None, "Gemma norms")
    gemm, moe = require_op(_GEMM), require_op(_MOE)
    for layer in model.layers:
        attn = layer.self_attn
        _require(
            attn.is_sparse_attention_layer
            and attn.disable_index_value
            and attn.q_size == 2048
            and attn.head_dim == 128,
            "all sparse layers with 16 local query heads and no index value head",
        )
        for norm in (layer.input_layernorm, layer.post_attention_layernorm):
            _require(
                isinstance(norm, GemmaRMSNorm)
                and norm.weight.shape == (6144,)
                and norm.weight.dtype == torch.bfloat16,
                "BF16 Gemma RMSNorm weights of width 6144",
            )
        attn._m31_sp_o = _pack(gemm, attn.o_proj, tp)
        mlp = layer.mlp
        if layer.is_layer_sparse:
            mlp._m31_sp_shared_full = (
                _pack_shared_full(moe, mlp.shared_experts, tp)
                if mlp.shared_experts is not None
                else None
            )
        else:
            _require(mlp.fuse_swiglu_oai_mxfp8, "the dense SwiGLU-OAI MLP")
            mlp._m31_sp_up = _pack(gemm, mlp.gate_up_proj)
            mlp._m31_sp_down = _pack(gemm, mlp.down_proj)


def _verify_ipc_runtime(tp, device, paired):
    """Check every rank before allocating shared buffers or waiting on peers."""
    host = require_op("comm.minimax_m31.int8.pull_collectives_ranks4_host")
    runtime = require_op("common.minimax_m31.hip_runtime")

    def address(symbol):
        return ctypes.cast(symbol, ctypes.c_void_p).value

    error = None
    try:
        torch_lib = ctypes.CDLL(torch._C.__file__, mode=os.RTLD_NOLOAD)
        handles = [runtime.load_hip_runtime()]
        if paired:
            sdma = require_op("comm.minimax_m31.bf16.sdma_push_ranks4_hsa")
            handles.append(sdma.hip())
            if address(sdma.hsa().hsa_init) != address(torch_lib.hsa_init):
                raise RuntimeError("SDMA and PyTorch selected different HSA runtimes")

        stream = torch.cuda.Stream(device=device)
        stream.synchronize()
        for lib in handles:
            # Ordinal alone can match even with the wrong runtime on device 0.
            if address(lib.hipGetDevice) != address(torch_lib.hipGetDevice):
                raise RuntimeError("IPC and PyTorch selected different HIP runtimes")
            ordinal = ctypes.c_int(-1)
            rc = lib.hipGetDevice(ctypes.byref(ordinal))
            stream_rc = lib.hipStreamQuery(ctypes.c_void_p(stream.cuda_stream))
            if rc or ordinal.value != device.index or stream_rc:
                raise RuntimeError(
                    f"HIP IPC verification failed {rc=} {stream_rc=} "
                    f"ordinal={ordinal.value} expected={device.index}"
                )
    except Exception as exc:
        error = repr(exc)
    errors = host.exchange(error, tp.rank_in_group, 4, tp.cpu_group)
    _require(not any(errors), f"matching ROCm IPC runtimes on all ranks, got {errors}")


def _attention(attn, projected, positions, fb, padded, paired):
    n = len(positions)
    prepared = attn.forward_prepare(positions, None, fb, sp_qkv=projected[:n])
    if paired:
        # The packed prefill kernel can write directly into the SDMA send
        # buffer. Other compatible attention kernels still return BF16 rows.
        send = torch.empty((padded, 2112), dtype=torch.uint8, device=projected.device)
        if n < padded:
            send[n:].zero_()
        m31_batch_packed.set_pack_out(send[:n])
    try:
        output = attn.forward_core(prepared, sp_output=True)
    finally:
        if paired:
            m31_batch_packed.clear_pack_out()
    if paired and output.dtype == torch.uint8 and output.shape == (n, 2112):
        _require(
            output.data_ptr() == send.data_ptr(), "the supplied packed SDMA destination"
        )
        return send
    _require(
        output.shape == (n, 2048) and output.dtype == torch.bfloat16,
        "a BF16 local attention output",
    )
    return output


def _local_projector(model, fb, captures):
    # DSpark can project the five local residuals into one hidden vector
    # before gathering. Otherwise preserve each individual capture.
    projector = getattr(model, "_m31_dspark_projector", None)
    owner = getattr(projector, "__self__", None)
    if (
        fb.capture_hidden_mode.is_full()
        and owner is not None
        and getattr(owner, "_m31_fc_full_w", None) is not None
        and len(captures) == model._m31_dspark_num_features == 5
    ):
        return owner.project_sp_local_taps
    return None


class Prefill:
    """Build the TP group's IPC handoffs before sizing the KV pool."""

    def __init__(self, model, paired):
        self.enabled = _prefills()
        if not self.enabled:
            return
        tp = _tp()
        self.rank = tp.rank_in_group
        self.lib = require_op(
            "comm.minimax_m31.int8.seq_parallel_handoffs_h6144_q2048_ranks4"
        )
        self.gemm = require_op(_GEMM)
        moe = require_op(_MOE)
        moe.set_dbo_query(_OVERLAP.get)
        weights = None
        for layer in model.layers:
            attn = layer.self_attn
            proj = attn._fused_qkv_index
            _require(
                proj is not None
                and proj._m31_akr_mxfp8
                and proj.weight.shape == (2560, 6144),
                "packed MXFP8 QKV and index weights",
            )
            attn._m31_sp_qkv_full = (
                _gather(proj.weight, tp).view(torch.float8_e4m3fn),
                _gather(proj.weight_scale_inv, tp),
            )
            if layer.is_layer_sparse:
                weights = layer.mlp._mxfp4_weights
                _require(
                    weights is not None and weights.shared_weights is not None,
                    "MXFP4 MoE with separate shared experts",
                )
            else:
                for w in (layer.mlp._m31_sp_up, layer.mlp._m31_sp_down):
                    self.gemm.warmup_mxfp8_gemm_weight(*w, MAX_BATCH, torch.bfloat16)
        _require(weights is not None, "at least one MoE layer")
        first = model.layers[0].self_attn
        device = first._m31_sp_o[0].device
        _verify_ipc_runtime(tp, device, paired)
        args = (self.rank, tp.cpu_group, device)
        self.single = self.lib.SeqParallelHandoffs(*args, MAX_BATCH)
        tp.on_destroy(self.single.close)
        self.single.warm_up(*first._m31_sp_o, weights)
        slab = require_op("gemm.minimax_m31.mxfp8.qkv_peer_slab_n10240_k6144")
        slab.warmup_qkv_peer_slab(device)
        moe.warm_up_shared_dense_full(device)
        self.pair = None
        self.dual = []
        if paired:
            # Disjoint SDMA engines keep the two producers independent.
            for engines in ((2, 4, 6), (3, 5, 7)):
                lane = self.lib.SdmaSeqParallelHandoffs(
                    *args, MAX_BATCH // 2, preferred_engines=engines
                )
                tp.on_destroy(lane.close)
                self.dual.append(lane)
            self.pair = Pair()
            # Destruction runs in reverse registration order. Join the workers
            # before closing IPC handles and tearing down the CPU group.
            tp.on_destroy(self.pair.close)

    def lanes(self, fb, x):
        if (
            not self.enabled
            or fb.forward_mode != ForwardMode.EXTEND
            or fb.can_run_tbo
            or x.dtype != torch.bfloat16
            or x.ndim != 2
            or x.shape[1] != self.lib.H
            or torch.cuda.is_current_stream_capturing()
            or is_in_breakable_cuda_graph()
        ):
            return ()
        cuts = partitions(len(x), self.pair is not None)
        if len(cuts) == 2 and not can_split(fb, len(x)):
            return ()
        return cuts

    def _ffn(self, lane, layer, out, residual, last, kwargs):
        mlp, post = layer.mlp, layer.post_attention_layernorm
        args = (
            out,
            *layer.self_attn._m31_sp_o,
            residual,
            post.weight,
            post.variance_epsilon,
        )
        if layer.is_layer_sparse:
            weights = mlp._mxfp4_weights
            shared = None if last else mlp._m31_sp_shared_full
            if shared is not None:
                features, residual, local = lane.attention_moe(
                    *args, weights, shared_full=shared, **kwargs
                )
            else:
                features, residual = lane.attention_moe(*args, weights, **kwargs)
                local = None
            partial = mlp._mxfp4_moe(features, weights, return_partials=True)
            return partial, residual, local

        codes, scales, residual = lane.attention_dense(*args, **kwargs)
        up = self.gemm.mxfp8_gemm(
            codes,
            scales,
            *mlp._m31_sp_up,
            torch.bfloat16,
            activation_scale_preshuffled=True,
        )
        activated = swiglu_no_interleaved_with_alpha_and_limit(
            up, mlp.swiglu_alpha, mlp.swiglu_limit
        )
        return self.gemm.mxfp8_linear(activated, *mlp._m31_sp_down), residual, None

    def run(self, model, x, positions, fb, cuts):
        paired = len(cuts) == 2
        batches = split_batches(fb, cuts) if paired else (fb,)
        captures = set(model.layers_to_capture)
        project = _local_projector(model, fb, captures)
        aux = AuxHiddenStateList()
        if 0 in captures and project is None:
            aux.capture(x)

        # SDMA gathers both lanes into disjoint views of the final tensor.
        # Single-lane gathers allocate and return an owned tensor instead.
        hidden = x.new_empty(x.shape) if paired else None
        features = x.new_empty(x.shape) if paired and project is not None else None
        snapshots = {
            i: x.new_empty(x.shape) if paired else None
            for i in sorted(captures)
            if i and project is None
        }
        residuals = [self.lib.shard(x[cut], self.rank) for cut in cuts]

        def run_lane(i, lane, **kwargs):
            nonlocal hidden, features
            cut = cuts[i]
            residual = residuals[i]
            pos = positions[cut].contiguous()
            n = len(pos)
            padded = 4 * residual.shape[0]
            taps = [residual] if project is not None and 0 in captures else []

            def gather(value, target):
                if paired:
                    lane.gather(value, out=target[cut], **kwargs)
                    return target
                return lane.gather(value)[:n]

            first = model.layers[0]
            qkv = lane.input_gather_qkv(
                first.input_layernorm(residual),
                *first.self_attn._m31_sp_qkv_full,
                **kwargs,
            )
            for index, layer in enumerate(model.layers, start=1):
                out = _attention(layer.self_attn, qkv, pos, batches[i], padded, paired)
                del qkv
                last = index == model.end_layer
                partial, residual, shared = self._ffn(
                    lane, layer, out, residual, last, kwargs
                )
                del out
                if last:
                    normed, residual = model.norm(
                        lane.ffn_reduce_scatter(partial, **kwargs), residual
                    )
                    hidden = gather(normed, hidden)
                else:
                    nxt = model.layers[index]
                    norm = nxt.input_layernorm
                    qkv, residual = lane.ffn_norm_qkv_a2a(
                        partial,
                        residual,
                        norm.weight,
                        norm.variance_epsilon,
                        *nxt.self_attn._m31_sp_qkv_full,
                        shared_local=shared,
                        **kwargs,
                    )
                del partial, shared
                # DSpark consumes each unnormalized residual after its layer.
                if index in captures:
                    if project is not None:
                        taps.append(residual)
                    else:
                        snapshots[index] = gather(residual, snapshots[index])
            if project is not None:
                features = gather(project(taps), features)

        if paired:
            stream = torch.cuda.current_stream(x.device)

            def worker(i, switch):
                with (
                    torch.cuda.device(x.device),
                    torch.cuda.stream(stream),
                    torch.inference_mode(),
                ):
                    token = _OVERLAP.set(True)
                    try:
                        run_lane(i, self.dual[i], between=switch)
                    finally:
                        _OVERLAP.reset(token)

            self.pair.run(worker)
        else:
            run_lane(0, self.single)
        if project is not None:
            return hidden, features
        for snapshot in snapshots.values():
            aux.capture(snapshot, owned=True)
        return (hidden, aux) if aux else hidden
