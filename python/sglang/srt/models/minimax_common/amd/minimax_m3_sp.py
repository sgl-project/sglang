# SPDX-License-Identifier: Apache-2.0
"""TP4 sequence-parallel MiniMax prefill on gfx950.

Each rank owns a quarter of the token rows through the FFN. A peer-slab
projection restores head parallelism for attention. Large batches interleave
two lanes on one stream, in causal order even across a split request.
"""

from contextvars import ContextVar

import torch
import torch.distributed as dist

from sglang.kernels.ops.attention.minimax_sparse.prefill import m31_batch_packed
from sglang.kernels.plugin_kernels.amd import minimax_m31 as mono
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
        and getattr(layer, "_m31_linear", None) is None,
        "row-major E4M3 weights with block-32 UE8M0 scales before reshuffling",
    )
    return w, s.detach().view(torch.uint8)


def _pack(layer, tp=None):
    w, s = _row_major(layer)
    if tp is None:
        # Preserve the original registered weights for the decode path.
        w = w.clone(memory_format=torch.contiguous_format)
        s = s.clone(memory_format=torch.contiguous_format)
    else:
        _require(w.shape == (6144, 2048), "a [6144, 2048] o_proj shard")
        w, s = _gather_k(w, tp), _gather_k(s, tp)
    return mono.prepare("mxfp8_linear", w, s, max_rows=MAX_BATCH, inplace=True)


def _gather_shared(shared, tp):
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
    return (
        _gather_gate_up(w13, tp),
        _gather_gate_up(s13, tp),
        _gather_k(w2, tp),
        _gather_k(s2, tp),
    )


@torch.no_grad()
def pack_before_quant(model):
    """Materialize the SP copies before the decode path transforms its weights."""
    if not tp4_enabled():
        return
    tp = _tp()
    _require(
        model.start_layer == 0 and model.end_layer == 60, "the full 60-layer model"
    )
    _require(model.use_gemma_norm and model.finalize_norm is None, "Gemma norms")
    local_shared = get_disagg().disaggregation_mode != "decode"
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
        attn._m31_sp_o = _pack(attn.o_proj, tp)
        mlp = layer.mlp
        if layer.is_layer_sparse:
            mlp._m31_sp_shared_full = (
                _gather_shared(mlp.shared_experts, tp)
                if local_shared and mlp.shared_experts is not None
                else None
            )
        else:
            _require(mlp.fuse_swiglu_oai_mxfp8, "the dense SwiGLU-OAI MLP")
            mlp._m31_sp_up = _pack(mlp.gate_up_proj)
            mlp._m31_sp_down = _pack(mlp.down_proj)


def _warmup_cache_store(attn):
    """Compile the prefill stores before peers start waiting on SDMA.

    Graph capture can miss long prefixes, where the page scorer reads FP8
    queries. Use scratch pages so warmup never touches a live request.
    """
    from sglang.kernels.ops.attention.minimax_m3_qk_norm_rope import (
        sparse_qk_index_gemma_rmsnorm_rope_cache,
    )
    from sglang.kernels.ops.attention.minimax_sparse.common.nvfp4 import Nvfp4Cache

    device = attn.q_norm.weight.device

    def pages(*shape):
        return Nvfp4Cache(
            torch.empty(*shape, 128, 64, dtype=torch.uint8, device=device),
            torch.empty(*shape, 128, 8, dtype=torch.uint8, device=device),
        )

    caches = pages(4, 1), pages(4, 1), pages(4)
    qkv = torch.zeros((512, 2560), dtype=torch.bfloat16, device=device)
    slots = torch.arange(512, device=device)
    # The tiled kernel changes its wave count above 256 tokens.
    for n in (16, 512):
        for fp8 in (False, True):
            sparse_qk_index_gemma_rmsnorm_rope_cache(
                *qkv[:n].split((2048, 128, 128, 128, 128), dim=1),
                *caches,
                slots[:n],
                attn.q_norm.weight,
                attn.k_norm.weight,
                attn.index_q_norm.weight,
                attn.index_k_norm.weight,
                slots[:n],
                attn.rotary_emb.cos_sin_cache,
                attn.q_norm.variance_epsilon,
                attn.head_dim,
                attn.rotary_dim,
                attn.rotary_emb.is_neox_style,
                idx_q_fp8=fp8,
                fp32_norm_rope=True,
            )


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
        self.enabled = tp4_enabled()
        if not self.enabled:
            return
        tp = _tp()
        weights = None
        for layer in model.layers:
            attn = layer.self_attn
            proj = attn._fused_qkv_index
            _require(
                proj is not None
                and proj._m31_linear is not None
                and proj.weight.shape == (2560, 6144),
                "packed MXFP8 QKV and index weights",
            )
            attn._m31_sp_qkv_full = (
                _gather(proj.weight, tp).view(torch.float8_e4m3fn),
                _gather(proj.weight_scale_inv, tp),
            )
            if layer.is_layer_sparse:
                weights = layer.mlp._mxfp4_moe.weights
                _require(
                    weights is not None and weights.shared_weights is not None,
                    "MXFP4 MoE with separate shared experts",
                )
            else:
                for w in (layer.mlp._m31_sp_up, layer.mlp._m31_sp_down):
                    w.warm_up()
        _require(weights is not None, "at least one MoE layer")
        first = model.layers[0].self_attn
        _warmup_cache_store(first)
        self.exchange = mono.prepare(
            "prefill_exchange",
            tp.cpu_group,
            first._m31_sp_o,
            weights,
            MAX_BATCH,
            paired=paired,
            overlap=_OVERLAP.get,
        )
        tp.on_destroy(self.exchange.close)
        self.exchange.warm_up()
        self.pair = None
        if paired:
            self.pair = Pair()
            # Destruction runs in reverse registration order. Join the workers
            # before closing IPC handles and tearing down the CPU group.
            tp.on_destroy(self.pair.close)

    def lanes(self, fb, x):
        if (
            not self.enabled
            or fb.forward_mode != ForwardMode.EXTEND
            or fb.can_run_tbo
            or self.exchange.blocker(x) is not None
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
            layer.self_attn._m31_sp_o.weight,
            layer.self_attn._m31_sp_o.scales,
            residual,
            post.weight,
            post.variance_epsilon,
        )
        if layer.is_layer_sparse:
            weights = mlp._mxfp4_moe.weights
            shared = None if last else mlp._mxfp4_moe.full
            if shared is not None:
                features, residual, local = lane.attention_moe(
                    *args, weights, shared_full=shared, **kwargs
                )
            else:
                features, residual = lane.attention_moe(*args, weights, **kwargs)
                local = None
            partial = mlp._mxfp4_moe(features, return_partials=True)
            return partial, residual, local

        codes, scales, residual = lane.attention_dense(*args, **kwargs)
        up = mlp._m31_sp_up.row_major(codes, scales)
        activated = swiglu_no_interleaved_with_alpha_and_limit(
            up, mlp.swiglu_alpha, mlp.swiglu_limit
        )
        return mlp._m31_sp_down(activated), residual, None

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
        residuals = [self.exchange(x[cut]) for cut in cuts]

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
                        run_lane(i, self.exchange.dual[i], between=switch)
                    finally:
                        _OVERLAP.reset(token)

            self.pair.run(worker)
        else:
            run_lane(0, self.exchange.single)
        if project is not None:
            return hidden, features
        for snapshot in snapshots.values():
            aux.capture(snapshot, owned=True)
        return (hidden, aux) if aux else hidden
