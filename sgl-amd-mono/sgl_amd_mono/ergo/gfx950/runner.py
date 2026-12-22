# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# Adapted for SGLang from vllm-project/vllm at 2573ec592e (Apache-2.0):
# vllm/models/ergo/amd/mono/runtime.py
"""Build the persistent layer launches and bind SGLang's live Ergo tensors."""

import logging
import os

import torch
import torch.distributed as dist
from sglang.srt.model_executor.forward_context import get_attn_backend
from sglang.srt.runtime_context import get_parallel

from sgl_amd_mono.common import guard
from sgl_amd_mono.common.peer import PeerBuffer
from sgl_amd_mono.common.precompile import compile_only

from . import layer as K
from . import layout as L

logger = logging.getLogger(__name__)
_USE_SWA_ENV = os.environ.get("SGLANG_AMD_MONO_ERGO_SWA", "1") != "0"
_USE_GLOBAL_ENV = os.environ.get("SGLANG_AMD_MONO_ERGO_GLOBAL", "1") != "0"

SGLANG_READS = {
    "srt/runtime_context.py": ("get_parallel",),
    "srt/model_executor/forward_context.py": ("get_attn_backend",),
    "srt/layers/attention/base_attn_backend.py": ("kv_layers",),
    "srt/layers/attention/triton_backend.py": (
        "get_fused_kv_write_buffers",
        "_window_rail",
        "forward_metadata",
    ),
    "srt/layers/radix_attention.py": ("RadixAttention.forward(save_kv_cache)",),
    "srt/models/ergo.py": (
        "ErgoModel",
        "ErgoBlock",
        "_norm_heads",
        "post_attention_norm",
        "post_ffn_norm",
        "attention_norm",
        "ffn_norm",
        "post_attention_residual",
        "post_ffn_residual",
        "experts",
        "expert_output_norm",
        "first_local_expert_id",
        "end_local_expert_id",
        '"residual_coefficient"',
        '"branch_coefficient"',
        "shared_expert_output_norm",
        "shared_up_proj",
        "shared_down_proj",
        "router_bias",
        "gate_kernel",
        "attn",
        "rotary_emb",
        "wqkv",
        "q_norm",
        "k_norm",
        "wo",
        "aux_capture_layer_ids",
        "compute_dtype",
        "output",
        "logits_processor",
        "tok_embeddings",
        "norm",
        "layers",
    ),
}


def _attn_core(a, hidden, positions, forward_batch):
    qkv, _ = a.wqkv(hidden)
    q_size = a.wqkv.q_proj_shard_size
    kv_size = a.wqkv.kv_proj_shard_size
    q, k, v = qkv.split([q_size, kv_size, kv_size], dim=-1)
    q = a._norm_heads(q, a.q_norm)
    k = a._norm_heads(k, a.k_norm)
    if a.rotary_emb is not None:
        q, k = a.rotary_emb(positions, q, k)
    return a.attn(q, k, v, forward_batch)


def layer_tensors(block, following):
    ffn = block.feed_forward
    e = ffn.experts
    norm = ffn.expert_output_norm.scale[
        ffn.first_local_expert_id : ffn.end_local_expert_id
    ]
    return dict(
        w_o=block.attention.wo.weight,
        post_attn_w=block.post_attention_norm.weight,
        attn_bc=block.post_attention_residual.branch_coefficient,
        attn_rc=block.post_attention_residual.residual_coefficient,
        ffn_w=block.ffn_norm.weight,
        w_gate=ffn.gate_kernel,
        router_bias=ffn.router_bias,
        w_su=ffn.shared_up_proj.weight,
        w_sd=ffn.shared_down_proj.weight,
        w13=e.w13_weight,
        w13s=e.w13_weight_scale,
        w2=e.w2_weight,
        w2s=e.w2_weight_scale,
        enorm=norm,
        shared_scale=ffn.shared_expert_output_norm.scale,
        post_ffn_w=block.post_ffn_norm.weight,
        ffn_bc=block.post_ffn_residual.branch_coefficient,
        ffn_rc=block.post_ffn_residual.residual_coefficient,
        next_w=following.weight,
    )


class ErgoRunner:
    def __init__(self, model, ctx):
        self.model = model
        m = model.model
        group = get_parallel().attn_tp_group
        self.rank = group.rank_in_group
        self.tp = tp = group.world_size
        device = m.norm.weight.device
        self.peer = PeerBuffer(
            K.peer_buffer_bytes(tp), group.cpu_group, self.rank, tp, device
        )
        K.arm_peer_regions(self.peer)
        torch.cuda.synchronize(device)
        dist.barrier(group=group.cpu_group)
        self.epoch = torch.zeros(
            guard.GUARD_WORDS + K.BLOCKS, dtype=torch.int32, device=device
        )
        ticks = guard.deadline_ticks(ctx.deadline_s)
        self.epoch[guard.GUARD_DEADLINE] = (ticks + (1 << 31)) % (1 << 32) - (1 << 31)
        self.epoch[guard.GUARD_DEADLINE + 1] = ticks >> 32
        fault = guard.fault_injection(self.rank) or (0, 0)
        self.keys = {}
        self.keys_swa = {}
        self.keys_global = {}
        self._logged_swa = False
        self._logged_global = False
        self.scratch = {}
        self.outputs = {}
        # Global attention scale (all global layers share the same scaling)
        g_scaling = next(
            (
                blk.attention.attn.scaling
                for blk in m.layers
                if blk.attention.attn.sliding_window_size == -1
            ),
            L.HEAD_DIM**-0.5,
        )
        g_scale_log2e = float(g_scaling) * K.GA.LOG2E
        for s in ctx.widths:
            key = K.LayerBuild(
                tokens=s,
                tp=tp,
                eps=m.norm.eps,
                fault_site=fault[0],
                fault_after=fault[1],
            )
            key_swa = K.LayerBuild(
                tokens=s,
                tp=tp,
                eps=m.norm.eps,
                fault_site=fault[0],
                fault_after=fault[1],
                swa_attn=True,
            )
            self.keys[s] = key
            self.keys_swa[s] = key_swa
            if K.GA.supports(s):
                key_global = K.LayerBuild(
                    tokens=s,
                    tp=tp,
                    eps=m.norm.eps,
                    fault_site=fault[0],
                    fault_after=fault[1],
                    global_attn=True,
                    global_scale_log2e=g_scale_log2e,
                )
                self.keys_global[s] = key_global
            self.scratch[s] = torch.zeros(
                K.scratch_bytes(K.scratch_layout(s, tp)),
                dtype=torch.uint8,
                device=device,
            )
            self.outputs[s] = [self._buffers(s, device) for _ in range(2)]
            compile_only(K.build_layer(key))
            compile_only(K.build_layer(key_swa))
            if s in self.keys_global:
                compile_only(K.build_layer(self.keys_global[s]))
        self.weights = {}
        self.rope = {}
        table = next(
            l.attention.rotary_emb.cos_sin_cache
            for l in m.layers
            if l.attention.rotary_emb is not None
        )
        for i in range(1, len(m.layers)):
            nxt = m.layers[i + 1] if i + 1 < len(m.layers) else None
            args = layer_tensors(m.layers[i], nxt.attention_norm if nxt else m.norm)
            if nxt is not None:
                a = nxt.attention
                self.rope[i] = a.rotary_emb is not None
                args.update(
                    w_qkv=a.wqkv.weight,
                    q_norm_w=a.q_norm.weight,
                    k_norm_w=a.k_norm.weight,
                    cos_sin=a.rotary_emb.cos_sin_cache if self.rope[i] else table,
                )
            self.weights[i] = args

    def _buffers(self, s, device):
        def bf(width):
            return torch.empty((s, width), device=device, dtype=torch.bfloat16)

        return dict(
            out=bf(L.HIDDEN),
            res_out=torch.empty((s, L.HIDDEN), device=device, dtype=torch.float32),
            q_out=bf(L.core(self.tp)),
            k_out=bf(L.kvh(self.tp) * L.HEAD_DIM),
            v_out=bf(L.kvh(self.tp) * L.HEAD_DIM),
        )

    @torch.no_grad()
    def forward(self, plan, input_ids, positions, forward_batch, input_embeds=None):
        m = self.model.model
        s = plan.key.rows
        self.epoch[:1].add_(1)
        residual = (
            m.tok_embeddings(input_ids) if input_embeds is None else input_embeds
        ).float()
        hidden = m.layers[0].attention_norm(residual).to(m.compute_dtype)
        aux = []
        qkv = None
        kv = 0
        backend = get_attn_backend().resolve(forward_batch.forward_mode)
        for i, layer in enumerate(m.layers):
            if i == 0:
                residual, hidden = layer(
                    residual,
                    hidden,
                    m.layers[1].attention_norm,
                    positions,
                    forward_batch,
                )
            else:
                a = layer.attention
                use_swa = False
                use_global = False
                swa_args = {}
                if (
                    _USE_SWA_ENV
                    and qkv is not None
                    and kv == 1
                    and forward_batch.forward_mode.is_target_verify()
                    and a.attn.sliding_window_size == K.SWA.WINDOW
                    and not getattr(a.attn, "window_anchor_at_start", False)
                    and hasattr(backend, "_window_rail")
                    and getattr(backend, "forward_metadata", None) is not None
                ):
                    w_indptr, w_indices, _ = backend._window_rail(a.attn)
                    qo_indptr = backend.forward_metadata.qo_indptr
                    kc_cur = backend.kv_layers.read(a.attn.layer_id).key()
                    vc_cur = backend.kv_layers.read(a.attn.layer_id).value()
                    if (
                        w_indptr is not None
                        and w_indices is not None
                        and qo_indptr is not None
                        and w_indptr.dtype == torch.int32
                        and w_indices.dtype == torch.int64
                        and qo_indptr.dtype == torch.int64
                        and kc_cur.dtype == torch.bfloat16
                        and vc_cur.dtype == torch.bfloat16
                        and kc_cur.is_contiguous()
                        and vc_cur.is_contiguous()
                        and qkv[0].is_contiguous()
                        and qkv[1].is_contiguous()
                        and qkv[2].is_contiguous()
                    ):
                        use_swa = True
                        if not self._logged_swa and self.rank == 0:
                            self._logged_swa = True
                            logger.info(
                                "ErgoRunner: fused SWA-512 attention active (s=%d, layer=%d)",
                                s,
                                i,
                            )
                        swa_args = dict(
                            q_in=qkv[0],
                            k_in=qkv[1],
                            v_in=qkv[2],
                            k_cache_in=kc_cur,
                            v_cache_in=vc_cur,
                            qo_indptr=qo_indptr,
                            kv_indptr=w_indptr,
                            kv_indices=w_indices,
                        )
                elif (
                    _USE_GLOBAL_ENV
                    and s in self.keys_global
                    and qkv is not None
                    and kv == 2
                    and forward_batch.forward_mode.is_target_verify()
                    and a.attn.sliding_window_size == -1
                    and getattr(a.attn, "k_scale_float", None) in (None, 1.0)
                    and getattr(a.attn, "v_scale_float", None) in (None, 1.0)
                    and getattr(backend, "forward_metadata", None) is not None
                ):
                    fm = backend.forward_metadata
                    g_indptr = fm.kv_indptr
                    g_indices = fm.kv_indices
                    qo_indptr = fm.qo_indptr
                    kc_cur = backend.kv_layers.read(a.attn.layer_id).key()
                    vc_cur = backend.kv_layers.read(a.attn.layer_id).value()
                    if (
                        g_indptr is not None
                        and g_indices is not None
                        and qo_indptr is not None
                        and g_indptr.dtype == torch.int32
                        and g_indices.dtype == torch.int64
                        and qo_indptr.dtype == torch.int64
                        and kc_cur.dtype == torch.float8_e4m3fn
                        and vc_cur.dtype == torch.float8_e4m3fn
                        and kc_cur.is_contiguous()
                        and vc_cur.is_contiguous()
                        and qkv[0].is_contiguous()
                        and qkv[1].is_contiguous()
                        and qkv[2].is_contiguous()
                    ):
                        use_global = True
                        if not self._logged_global and self.rank == 0:
                            self._logged_global = True
                            logger.info(
                                "ErgoRunner: fused global FP8 attention active (s=%d, layer=%d)",
                                s,
                                i,
                            )
                        swa_args = dict(
                            q_in=qkv[0],
                            k_in=qkv[1],
                            v_in=qkv[2],
                            k_cache_in=kc_cur,
                            v_cache_in=vc_cur,
                            qo_indptr=qo_indptr,
                            kv_indptr=g_indptr,
                            kv_indices=g_indices,
                        )
                core = (
                    qkv[0]
                    if (use_swa or use_global)
                    else (
                        _attn_core(a, hidden, positions, forward_batch)
                        if qkv is None
                        else a.attn(*qkv, forward_batch, save_kv_cache=not kv)
                    )
                )
                buf = self.outputs[s][i % 2]
                args = dict(
                    self.weights[i],
                    **buf,
                    **swa_args,
                    positions=positions,
                    core=core,
                    residual=residual,
                )
                kv = 0
                if i in self.rope:
                    nxt = m.layers[i + 1].attention.attn
                    views = backend.get_fused_kv_write_buffers(nxt, forward_batch)
                    if views is not None:
                        kc, vc, loc = views
                        if (
                            kc.dtype in (torch.bfloat16, torch.float8_e4m3fn)
                            and kc.dtype == vc.dtype
                            and kc.is_contiguous()
                            and vc.is_contiguous()
                            and loc.dtype == torch.int64
                            and loc.is_contiguous()
                            and loc.numel() == s
                        ):
                            kv = 1 if kc.dtype == torch.bfloat16 else 2
                            args.update(k_cache=kc, v_cache=vc, slot_mapping=loc)
                K.run_layer(
                    self.keys_swa[s]
                    if use_swa
                    else (self.keys_global[s] if use_global else self.keys[s]),
                    args,
                    scratch=self.scratch[s],
                    peers=self.peer.addresses,
                    rank=self.rank,
                    epoch=self.epoch,
                    layer=i,
                    front=i in self.rope,
                    rope=self.rope.get(i, False),
                    kv=kv,
                )
                residual, hidden = buf["res_out"], buf["out"]
                qkv = (buf["q_out"], buf["k_out"], buf["v_out"])
            if i in m.aux_capture_layer_ids:
                aux.append(residual.to(m.compute_dtype))
        return self.model.logits_processor(
            input_ids,
            hidden,
            self.model.output,
            forward_batch,
            aux_hidden_states=aux or None,
        )
