# SPDX-License-Identifier: Apache-2.0
"""Ergo 5-layer Qwen3 DSpark draft monokernel on gfx950 (TP=8, zero weight copies)."""

from __future__ import annotations

import logging
import os

import torch
import torch.distributed as dist
from sglang.kernels.plugin_kernels.amd.spec import (
    DeviceLimits,
    Feature,
    MonoSpec,
    Numerics,
    NumericsKind,
    Requirements,
)
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.runtime_context import get_parallel, get_spec

from sgl_amd_mono.common import guard
from sgl_amd_mono.common.peer import PeerBuffer
from sgl_amd_mono.common.precompile import compile_only

from .gfx950 import draft_layer as DK
from .gfx950 import layout as L

logger = logging.getLogger(__name__)

SGLANG_READS = {
    "kernels/plugin_kernels/amd/spec.py": (
        "DeviceLimits",
        "Feature",
        "MonoSpec",
        "Numerics",
        "NumericsKind",
        "Requirements",
    ),
    "srt/layers/logits_processor.py": ("LogitsProcessorOutput",),
    "srt/runtime_context.py": ("get_parallel", "get_spec"),
    "srt/models/dflash.py": (
        "DFlashDraftModel",
        "DFlashDecoderLayer",
        "DFlashAttention",
        "DFlashMLP",
        "input_adapter",
        "output_adapter",
        "embed_tokens",
        "layers",
        "norm",
        "block_size",
        "use_hc",
        "input_layernorm",
        "post_attention_layernorm",
        "post_self_attn_layernorm",
        "post_feedforward_layernorm",
        "attention_conv",
        "mlp_conv",
        "self_attn",
        "mlp",
        "qkv_proj",
        "o_proj",
        "q_norm",
        "k_norm",
        "rotary_emb",
        "attention_sink_bias",
        "v_scale",
        "save_kv_cache",
        "attn",
        "gate_up_proj",
        "down_proj",
    ),
    "srt/models/dspark.py": ("DSparkDraftModel", "forward_embed"),
}

DRAFT_HF_CONFIG = dict(
    model_type="qwen3",
    hidden_size=DK.H,
    num_hidden_layers=5,
    num_attention_heads=64,
    num_key_value_heads=8,
    head_dim=DK.D,
    intermediate_size=DK.DRAFT_INTER,
    sliding_window=32768,
    draft_vocab_size=262144,
    rms_norm_eps=1e-12,
)

DRAFT_WIDTHS = (6, 8, 12, 16)


def _dense(tensor, dtype, *shape):
    return (
        isinstance(tensor, torch.Tensor)
        and tensor.is_contiguous()
        and tensor.dtype == dtype
        and tuple(tensor.shape) == shape
    )


def _config_disable_reasons(cfg, hf_config):
    if os.environ.get("SGLANG_AMD_MONO_ERGO_DRAFT", "1") == "0":
        return ["disabled by SGLANG_AMD_MONO_ERGO_DRAFT=0"]
    if cfg.tp_size != DK.DRAFT_TP:
        return [
            f"Ergo DSpark draft mono requires tp_size={DK.DRAFT_TP}, got {cfg.tp_size}"
        ]
    if cfg.speculative_dspark_block_size not in (6, 8):
        return ["Ergo DSpark draft mono requires block_size 6 or 8"]
    return []


def _model_disable_reasons(model, hf_config, copies):
    if len(getattr(model, "layers", ())) != 5:
        return ["Ergo DSpark draft mono requires 5 layers"]
    if getattr(model, "use_hc", False):
        return ["Ergo DSpark draft mono does not support hyperconnections"]
    if not _dense(model.norm.weight, torch.bfloat16, DK.H):
        return ["Ergo DSpark draft mono needs contiguous bf16 final norm weight"]
    tp = DK.DRAFT_TP
    for i, layer in enumerate(model.layers):
        if layer.attention_conv is not None or layer.mlp_conv is not None:
            return [f"draft layer {i} has grouped conv"]
        if (
            layer.post_self_attn_layernorm is not None
            or layer.post_feedforward_layernorm is not None
        ):
            return [f"draft layer {i} has post sublayer norms"]
        a = layer.self_attn
        mlp = layer.mlp
        if a.attention_sink_bias is not None or a.v_scale is not None:
            return [f"draft layer {i} has sink bias or v_scale"]
        if not (
            _dense(layer.input_layernorm.weight, torch.bfloat16, DK.H)
            and _dense(layer.post_attention_layernorm.weight, torch.bfloat16, DK.H)
            and _dense(a.qkv_proj.weight, torch.bfloat16, L.qkv_rows(tp), DK.H)
            and _dense(a.o_proj.weight, torch.bfloat16, DK.H, L.core(tp))
            and _dense(a.q_norm.weight, torch.bfloat16, DK.D)
            and _dense(a.k_norm.weight, torch.bfloat16, DK.D)
            and _dense(
                mlp.gate_up_proj.weight, torch.bfloat16, 2 * DK.DRAFT_I_LOCAL, DK.H
            )
            and _dense(mlp.down_proj.weight, torch.bfloat16, DK.H, DK.DRAFT_I_LOCAL)
        ):
            return [f"draft layer {i} weights do not match bf16 row-major TP8 layout"]
        table = getattr(a.rotary_emb, "cos_sin_cache", None)
        if table is None or not _dense(table, torch.float32, table.shape[0], DK.D):
            return [f"draft layer {i} needs fp32 cos_sin_cache"]
        if not getattr(a.rotary_emb, "is_neox_style", False):
            return [f"draft layer {i} needs neox RoPE"]
    return []


def _tokens_per_request(model) -> int:
    bs = get_spec().speculative_dspark_block_size
    return int(bs if bs is not None else model.block_size)


class ErgoDraftRunner:
    def __init__(self, model, ctx):
        self.model = model
        p = get_parallel()
        group = p.tp_group
        self.rank = p.tp_rank
        self.tp = tp = p.tp_size
        device = model.norm.weight.device
        self.peer = PeerBuffer(
            DK.draft_peer_buffer_bytes(tp), group.cpu_group, self.rank, tp, device
        )
        DK.arm_peer_regions(self.peer)
        torch.cuda.synchronize(device)
        dist.barrier(group=group.cpu_group)
        self.epoch = torch.zeros(
            guard.GUARD_WORDS + DK.BLOCKS, dtype=torch.int32, device=device
        )
        ticks = guard.deadline_ticks(ctx.deadline_s)
        self.epoch[guard.GUARD_DEADLINE] = (ticks + (1 << 31)) % (1 << 32) - (1 << 31)
        self.epoch[guard.GUARD_DEADLINE + 1] = ticks >> 32
        fault = guard.fault_injection(self.rank) or (0, 0)
        self.keys = {}
        self.scratch = {}
        self.outputs = {}
        for s in ctx.widths:
            key = DK.DraftBuild(
                tokens=s,
                tp=tp,
                eps=float(model.norm.variance_epsilon),
                fault_site=fault[0],
                fault_after=fault[1],
            )
            self.keys[s] = key
            self.scratch[s] = torch.zeros(
                DK.draft_scratch_bytes(DK.draft_scratch_layout(s, tp)),
                dtype=torch.uint8,
                device=device,
            )
            self.outputs[s] = [self._buffers(s, device) for _ in range(2)]
            compile_only(DK.build_draft_front(key))
            compile_only(DK.build_draft_layer(key))

        # Bind live weights in place (zero copies)
        l0 = model.layers[0]
        self.front0_weights = dict(
            in_w=l0.input_layernorm.weight,
            w_qkv=l0.self_attn.qkv_proj.weight,
            q_norm_w=l0.self_attn.q_norm.weight,
            k_norm_w=l0.self_attn.k_norm.weight,
            cos_sin=l0.self_attn.rotary_emb.cos_sin_cache,
        )
        self.layer_weights = []
        n_layers = len(model.layers)
        for i, layer in enumerate(model.layers):
            nxt = model.layers[i + 1] if i + 1 < n_layers else None
            w = dict(
                w_o=layer.self_attn.o_proj.weight,
                post_attn_w=layer.post_attention_layernorm.weight,
                w_gu=layer.mlp.gate_up_proj.weight,
                w_down=layer.mlp.down_proj.weight,
                next_w=nxt.input_layernorm.weight
                if nxt is not None
                else model.norm.weight,
            )
            if nxt is not None:
                na = nxt.self_attn
                w.update(
                    w_qkv=na.qkv_proj.weight,
                    q_norm_w=na.q_norm.weight,
                    k_norm_w=na.k_norm.weight,
                    cos_sin=na.rotary_emb.cos_sin_cache,
                )
            self.layer_weights.append(w)
        if self.rank == 0:
            logger.info(
                "ErgoDraftRunner: 5-layer DSpark draft mono built for widths=%s (zero weight copies)",
                list(ctx.widths),
            )

    def _buffers(self, s, device):
        def bf(width):
            return torch.empty((s, width), device=device, dtype=torch.bfloat16)

        return dict(
            out=bf(DK.H),
            res_out=bf(DK.H),
            q_out=bf(L.core(self.tp)),
            k_out=bf(L.kvh(self.tp) * DK.D),
            v_out=bf(L.kvh(self.tp) * DK.D),
        )

    @torch.no_grad()
    def forward(
        self,
        plan,
        input_ids,
        positions,
        forward_batch,
        input_embeds=None,
        *args,
        **kwargs,
    ):
        m = self.model
        if input_embeds is None:
            if m.embed_tokens is not None:
                input_embeds = m.embed_tokens(input_ids)
            elif hasattr(m, "forward_embed"):
                input_embeds = m.forward_embed(input_ids)
            else:
                raise ValueError("ErgoDraftRunner requires input_embeds")
        dt = getattr(m, "_embed_cast_dtype", None)
        x = m.input_adapter(input_embeds if dt is None else input_embeds.to(dt))
        if not x.is_contiguous():
            x = x.contiguous()
        s = int(plan.key.rows)
        key = self.keys[s]
        scratch = self.scratch[s]
        self.epoch[:1].add_(1)

        # Layer 0 front: input_layernorm + qkv + qk_norm + neox RoPE
        buf0 = self.outputs[s][0]
        DK.run_draft_front(
            key,
            dict(
                self.front0_weights,
                x_in=x,
                out=buf0["out"],
                positions=positions,
                q_out=buf0["q_out"],
                k_out=buf0["k_out"],
                v_out=buf0["v_out"],
            ),
            scratch=scratch,
            epoch=self.epoch,
            layer=0,
        )
        residual = x
        q, k, v = buf0["q_out"], buf0["k_out"], buf0["v_out"]
        n_layers = len(m.layers)
        for i, layer in enumerate(m.layers):
            a = layer.self_attn
            akw = {} if a.save_kv_cache else {"save_kv_cache": False}
            core = a.attn(q, k, v, forward_batch, **akw)
            buf = self.outputs[s][(i + 1) % 2]
            DK.run_draft_layer(
                key,
                dict(
                    self.layer_weights[i],
                    **buf,
                    positions=positions,
                    core=core,
                    residual=residual,
                ),
                scratch=scratch,
                peers=self.peer.addresses,
                rank=self.rank,
                epoch=self.epoch,
                layer=i + 1,
                front=(i + 1 < n_layers),
            )
            residual, hidden = buf["res_out"], buf["out"]
            q, k, v = buf["q_out"], buf["k_out"], buf["v_out"]

        return LogitsProcessorOutput(
            next_token_logits=None,
            hidden_states=m.output_adapter(hidden),
        )


def _build(model, hf_config, ctx):
    return ErgoDraftRunner(model, ctx)


SPEC = MonoSpec(
    name="ergo_dspark_draft_hip",
    devices={
        "gfx950": DeviceLimits(
            widths=DRAFT_WIDTHS, tp_sizes=(DK.DRAFT_TP,), resident_blocks=DK.BLOCKS
        )
    },
    features=frozenset({Feature.SPECULATIVE_DECODING}),
    requires=Requirements(
        dtypes=frozenset({"bfloat16"}),
        attention_backends=frozenset({"triton"}),
        hf_config=DRAFT_HF_CONFIG,
    ),
    numerics=Numerics(
        kind=NumericsKind.TOLERANCE,
        bounds={"layer.out.cosine": 0.999},
    ),
    config_disable_reasons=_config_disable_reasons,
    model_disable_reasons=_model_disable_reasons,
    tokens_per_request=_tokens_per_request,
    build=_build,
    api_version=1,
)
