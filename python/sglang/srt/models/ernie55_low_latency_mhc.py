# Copyright 2026 Baidu ERNIE Team and The SGLang Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

from __future__ import annotations

import inspect
from contextlib import nullcontext

import torch
from sglang.srt.distributed.parallel_state import get_tp_group
from sglang.srt.layers.quantization.ernie55_low_latency_gemm import (
    Ernie5_5LowLatencyGemm,
)
from sglang.srt.model_executor.runner_utils.capture_mode import get_is_capture_mode
from sglang.srt.models.ernie55 import Ernie5_5MlaAttention, Ernie5_5Moe
from sglang.srt.runtime_context import get_parallel, get_platform
from sglang.srt.utils import print_info_once

_MHC_SUPPORTS_SWIZZLE: bool | None = None

# fused_all_reduce_mhc uses 16-CTA clusters and allows at most 4 tokens per
# cluster; on Blackwell 7 clusters are schedulable, so 28 tokens is the
# fused-allreduce ceiling (attention/MoE kernels themselves go up to 32).
_MHC_FUSED_ALLREDUCE_MAX_TOKENS = 28


def _mhc_supports_swizzle() -> bool:
    global _MHC_SUPPORTS_SWIZZLE
    if _MHC_SUPPORTS_SWIZZLE is None:
        from halops import fused_all_reduce_mhc

        _MHC_SUPPORTS_SWIZZLE = (
            "use_swizzle" in inspect.signature(fused_all_reduce_mhc).parameters
        )
    return _MHC_SUPPORTS_SWIZZLE


def _is_stock_mla(attn) -> bool:
    """True for the stock MLA class (which cannot defer its wo_b reduce).

    The low-latency MLA subclass accepts ``defer_all_reduce`` and returns
    ``AttnOutput``; a plain stock MLA keeps its full path and is driven through
    the unfused mHC branch in the chain.
    """
    if not isinstance(attn, Ernie5_5MlaAttention):
        return False
    from sglang.srt.models.ernie55_low_latency_attention import (
        Ernie5_5LowLatencyMlaAttention,
    )

    return not isinstance(attn, Ernie5_5LowLatencyMlaAttention)


class Ernie5_5LowLatencyMhcChain:
    _workspaces: dict = {}

    @staticmethod
    def supported() -> bool:
        par = get_parallel()
        attn_tp = getattr(par, "attn_tp_size", 1)
        tp = getattr(par, "tp_size", attn_tp)
        if attn_tp == tp > 1:
            return True
        if (
            getattr(par, "attn_dp_size", 1) == tp > 1
            and attn_tp == 1
            and get_platform().is_sm100
        ):
            from sglang.srt.layers.cp.cp_decode_attn_tp import (
                get_cp_decode_attn_tp_ctx,
            )

            if get_cp_decode_attn_tp_ctx().is_enabled:
                return True
        print_info_once(
            "ERNIE5.5 low-latency mHC chain: stock path "
            "(needs attn TP == TP > 1, or DP-slice decode attention TP)"
        )
        return False

    def __init__(self, layers, layer_ids, *, draft: bool = False):
        from halops import get_workspace_for_mhc

        self.layers = [layers[i] for i in layer_ids]
        self.layer_ids = list(layer_ids)
        hidden = self.layers[0].config.hidden_size
        if hidden not in self._workspaces:
            par = get_parallel()
            attn_tp = getattr(par, "attn_tp_size", None)
            tp = getattr(par, "tp_size", None)
            if attn_tp is not None and tp is not None and attn_tp == tp > 1:
                group = par.attn_tp_group
            elif attn_tp is None and hasattr(par, "attn_tp_group"):
                group = par.attn_tp_group
            else:
                # DP-slice view reduces attention partials over the full TP
                # group, which is the DP peer group (attn_dp_size == tp_size).
                group = get_tp_group()
            self._workspaces[hidden] = get_workspace_for_mhc(
                Ernie5_5LowLatencyGemm.max_tokens(),
                hidden,
                group.cpu_group.group_name,
                group.rank_in_group,
                group.world_size,
            )
        self.workspace = self._workspaces[hidden]
        self.draft = draft
        self._sinkhorn_stream = torch.cuda.Stream()

    def forward(
        self,
        positions,
        hidden_states,
        forward_batch,
        zero_allocator,
        captures=(),
        aux=None,
    ) -> torch.Tensor:
        x, residual, post, comb, moe_ar_deferred = (
            None,
            hidden_states,
            None,
            None,
            False,
        )
        for i, layer_id in enumerate(self.layer_ids):
            # A stock MLA layer drives the unfused chain branch and cannot
            # consume a deferred MoE partial; keep this layer's reduce inline.
            allow_defer_moe = (
                (i + 1 < len(self.layers))
                and (layer_id not in captures)
                and not _is_stock_mla(self.layers[i + 1].self_attn)
            )
            x, residual, post, comb, moe_ar_deferred = self._layer(
                i,
                positions,
                x,
                residual,
                post,
                comb,
                forward_batch,
                zero_allocator,
                moe_ar_deferred=moe_ar_deferred,
                allow_defer_moe=allow_defer_moe,
            )
            if layer_id in captures:
                from halops import mhc_post_hc_mean

                aux.append(mhc_post_hc_mean(x, residual, post.flatten(1), comb))
        return self.layers[-1]._hc_post(x, residual, post, comb)

    def _layer(
        self,
        i,
        positions,
        x,
        residual,
        post,
        comb,
        forward_batch,
        zero_allocator,
        *,
        moe_ar_deferred: bool = False,
        allow_defer_moe: bool = False,
    ):
        layer = self.layers[i]
        attn_hc, ffn_hc = self._hc_params(layer)
        stock_mla = _is_stock_mla(layer.self_attn)
        fused_max_tokens = min(
            Ernie5_5LowLatencyGemm.max_tokens(), _MHC_FUSED_ALLREDUCE_MAX_TOKENS
        )
        attn_fused = (
            (get_is_capture_mode() or not self.draft)
            and (1 <= residual.shape[0] <= fused_max_tokens)
            and not stock_mla
        )
        moe_fused = x is not None and attn_fused
        defer_attn = moe_fused and not self.draft
        defer_ffn = attn_fused and not self.draft
        attn_kwargs = {} if stock_mla else {"defer_all_reduce": attn_fused}
        if moe_fused:
            if isinstance(layer.self_attn, Ernie5_5MlaAttention):
                attn_projs = (layer.self_attn.fused_qkv_a_proj_with_mqa,)
            elif hasattr(layer.self_attn, "wqkv_a"):
                attn_projs = (layer.self_attn.wqkv_a,)
            elif hasattr(layer.self_attn, "wq_a") and hasattr(layer.self_attn, "wkv"):
                attn_projs = (layer.self_attn.wq_a, layer.self_attn.wkv)
            else:
                attn_projs = ()
            num_tokens = int(residual.shape[0])
            attn_swz = (
                get_is_capture_mode()
                and _mhc_supports_swizzle()
                and bool(attn_projs)
                and all(
                    Ernie5_5LowLatencyGemm.tc_swizzle_ready(num_tokens, proj)
                    or num_tokens > Ernie5_5LowLatencyGemm.HALOPS_LL_MAX_TOKENS
                    for proj in attn_projs
                )
            )
            mhc_kwargs = {
                "return_logits": defer_attn,
                "use_swizzle": attn_swz,
            }
            if moe_ar_deferred:
                mhc_kwargs["workspace"] = self.workspace
            residual, x, post, comb, quant = self._fused_mhc(
                layer,
                attn_hc,
                x,
                residual,
                post,
                comb,
                **mhc_kwargs,
            )
            if get_is_capture_mode():
                attn_kwargs["x_quant"] = quant
        else:
            if x is not None:
                residual = layer._hc_post(x, residual, post, comb)
            x, post, comb = layer._hc_pre(residual, *attn_hc)
        attn_ctx = getattr(layer.self_attn, "maybe_use_decode_attn_tp", None)
        with (attn_ctx(forward_batch) if attn_ctx is not None else nullcontext()):
            if isinstance(layer.self_attn, Ernie5_5MlaAttention):
                out = layer.self_attn(
                    positions, x, forward_batch, zero_allocator, **attn_kwargs
                )
            else:
                out = layer.self_attn(x, positions, forward_batch, **attn_kwargs)
        ffn_quant = None
        if attn_fused:
            num_tokens = int(residual.shape[0])
            ffn_swz = (
                _mhc_supports_swizzle()
                and isinstance(layer.mlp, Ernie5_5Moe)
                and num_tokens > Ernie5_5LowLatencyGemm.HALOPS_LL_MAX_TOKENS
            )
            residual, x, post, comb, ffn_quant = self._fused_mhc(
                layer,
                ffn_hc,
                out.partial,
                residual,
                post,
                comb,
                workspace=self.workspace,
                comb_is_logits=defer_attn,
                return_logits=defer_ffn,
                use_swizzle=ffn_swz,
            )
        else:
            residual = layer._hc_post(out, residual, post, comb)
            x, post, comb = layer._hc_pre(residual, *ffn_hc)
        done = None
        launch_sinkhorn = None
        if defer_ffn:
            from halops import mhc_sinkhorn

            logits = comb
            prefetch = ()
            if isinstance(layer.mlp, Ernie5_5Moe) and i + 1 < len(self.layers):
                fn, scale, base, norm = self._hc_params(self.layers[i + 1])[0]
                prefetch = (fn, scale, base, norm.weight, residual, post)
            comb = torch.empty_like(logits)

            def _launch_sinkhorn() -> None:
                nonlocal done
                main = torch.cuda.current_stream()
                side = self._sinkhorn_stream
                side.wait_stream(main)
                logits.record_stream(side)
                comb.record_stream(side)
                with torch.cuda.stream(side):
                    mhc_sinkhorn(
                        logits,
                        layer.config.hc_eps,
                        layer.config.hc_sinkhorn_iters,
                        out=comb,
                        prefetch=prefetch,
                    )
                    done = torch.cuda.Event()
                    done.record(side)

            launch_sinkhorn = _launch_sinkhorn
        next_moe_ar_deferred = False
        if (
            ffn_quant is not None
            and isinstance(layer.mlp, Ernie5_5Moe)
            and layer.mlp._low_latency_moe.should_run(x.shape[0])
        ):
            defer_moe = bool(
                allow_defer_moe
                and attn_fused
                and layer.mlp._low_latency_moe.can_defer_all_reduce(x.shape[0])
            )
            if launch_sinkhorn is not None and not defer_moe:
                launch_sinkhorn()
                launch_sinkhorn = None
            x = layer.mlp._low_latency_moe.run(
                x,
                x_quant=ffn_quant if ffn_swz else None,
                defer_all_reduce=defer_moe,
                after_gemm2_fn=launch_sinkhorn,
            )
            next_moe_ar_deferred = defer_moe
        else:
            if launch_sinkhorn is not None:
                launch_sinkhorn()
            x = layer._forward_ffn(x, forward_batch)
        if done is not None:
            torch.cuda.current_stream().wait_event(done)
        return x, residual, post, comb, next_moe_ar_deferred

    @staticmethod
    def _hc_params(layer) -> tuple:
        return (
            (
                layer.hc_attn_fn,
                layer.hc_attn_scale,
                layer.hc_attn_base,
                layer.input_layernorm,
            ),
            (
                layer.hc_ffn_fn,
                layer.hc_ffn_scale,
                layer.hc_ffn_base,
                layer.post_attention_layernorm,
            ),
        )

    @staticmethod
    def _fused_mhc(layer, hc, x, residual, post, comb, **kwargs):
        from halops import fused_all_reduce_mhc

        if not _mhc_supports_swizzle():
            kwargs.pop("use_swizzle", None)
        fn, scale, base, norm = hc
        config = layer.config
        residual, x, post, comb, q, sf = fused_all_reduce_mhc(
            x.reshape(-1, config.hidden_size),
            residual,
            post.reshape(-1, layer.hc_mult),
            comb,
            fn,
            scale,
            base,
            norm.weight,
            config.rms_norm_eps,
            config.hc_eps,
            config.hc_eps,
            config.hc_post_mult_value,
            config.hc_sinkhorn_iters,
            norm.variance_epsilon,
            **kwargs,
        )
        return residual, x, post, comb, (q, sf)
