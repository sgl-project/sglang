# Copyright 2026 SGLang Team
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

"""Opt-in gfx1250 uTLX attention using AITER's cache and metadata lifecycle."""

import inspect
import logging

import torch
from triton.compiler.errors import CompilationError
from triton.runtime.errors import OutOfResources

from sglang.srt.environ import envs
from sglang.srt.layers.attention.aiter_backend import AiterAttnBackend
from sglang.srt.model_executor.forward_mode import ForwardMode

logger = logging.getLogger(__name__)

TLX_PAGE_SIZES = (16, 64, 128)
TLX_PHASES = ("decode", "prefill_window", "prefill_short", "prefill_long")
# AITER's full-attention prefill is faster on gfx1250 from about 1024 query tokens.
LONG_PREFILL_MIN_Q = 1024


class TlxAttnBackend(AiterAttnBackend):
    def __init__(self, model_runner, **kwargs):
        if torch.version.hip is None or not torch.cuda.get_device_properties(
            model_runner.device
        ).gcnArchName.startswith("gfx1250"):
            raise ValueError("The tlx attention backend requires AMD gfx1250")
        if model_runner.use_mla_backend:
            raise ValueError("The tlx attention backend supports MHA/GQA, not MLA")
        # The optional plugin is loaded only when this backend is requested.
        try:
            import utlx_plugin

            from sglang.kernels.ops.attention.tlx.paged import (
                _launch_config,
                layer_unsupported_reason,
                unified_attention,
                unsupported_reason,
            )
        except ImportError as error:
            raise ImportError(
                "The tlx attention backend needs the uTLX Triton plugin "
                "(utlx_plugin from triton-ext extensions/utlx, with tdm_async_load "
                "and workgroup_barrier)"
            ) from error

        required_ops = (
            "tdm_async_load",
            "tdm_async_wait",
            "workgroup_barrier",
            "local_reinterpret",
        )
        missing = [op for op in required_ops if not hasattr(utlx_plugin, op)]
        if missing:
            raise ImportError(
                f"The tlx attention backend needs uTLX operations {missing}"
            )

        self._tlx_attention = unified_attention
        self._tlx_parameters = frozenset(
            inspect.signature(unified_attention).parameters
        )
        self._tlx_unsupported_reason = unsupported_reason
        self._tlx_layer_unsupported_reason = layer_unsupported_reason
        self._tlx_launch_config = _launch_config
        self._tlx_phases = frozenset(
            phase.strip()
            for phase in envs.SGLANG_TLX_PHASES.get().split(",")
            if phase.strip()
        )
        unknown = sorted(self._tlx_phases - set(TLX_PHASES))
        if unknown:
            raise ValueError(
                f"SGLANG_TLX_PHASES has unknown phases {unknown}; choose from {TLX_PHASES}"
            )
        self._tlx_fallback_reasons = set()
        self._tlx_failed_configs = {}
        self._tlx_routed_phases = set()
        self._tlx_dispatched = set()
        super().__init__(model_runner, force_unified_attention=True, **kwargs)
        # Both would send every call to AITER; fail instead of running it silently.
        if self.page_size not in TLX_PAGE_SIZES:
            raise ValueError(
                f"The tlx attention backend needs --page-size in {TLX_PAGE_SIZES}, "
                f"got {self.page_size}"
            )
        if self.kv_cache_is_vectorized_5d:
            raise ValueError(
                "The tlx attention backend does not support the vectorized 5D "
                "AITER KV cache layout"
            )

    def _prefer_unified_attention_override(
        self,
        forward_mode: ForwardMode,
        max_seqlen_q: int,
        window_left: int,
        layer,
        sinks,
    ) -> bool:
        if self._phase(forward_mode, max_seqlen_q, window_left) not in self._tlx_phases:
            return False
        # Overriding skips AITER's Muse kernels, whose fallback would be AITER's
        # generic Triton kernel, so keep them for layers uTLX cannot run.
        reason = self._tlx_layer_unsupported_reason(
            head_dim=layer.qk_head_dim,
            v_head_dim=layer.v_head_dim,
            num_heads=layer.tp_q_head_num,
            num_kv_heads=layer.tp_k_head_num,
            softcap=layer.logit_cap,
            sinks=sinks,
        )
        if reason is None:
            return True
        self._warn_fallback(reason)
        return False

    def _run_unified_attention(
        self, *, forward_mode: ForwardMode, quantize_q_for_aiter: bool = False, **kwargs
    ):
        phase = self._phase(
            forward_mode, kwargs["max_seqlen_q"], kwargs["window_size"][0]
        )
        if phase not in self._tlx_phases:
            if phase not in self._tlx_routed_phases:
                logger.info("uTLX attention routes %s to AITER", phase)
                self._tlx_routed_phases.add(phase)
            return super()._run_unified_attention(
                forward_mode=forward_mode,
                quantize_q_for_aiter=quantize_q_for_aiter,
                **kwargs,
            )
        # AITER-only tuning arguments have no uTLX equivalent; keep AITER for them.
        # Equal query lengths are an optimization hint, with no effect on the mask.
        tlx_args = {
            key: value for key, value in kwargs.items() if key != "equal_seqlen_q"
        }
        extra = sorted(tlx_args.keys() - self._tlx_parameters)
        reason = (
            f"AITER-only arguments {extra}"
            if extra
            else self._tlx_unsupported_reason(**tlx_args)
        )
        if reason is None and self._tlx_failed_configs:
            reason = self._tlx_failed_configs.get(self._config_key(tlx_args))
        if reason is None:
            try:
                kernel = self._run_specialized_attention(forward_mode, phase, tlx_args)
                if kernel is None:
                    self._tlx_attention(**tlx_args)
                    kernel = "unified"
            except (CompilationError, OutOfResources) as error:
                # Raised before the attention output is complete; AITER rewrites it.
                config = self._config_key(tlx_args)
                reason = f"cannot build the uTLX kernel for {config}: {error}"
                self._tlx_failed_configs[config] = reason
            else:
                self._log_dispatch(forward_mode, kernel, tlx_args)
                return tlx_args["out"]
        self._warn_fallback(reason)
        return super()._run_unified_attention(
            forward_mode=forward_mode,
            quantize_q_for_aiter=quantize_q_for_aiter,
            **kwargs,
        )

    def _warn_fallback(self, reason: str):
        if reason not in self._tlx_fallback_reasons:
            logger.warning("uTLX attention falls back to AITER: %s", reason)
            self._tlx_fallback_reasons.add(reason)

    def _config_key(self, kwargs):
        # The kernel specializes on these, so a build failure repeats for the same key.
        q, k = kwargs["q"], kwargs["k"]
        block_m, block_n, splits, num_warps = self._tlx_launch_config(
            q,
            k,
            kwargs["seqused_k"].numel(),
            kwargs["max_seqlen_q"],
            kwargs["max_seqlen_k"],
            kwargs["window_size"][0],
        )
        return (
            f"block_m={block_m} block_n={block_n} splits={splits} "
            f"num_warps={num_warps} window={tuple(kwargs['window_size'])} "
            f"q={q.dtype}{tuple(q.shape[1:])} kv={k.dtype}{tuple(k.shape)}"
        )

    @staticmethod
    def _run_specialized_attention(forward_mode: ForwardMode, phase: str, args):
        if args["q"].dtype is not torch.bfloat16 or not args["causal"]:
            return None
        left, right = args["window_size"]
        if right != 0 and (left, right) != (-1, -1):
            return None
        window = left + 1
        common = dict(
            q=args["q"],
            k=args["k"],
            v=args["v"],
            out=args["out"],
            block_table=args["block_table"],
            max_seqlen_k=args["max_seqlen_k"],
            window=window,
            k_scale=args.get("k_descale"),
            v_scale=args.get("v_descale"),
        )
        if forward_mode.is_decode() or forward_mode.is_target_verify():
            from sglang.kernels.ops.attention.tlx import gfx1250_decode

            decode_args = dict(
                **common,
                seq_lens=args["seqused_k"],
                query_length=args["max_seqlen_q"],
            )
            if gfx1250_decode.unsupported_reason(**decode_args) is None:
                gfx1250_decode.paged_decode(
                    **decode_args, softmax_scale=args["softmax_scale"]
                )
                return "paged_decode"
        elif phase != "decode":
            from sglang.kernels.ops.attention.tlx import gfx1250_prefill

            if (
                gfx1250_prefill.unsupported_reason(
                    **common, softmax_scale=args["softmax_scale"]
                )
                is None
            ):
                gfx1250_prefill.paged_prefill(
                    **common,
                    cu_seqlens_q=args["cu_seqlens_q"],
                    seqused_k=args["seqused_k"],
                    max_seqlen_q=args["max_seqlen_q"],
                    softmax_scale=args["softmax_scale"],
                )
                return "paged_prefill"
        return None

    @staticmethod
    def _phase(forward_mode: ForwardMode, max_seqlen_q: int, window_left: int) -> str:
        if (
            forward_mode.is_decode_or_idle()
            or forward_mode.is_target_verify()
            or forward_mode.is_draft_extend_v2()
        ):
            return "decode"
        if window_left >= 0:
            return "prefill_window"
        return "prefill_long" if max_seqlen_q >= LONG_PREFILL_MIN_Q else "prefill_short"

    def _log_dispatch(self, forward_mode: ForwardMode, kernel: str, kwargs):
        # Host-side metadata only; under graph capture this runs once per captured shape.
        key = (
            kernel,
            forward_mode.name.lower(),
            tuple(kwargs["window_size"]),
            kwargs["q"].dtype,
            kwargs["k"].dtype,
            kwargs["q"].shape[1:],
            kwargs["k"].shape[1:],
        )
        if key not in self._tlx_dispatched:
            self._tlx_dispatched.add(key)
            logger.info(
                "uTLX attention: kernel=%s mode=%s window=%s q=%s%s kv=%s%s",
                key[0],
                key[1],
                key[2],
                key[3],
                tuple(key[5]),
                key[4],
                tuple(key[6]),
            )
