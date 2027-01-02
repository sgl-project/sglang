# Copyright 2023-2026 SGLang Team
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
"""Immutable facts and enums for declarative MoE execution planning."""

from __future__ import annotations

import enum
import os
from importlib.util import find_spec
from typing import TYPE_CHECKING, Any, Optional

import msgspec

if TYPE_CHECKING:
    from sglang.srt.layers.moe.expert_executor import MoeExpertExecutorContext
    from sglang.srt.layers.moe.utils import MoeBackends


class MoeForwardPhase(str, enum.Enum):
    """Execution phase of a forward pass through an MoE layer."""

    DECODE = "decode"
    PREFILL = "prefill"
    VERIFY = "verify"


class WeightLayoutClass(str, enum.Enum):
    """Physical layout class of expert weight and scale tensors.

    Regimes share expert weights zero-copy only within the same layout class
    (or via an explicit ``ScaleSidecarKind`` edge); destructive in-place
    repacks cannot mix with canonical layouts.
    """

    CANONICAL_BF16 = "canonical_bf16"
    # [E, 2N, K] FP8 E4M3 + [E, ceil(2N/128), ceil(K/128)] FP32 scales.
    CANONICAL_FP8_B128_FP32 = "canonical_fp8_b128_fp32"
    # [E, 2N, K] FP8 E4M3 + per-tensor or per-channel FP32 scales (no 128x128 blocks).
    CANONICAL_FP8_PER_TENSOR = "canonical_fp8_per_tensor"
    # SM100+ DeepGEMM UE8M0 packed scales (needs scale sidecar to pair w/ Triton).
    DEEPGEMM_FP8_UE8M0 = "deepgemm_fp8_ue8m0"
    FLASHINFER_TRTLLM_SHUFFLED = "flashinfer_trtllm_shuffled"
    MARLIN_TILE = "marlin_tile"
    MEGA_MOE_SM90_INTERLEAVED = "mega_moe_sm90_interleaved"
    AITER_SHUFFLED = "aiter_shuffled"
    CANONICAL_MXFP4 = "canonical_mxfp4"
    CANONICAL_NVFP4 = "canonical_nvfp4"
    OTHER = "other"


class ScaleSidecarKind(str, enum.Enum):
    """Optional <1% VRAM scale-only sidecar retained alongside canonical weights."""

    NONE = "none"
    FP8_SWIZZLED_SCALES = "fp8_swizzled_scales"
    UE8M0_SCALES = "ue8m0_scales"


def _probe_nvls_multicast() -> bool:
    """Query CUDA device NVLS multicast support conservatively without allocation."""
    if os.environ.get("TORCH_SYMM_MEM_DISABLE_MULTICAST", "0") not in ("", "0"):
        return False
    try:
        import torch
        from torch._C._autograd import DeviceType
        from torch._C._distributed_c10d import _SymmetricMemory

        idx = int(torch.cuda.current_device())
        return bool(_SymmetricMemory.has_multicast_support(DeviceType.CUDA, idx))
    except Exception:
        return False


class MoePlatformFacts(msgspec.Struct, frozen=True, kw_only=True):
    """Hardware and kernel-library capabilities probed once per process."""

    device_type: str
    sm_version: Optional[int] = None
    num_sms: int = 0
    has_deep_ep: bool = False
    has_deep_gemm: bool = False
    has_flashinfer: bool = False
    has_aiter: bool = False
    has_symm_mem: bool = False
    has_nvls_multicast: bool = False
    deepgemm_uses_ue8m0: bool = False

    @classmethod
    def probe(cls) -> MoePlatformFacts:
        """Probe current device and optional MoE libraries without GPU allocation."""
        try:
            from sglang.srt.hardware_backend.mlx.runtime import use_mlx

            if use_mlx():
                return cls(device_type="mlx")
        except Exception:
            pass

        has_deep_ep = find_spec("deep_ep") is not None
        has_deep_gemm = find_spec("deep_gemm") is not None
        kwargs: dict[str, Any] = {
            "device_type": "cpu",
            "has_deep_ep": has_deep_ep,
            "has_deep_gemm": has_deep_gemm,
        }
        try:
            import torch

            from sglang.srt.utils.device import (
                get_device_core_count,
                get_device_sm,
                is_cuda,
                is_flashinfer_available,
                is_hip,
                is_npu,
                is_xpu,
            )

            if is_cuda():
                sm = get_device_sm()
                has_symm = bool(
                    hasattr(torch.distributed, "_symmetric_memory")
                    and sm is not None
                    and sm >= 90
                )
                ue8m0 = False
                if has_deep_gemm:
                    try:
                        from sglang.srt.layers.deep_gemm_wrapper import (
                            DEEPGEMM_SCALE_UE8M0,
                        )

                        ue8m0 = bool(DEEPGEMM_SCALE_UE8M0)
                    except Exception:
                        ue8m0 = sm is not None and sm >= 100
                try:
                    num_sms = int(get_device_core_count())
                except Exception:
                    num_sms = 0
                kwargs.update(
                    device_type="cuda",
                    sm_version=sm,
                    num_sms=num_sms,
                    has_flashinfer=bool(is_flashinfer_available()),
                    has_symm_mem=has_symm,
                    has_nvls_multicast=has_symm and _probe_nvls_multicast(),
                    deepgemm_uses_ue8m0=ue8m0,
                )
            elif is_hip():
                try:
                    from sglang.srt.utils.aiter import use_aiter

                    has_aiter = bool(use_aiter())
                except Exception:
                    has_aiter = find_spec("aiter") is not None
                try:
                    num_sms = int(get_device_core_count())
                except Exception:
                    num_sms = 0
                kwargs.update(device_type="hip", num_sms=num_sms, has_aiter=has_aiter)
            elif is_npu():
                kwargs["device_type"] = "npu"
            elif is_xpu():
                kwargs["device_type"] = "xpu"
        except Exception:
            kwargs["device_type"] = "cpu"
        return cls(**kwargs)


def _pos_int(val: Any) -> Optional[int]:
    return (
        val if isinstance(val, int) and not isinstance(val, bool) and val > 0 else None
    )


def _first_pos_int(obj: Any, names: tuple[str, ...]) -> Optional[int]:
    if obj is None:
        return None
    for name in names:
        raw = obj.get(name) if isinstance(obj, dict) else getattr(obj, name, None)
        if (val := _pos_int(raw)) is not None:
            return val
    return None


def _fp8_block_shape(cfg: Any) -> Optional[tuple[int, int]]:
    if cfg is None:
        return None
    qcfg = (
        cfg.get("quantization_config")
        if isinstance(cfg, dict)
        else getattr(cfg, "quantization_config", None)
    )
    if qcfg is None:
        return None
    blk = (
        qcfg.get("weight_block_size")
        if isinstance(qcfg, dict)
        else getattr(qcfg, "weight_block_size", None)
    )
    if (
        isinstance(blk, (list, tuple))
        and len(blk) == 2
        and all(_pos_int(x) for x in blk)
    ):
        return (blk[0], blk[1])
    return None


def _extract_quant(model_config: Any, hf_text: Any) -> Optional[str]:
    quant = getattr(model_config, "quantization", None)
    if isinstance(quant, str) and quant:
        return quant
    qcfg = getattr(hf_text, "quantization_config", None)
    method = (
        qcfg.get("quant_method")
        if isinstance(qcfg, dict)
        else getattr(qcfg, "quant_method", None)
    )
    return method if isinstance(method, str) and method else None


def _extract_dtype_name(model_config: Any) -> Optional[str]:
    dtype = getattr(model_config, "dtype", None)
    if dtype is None:
        return None
    s = str(dtype).lower()
    if s.startswith("torch."):
        s = s[len("torch.") :]
    return s or None


def _dtype_bytes(model_config: Any) -> int:
    dtype = getattr(model_config, "dtype", None)
    if dtype is None:
        return 2
    if (size := _pos_int(getattr(dtype, "itemsize", None))) is not None:
        return size
    s = str(dtype).lower()
    return 4 if "32" in s else (1 if "8" in s else 2)


def _published_num_redundant_experts() -> int:
    try:
        from sglang.srt.runtime_context import get_context, get_exec

        ctx = get_context()
        if ctx.is_config_namespace_published("exec"):
            val = getattr(get_exec().moe, "ep_num_redundant_experts", 0)
            if isinstance(val, int) and not isinstance(val, bool) and val > 0:
                return val
    except Exception:
        pass
    return 0


class MoeModelFacts(msgspec.Struct, frozen=True, kw_only=True):
    """Model-level MoE geometry and quantization facts for one model role."""

    architecture: Optional[str] = None
    num_experts: int
    top_k: int
    hidden_size: int
    moe_intermediate_size: int
    num_moe_layers: int = 1
    quantization: Optional[str] = None
    fp8_block_shape: Optional[tuple[int, int]] = None
    has_shared_experts: bool = False
    is_gated: bool = True
    activation: str = "silu"
    is_draft: bool = False
    num_redundant_experts: int = 0
    dtype_bytes: int = 2
    dtype: Optional[str] = None

    @classmethod
    def from_model_config(
        cls,
        model_config: Any,
        *,
        is_draft: bool = False,
        num_redundant_experts: Optional[int] = None,
    ) -> Optional[MoeModelFacts]:
        """Extract MoE facts from a ``ModelConfig`` or lightweight test stand-in.

        Returns ``None`` for dense models (no MoE experts or ``num_experts <= 1``).
        """
        if model_config is None:
            return None
        hf_cfg = getattr(model_config, "hf_config", None)
        hf_text = getattr(model_config, "hf_text_config", None) or hf_cfg
        if hf_text is None:
            return None

        num_experts = _first_pos_int(
            hf_text,
            ("n_routed_experts", "num_local_experts", "num_experts", "moe_num_experts"),
        )
        if num_experts is None or num_experts <= 1:
            return None

        hidden = _first_pos_int(hf_text, ("hidden_size", "d_model")) or _pos_int(
            getattr(model_config, "hidden_size", None)
        )
        inter = _first_pos_int(
            hf_text,
            (
                "moe_intermediate_size",
                "expert_intermediate_size",
                "ffn_dim",
                "intermediate_size",
            ),
        )
        if hidden is None or inter is None:
            return None

        top_k = (
            _first_pos_int(
                hf_text, ("num_experts_per_tok", "moe_top_k", "top_k", "router_top_k")
            )
            or 1
        )
        num_layers = _first_pos_int(hf_text, ("num_hidden_layers", "n_layer")) or 1
        first_dense = getattr(hf_text, "first_k_dense_replace", 0)
        num_moe_layers = (
            max(1, num_layers - max(0, first_dense))
            if isinstance(first_dense, int) and not isinstance(first_dense, bool)
            else num_layers
        )
        if (
            step := _pos_int(getattr(hf_text, "decoder_sparse_step", None))
        ) and step > 1:
            num_moe_layers = max(1, num_moe_layers // step)

        archs = getattr(hf_cfg, "architectures", None) or getattr(
            hf_text, "architectures", None
        )
        arch = archs[0] if isinstance(archs, (list, tuple)) and archs else None
        has_shared = (
            _first_pos_int(
                hf_text,
                (
                    "n_shared_experts",
                    "num_shared_experts",
                    "shared_expert_intermediate_size",
                    "moe_shared_expert_intermediate_size",
                ),
            )
            is not None
        )
        act = getattr(hf_text, "hidden_act", None) or getattr(
            hf_text, "activation", "silu"
        )

        resolved_redundant = (
            max(0, num_redundant_experts)
            if isinstance(num_redundant_experts, int)
            and not isinstance(num_redundant_experts, bool)
            else _published_num_redundant_experts()
        )

        return cls(
            architecture=arch,
            num_experts=num_experts,
            top_k=top_k,
            hidden_size=hidden,
            moe_intermediate_size=inter,
            num_moe_layers=num_moe_layers,
            quantization=_extract_quant(model_config, hf_text),
            fp8_block_shape=_fp8_block_shape(hf_text) or _fp8_block_shape(hf_cfg),
            has_shared_experts=has_shared,
            is_gated=bool(getattr(hf_text, "is_gated", True)),
            activation=str(act).lower() if act else "silu",
            is_draft=is_draft,
            num_redundant_experts=resolved_redundant,
            dtype_bytes=_dtype_bytes(model_config),
            dtype=_extract_dtype_name(model_config),
        )

    @classmethod
    def from_expert_executor_context(
        cls,
        ctx: MoeExpertExecutorContext,
        *,
        quantization: Optional[str] = None,
        fp8_block_shape: Optional[tuple[int, int]] = None,
        has_shared_experts: bool = False,
        is_gated: bool = True,
        is_draft: bool = False,
    ) -> MoeModelFacts:
        """Build ``MoeModelFacts`` from an external ``MoeExpertExecutorContext``."""
        quant = quantization
        if quant is None and ctx.quant_config is not None:
            get_name = getattr(ctx.quant_config, "get_name", None)
            if callable(get_name):
                quant = get_name()
        return cls(
            architecture=ctx.model_family,
            num_experts=ctx.num_experts,
            top_k=ctx.top_k,
            hidden_size=ctx.hidden_size,
            moe_intermediate_size=ctx.intermediate_size,
            quantization=quant,
            fp8_block_shape=fp8_block_shape,
            has_shared_experts=has_shared_experts,
            is_gated=is_gated,
            activation=ctx.activation,
            is_draft=is_draft,
            num_redundant_experts=ctx.num_redundant_experts,
        )


def _configured_a2a_capacity(a2a_backend: str) -> Optional[int]:
    try:
        from sglang.srt.environ import envs
    except Exception:
        return None
    env_var = {
        "deepep": envs.SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK,
        "deepep_v2": envs.SGLANG_DEEPEP_V2_NUM_MAX_DISPATCH_TOKENS_PER_RANK,
        "flashinfer_nvlink_one_sided": envs.SGLANG_FLASHINFER_NUM_MAX_DISPATCH_TOKENS_PER_RANK,
        "mori": envs.SGLANG_MORI_NUM_MAX_DISPATCH_TOKENS_PER_RANK,
        "pplx": envs.SGLANG_PPLX_NUM_MAX_DISPATCH_TOKENS_PER_RANK,
        "nixl": envs.SGLANG_NIXL_EP_NUM_MAX_DISPATCH_TOKENS_PER_RANK,
        "symm_ep": getattr(envs, "SGLANG_SYMM_EP_MAX_TOKENS_PER_RANK", None),
    }.get(a2a_backend)
    return None if env_var is None else env_var.get()


class MoeLaunch(msgspec.Struct, frozen=True, kw_only=True):
    """Launch and parallelism configuration consumed by the MoE planner."""

    runner_backend: str = "auto"
    a2a_backend: str = "none"
    tp_size: int = 1
    ep_size: int = 1
    moe_tp_size: int = 1
    dp_size: int = 1
    attn_dp_enabled: bool = False
    attn_dp_size: int = 1
    deterministic_inference: bool = False
    enable_tbo: bool = False
    enable_sbo: bool = False
    enable_cuda_graph: bool = True
    max_running_requests: Optional[int] = None
    chunked_prefill_size: Optional[int] = None
    cuda_graph_max_bs: Optional[int] = None
    prefill_cuda_graph_max_bs: Optional[int] = None
    max_prefill_tokens: Optional[int] = None
    paged_experts_enabled: bool = False
    enable_splitk_fp8: bool = True
    disaggregation_mode: str = "null"
    speculative_num_draft_tokens: int = 1
    configured_max_dispatch_tokens_per_rank: Optional[int] = None

    @classmethod
    def from_published(cls, *, moe_backends: Optional[MoeBackends] = None) -> MoeLaunch:
        """Read MoE launch facts from the published runtime context namespaces."""
        from sglang.srt.environ import envs
        from sglang.srt.model_executor.cuda_graph_config import (
            Backend as CudaGraphBackend,
        )
        from sglang.srt.runtime_context import (
            get_context,
            get_disagg,
            get_exec,
            get_parallel,
            get_schedule,
            get_spec,
        )

        ctx = get_context()
        kw: dict[str, Any] = {}
        if ctx.is_config_namespace_published("exec"):
            ex = get_exec()
            kw.update(
                runner_backend=ex.moe.moe_runner_backend or "auto",
                a2a_backend=ex.moe.moe_a2a_backend or "none",
                deterministic_inference=bool(
                    ex.deterministic.enable_deterministic_inference
                ),
                enable_tbo=bool(ex.overlap.enable_two_batch_overlap),
                enable_sbo=bool(ex.overlap.enable_single_batch_overlap),
                paged_experts_enabled=bool(ex.moe.enable_paged_experts),
            )
            cg = ex.graph.cuda_graph_config
            if cg is not None:
                kw["enable_cuda_graph"] = cg.decode.backend != CudaGraphBackend.DISABLED
                kw["cuda_graph_max_bs"] = (
                    max(cg.decode.bs) if cg.decode.bs else cg.decode.max_bs
                )
                if cg.prefill.backend != CudaGraphBackend.DISABLED:
                    kw["prefill_cuda_graph_max_bs"] = (
                        max(cg.prefill.bs) if cg.prefill.bs else cg.prefill.max_bs
                    )
            else:
                kw["enable_cuda_graph"] = not bool(ex.graph.disable_cuda_graph)
                kw["cuda_graph_max_bs"] = ex.graph.cuda_graph_max_bs_decode
                kw["prefill_cuda_graph_max_bs"] = ex.graph.cuda_graph_max_bs_prefill

        if moe_backends is not None:
            kw["runner_backend"] = moe_backends.runner_backend.value
            kw["a2a_backend"] = moe_backends.a2a_backend.value

        if ctx.is_config_namespace_published("parallel"):
            p = get_parallel()
            kw.update(
                tp_size=int(p.tp_size),
                ep_size=int(p.moe_ep_size),
                moe_tp_size=int(p.moe_tp_size),
                dp_size=int(p.dp_size),
                attn_dp_size=int(p.attn_dp_size),
                attn_dp_enabled=bool(p.attn_dp_enabled),
            )
        if ctx.is_config_namespace_published("schedule"):
            s = get_schedule()
            kw.update(
                max_running_requests=s.max_running_requests,
                chunked_prefill_size=s.chunked_prefill_size,
                max_prefill_tokens=s.max_prefill_tokens,
            )
        if ctx.is_config_namespace_published("disagg"):
            kw["disaggregation_mode"] = str(get_disagg().disaggregation_mode or "null")
        if ctx.is_config_namespace_published("spec"):
            spec = get_spec()
            if spec.speculative_algorithm and (
                dt := _pos_int(getattr(spec, "speculative_num_draft_tokens", None))
            ):
                kw["speculative_num_draft_tokens"] = dt

        splitk_env = getattr(envs, "SGLANG_ENABLE_TRITON_MOE_SPLITK_FP8", None)
        kw["enable_splitk_fp8"] = True if splitk_env is None else bool(splitk_env.get())
        kw["configured_max_dispatch_tokens_per_rank"] = _configured_a2a_capacity(
            kw.get("a2a_backend", "none")
        )
        return cls(**kw)
