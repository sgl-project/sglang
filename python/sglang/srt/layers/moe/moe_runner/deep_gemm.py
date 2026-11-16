from __future__ import annotations

import logging
from dataclasses import dataclass
from functools import lru_cache
from typing import TYPE_CHECKING, Any, List, Optional, Tuple

import einops
import torch
import triton
import triton.language as tl

from sglang.kernels.arch import current_arch
from sglang.kernels.ops.activation.silu_and_mul_clamp import silu_and_mul_clamp
from sglang.kernels.ops.moe.dsv4 import silu_and_mul_masked_post_quant
from sglang.kernels.ops.moe.triton_pad_expert_counts import pad_expert_counts
from sglang.kernels.ops.quantization.per_token_group_quant import per_token_group_quant

logger = logging.getLogger(__name__)

from sglang.srt.distributed.device_communicators.pynccl_allocator import (
    use_symmetric_memory,
)
from sglang.srt.environ import envs
from sglang.srt.layers import deep_gemm_wrapper
from sglang.srt.layers.dp_attention import is_allocation_symmetric
from sglang.srt.layers.moe.moe_runner import deep_gemm_sm120
from sglang.srt.layers.moe.moe_runner.base import (
    MoeQuantInfo,
    MoeRunnerConfig,
    MoeRunnerCore,
    RunnerInput,
    RunnerOutput,
    register_post_permute,
    register_pre_permute,
)
from sglang.srt.layers.moe.utils import MoeRunnerBackend, get_moe_a2a_backend
from sglang.srt.layers.offloader import get_offloader
from sglang.srt.runtime_context import (
    get_exec,
    get_flags,
    get_parallel,
)
from sglang.srt.utils import (
    ceil_div,
    dispose_tensor,
    get_bool_env_var,
    is_cuda,
    is_hip,
    is_musa,
    is_npu,
)
from sglang.srt.utils.device import is_sail

if TYPE_CHECKING:
    from sglang.srt.layers.moe.token_dispatcher.deepep import (
        DeepEPLLCombineInput,
        DeepEPLLDispatchOutput,
        DeepEPNormalCombineInput,
        DeepEPNormalDispatchOutput,
    )
    from sglang.srt.layers.moe.token_dispatcher.deepep_v2 import (
        DeepEPv2CombineInput,
        DeepEPv2DispatchOutput,
    )
    from sglang.srt.layers.moe.token_dispatcher.flashinfer import (
        FlashinferDispatchOutput,
    )
    from sglang.srt.layers.moe.token_dispatcher.standard import (
        StandardCombineInput,
        StandardDispatchOutput,
    )

_is_hip = is_hip()
_is_npu = is_npu()
_is_cuda = is_cuda()
_is_sail = is_sail()
_use_aiter = get_bool_env_var("SGLANG_USE_AITER") and _is_hip
_is_musa = is_musa()


if not (_is_npu or _is_hip) and _is_cuda:
    from sglang.kernels.ops.activation.activation import (
        silu_and_mul as _legacy_silu_and_mul,
    )
elif _is_musa:
    _silu_and_mul_musa = torch.nn.SwishGLU()
else:
    _legacy_silu_and_mul = None

# Add for nvtx profiling
SGLANG_PROFILE_NVTX = envs.SGLANG_PROFILE_NVTX.get()
SGLANG_PROFILE_NVTX_PRINT_TOPID = envs.SGLANG_PROFILE_NVTX_PRINT_TOPID.get()

if SGLANG_PROFILE_NVTX:
    try:
        from torch.cuda.nvtx import range_pop as th_nvtx_range_pop
        from torch.cuda.nvtx import range_push as th_nvtx_range_push

    except ImportError:
        SGLANG_PROFILE_NVTX = False


_masked_standard_layout_memory_budget_bytes: Optional[int] = None


@lru_cache(maxsize=1)
def _is_h20() -> bool:
    # H20 and H20-3e are the only SM90 parts with 78 SMs.
    arch = current_arch()
    return arch.is_sm(9, 0) and arch.num_sms == 78


# TODO(kaixih@nvidia): ideally we should merge this logic into
# `fill_gateup_input_triton_kernel` to directly generate e8m0 scale.
@torch.compile(disable=_is_hip or _is_npu)
def _cast_to_e8m0_with_rounding_up(x: torch.Tensor) -> torch.Tensor:
    temp = x.to(torch.float32).view(torch.int32)
    exp = torch.bitwise_right_shift(temp, 23)
    mant = torch.bitwise_and(temp, 0x7FFFFF)
    is_ru = torch.logical_and(
        torch.logical_and((mant > 0), (exp != 0xFE)),
        ~torch.logical_and((exp == 0), (mant <= 0x400000)),
    )
    exp = torch.where(is_ru, exp + 1, exp)
    new_x = exp.to(torch.uint8).view(torch.int)
    return new_x.transpose(1, 2).contiguous().transpose(1, 2)


def copy_list_to_gpu_no_ce(arr: List[int]):
    from sgl_kernel.elementwise import copy_to_gpu_no_ce

    tensor_cpu = torch.tensor(arr, dtype=torch.int32, device="cpu")
    tensor_gpu = torch.empty_like(tensor_cpu, device="cuda")
    copy_to_gpu_no_ce(tensor_cpu, tensor_gpu)
    return tensor_gpu


def set_masked_standard_layout_memory_budget(
    available_memory_bytes: int,
) -> int:
    """Cache the masked-layout share of free non-static device memory."""
    global _masked_standard_layout_memory_budget_bytes
    fraction = envs.SGLANG_DEEPGEMM_MASKED_MEMORY_BUDGET_FRACTION.get()
    if not 0.0 < fraction <= 1.0:
        raise ValueError(
            "SGLANG_DEEPGEMM_MASKED_MEMORY_BUDGET_FRACTION must be in (0, 1]"
        )
    _masked_standard_layout_memory_budget_bytes = int(available_memory_bytes * fraction)
    return _masked_standard_layout_memory_budget_bytes


def _estimate_masked_standard_layout_peak_bytes(
    runner_config: MoeRunnerConfig,
    quant_info: DeepGemmMoeQuantInfo,
    hidden_states: torch.Tensor,
) -> int:
    padded_m = (hidden_states.shape[0] // 256 + 1) * 256
    activation_dtype = (
        torch.bfloat16
        if quant_info.w13_weight.dtype == torch.bfloat16
        else torch.float8_e4m3fn
    )
    hidden_size = hidden_states.shape[1]
    gateup_size = quant_info.w13_weight.shape[1]
    gateup_row_bytes = gateup_size * torch.bfloat16.itemsize
    down_output_row_bytes = quant_info.w2_weight.shape[1] * torch.bfloat16.itemsize
    input_row_bytes = hidden_size * activation_dtype.itemsize
    down_input_row_bytes = gateup_size // 2 * activation_dtype.itemsize

    if activation_dtype == torch.bfloat16:
        input_scale_row_bytes = 0
        down_scale_row_bytes = 0
    else:
        block_k = quant_info.block_shape[1] if quant_info.block_shape else 128
        packed_scales = quant_info.use_mxfp8 or deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0
        scale_item_bytes = (
            torch.uint8.itemsize if packed_scales else torch.float32.itemsize
        )
        input_scale_row_bytes = ceil_div(hidden_size, block_k) * scale_item_bytes
        down_scale_row_bytes = ceil_div(gateup_size // 2, block_k) * scale_item_bytes

    # Graph capture skips dispose_tensor, so the runner input remains live
    # through activation and the down GEMM. Use the same bound during warmup
    # and capture to keep layout selection consistent.
    peak_row_bytes = (
        input_row_bytes
        + input_scale_row_bytes
        + down_input_row_bytes
        + down_scale_row_bytes
        + max(gateup_row_bytes, down_output_row_bytes)
    )
    return runner_config.num_local_experts * padded_m * peak_row_bytes


_masked_activation_fallback_logged = False


# Masked clamped/swizzled activation only exists as the DSV4 JIT kernel, which
# requires D // 8 >= E and group 128 (silu_and_mul_masked_post_quant.cuh:245).
def _masked_activation_unsupported_reason(
    runner_config: MoeRunnerConfig, quant_info: DeepGemmMoeQuantInfo
) -> Optional[str]:
    if runner_config.swiglu_limit is None and not get_moe_a2a_backend().is_megamoe():
        return None
    d = runner_config.intermediate_size_per_partition
    e = runner_config.num_local_experts
    if d is None or e is None:
        return None
    group_size = quant_info.block_shape[1] if quant_info.block_shape else 128
    if d // 8 < e:
        return f"D // 8 ({d // 8}) < num_local_experts ({e})"
    if group_size != 128:
        return (
            f"masked activation group_size {group_size}, DSV4 JIT kernel requires 128"
        )
    if d % (group_size * 4) != 0:
        return f"D ({d}) not divisible by 4 * group_size"
    return None


def _should_use_masked_standard_layout(
    runner_config: MoeRunnerConfig,
    quant_info: DeepGemmMoeQuantInfo,
    hidden_states: torch.Tensor,
) -> bool:
    # Preserve the Oakhaven WideEP escape hatch while adopting upstream's
    # memory-budget-based auto policy. CUDA graph capture remains masked.
    if (
        envs.SGLANG_OPT_DG_COMPACT_EAGER.get()
        and not get_flags().capture.disable_dispose_tensor
    ):
        return False

    reason = _masked_activation_unsupported_reason(runner_config, quant_info)
    if reason is not None:
        global _masked_activation_fallback_logged
        if not _masked_activation_fallback_logged:
            _masked_activation_fallback_logged = True
            logger.info(
                "DeepGEMM masked standard layout disabled: %s. "
                "Clamped/swizzled activations on this config must use the "
                "compact layout.",
                reason,
            )
        return False
    mode = envs.SGLANG_DEEPGEMM_STANDARD_LAYOUT.get().lower()
    if mode not in ("auto", "masked", "compact"):
        raise ValueError(
            "SGLANG_DEEPGEMM_STANDARD_LAYOUT must be one of: auto, masked, compact"
        )
    if mode != "auto":
        return mode == "masked"

    global _masked_standard_layout_memory_budget_bytes
    if _masked_standard_layout_memory_budget_bytes is None:
        # Serving sets an all-rank budget before capture. Direct eager callers
        # fall back to this rank's free memory without querying inside capture.
        # Import lazily to avoid a module-initialization cycle through
        # runner_utils -> DeepEP -> MoE -> this module.
        from sglang.srt.model_executor.runner_utils.capture_mode import (
            get_is_capture_mode,
        )

        if get_is_capture_mode():
            return False
        free_memory, _ = torch.cuda.mem_get_info(hidden_states.device)
        set_masked_standard_layout_memory_budget(free_memory)

    return (
        _estimate_masked_standard_layout_peak_bytes(
            runner_config, quant_info, hidden_states
        )
        <= _masked_standard_layout_memory_budget_bytes
    )


def _get_compact_all_tokens(
    num_assignments: int, num_experts: int, block_e: int = 128
) -> int:
    """Return the maximum padded rows over all routings of the assignments."""
    max_nonempty_experts = min(num_assignments, num_experts)
    return block_e * (
        max_nonempty_experts + (num_assignments - max_nonempty_experts) // block_e
    )


@dataclass
class DeepGemmRunnerInput(RunnerInput):
    hidden_states: torch.Tensor
    hidden_states_scale: torch.Tensor
    use_masked_gemm: bool
    masked_m: Optional[torch.Tensor] = None
    expected_m: Optional[int] = None
    m_indices: Optional[torch.Tensor] = None
    # Number of activation elements sharing one scale along K.
    # Records the actual input quantization group, independently of weight scales.
    activation_scale_block_size: Optional[int] = None

    @property
    def runner_backend(self) -> MoeRunnerBackend:
        return MoeRunnerBackend.DEEP_GEMM


@dataclass
class DeepGemmRunnerOutput(RunnerOutput):
    hidden_states: torch.Tensor

    @property
    def runner_backend(self) -> MoeRunnerBackend:
        return MoeRunnerBackend.DEEP_GEMM


@dataclass
class DeepGemmMoeQuantInfo(MoeQuantInfo):
    w13_weight: torch.Tensor
    w2_weight: torch.Tensor
    b13: Optional[torch.Tensor] = None
    b2: Optional[torch.Tensor] = None
    use_fp8: bool = False
    use_int8: bool = False
    use_mxfp4: bool = False
    use_int4_w4a16: bool = False
    # PPU MXFP4 W4A16: legacy VALU or direct MMA, selected by weight layout.  # codespell:ignore
    use_mxfp4_w4a16: bool = False
    # W4A8-Int8: packed INT4 weights (per-channel scale) + dynamic INT8
    # activations, computed as INT8 GEMM with in-kernel weight dequant.
    use_int4_w4a8: bool = False
    per_channel_quant: bool = False
    w13_scale: Optional[torch.Tensor] = None
    w2_scale: Optional[torch.Tensor] = None
    block_shape: Optional[List[int]] = None
    # w2's scale block when Fp8MoEMethod refines it apart from block_shape for a
    # TP shard that splits checkpoint blocks; requantized to per-row UE8M0.
    w2_block_shape: Optional[List[int]] = None
    # DSV4 mxfp4 layout flag; selects recipe_a=(1,128)/recipe_b=(1,32) downstream.
    is_fp4_experts: bool = False
    use_mxfp8: bool = False
    use_mxfp4_w4a8: bool = False
    w13_inv_scale: float = 1.0
    w2_inv_scale: float = 1.0

    def __post_init__(self):
        if self.use_mxfp8:
            assert self.block_shape == [
                1,
                32,
            ], f"MXFP8 requires block_shape [1, 32], got {self.block_shape}"
            assert deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0, (
                "MXFP8 requires DEEPGEMM_SCALE_UE8M0=True"
            )

    def scale_recipes(
        self,
        *,
        activation_block_size: Optional[int],
        hidden_size: int,
        activation_scale_width: int,
        down: bool = False,
    ) -> tuple[Optional[tuple[int, int]], Optional[tuple[int, int]]]:
        """Return DeepGEMM A/B scale recipes from explicit layout metadata."""
        if self.use_mxfp8:
            assert self.block_shape is not None
            weight_recipe = (self.block_shape[0], self.block_shape[1])
            activation_block_size = activation_block_size or self.block_shape[1]
            assert ceil_div(hidden_size, activation_block_size * 4) == (
                activation_scale_width
            ), (
                "MXFP8 activation scale mismatch: "
                f"block_size={activation_block_size}, K={hidden_size}, "
                f"scale_width={activation_scale_width}, expected "
                f"{ceil_div(hidden_size, activation_block_size * 4)}"
            )
            return (self.block_shape[0], activation_block_size), weight_recipe
        if self.is_fp4_experts:
            return (1, 128), (1, 32)
        if down and self.w2_block_shape is not None:
            gran_k = self.w2_block_shape[1]
            return (1, activation_block_size or gran_k), (1, gran_k)
        return None, None


class DeepGemmRunnerCore(MoeRunnerCore):
    def __init__(self, config: MoeRunnerConfig):
        super().__init__(config)
        if config.silu_mul_keep_fp32 and (
            config.activation != "silu"
            or not config.is_gated
            or config.gemm1_alpha is not None
        ):
            raise ValueError(
                "silu_mul_keep_fp32 requires gated SiLU without gemm1_alpha"
            )
        # SiTU (Kimi K3) is applied outside the GEMMs in python, so it only
        # needs the masked-gemm activation site to branch (see _run_masked_gemm).
        assert self.config.activation in ("silu", "situ")
        assert self.config.is_gated
        self.swiglu_limit = self.config.swiglu_limit
        # Match the public Triton limit-only SwiGLU contract: clamp AFTER SiLU.
        # swiglu_limit is a separate pre-SiLU contract used by DSV4.
        self.silu_clamp = None
        if (
            config.activation == "silu"
            and config.gemm1_alpha is None
            and config.gemm1_clamp_limit is not None
        ):
            from sglang.kernels.ops.activation.silu_clamp_and_mul import (
                SiluClampAndMulOp,
            )

            if config.swiglu_limit is not None or config.gate_up_interleaved:
                raise ValueError(
                    "Post-SiLU clamp requires split gate/up and no pre-SiLU limit"
                )
            self.silu_clamp = SiluClampAndMulOp(limit=config.gemm1_clamp_limit)
        # SM120's contiguous GEMM only consumes standard-layout activations, so
        # it opts out of swizzle regardless of the a2a backend.
        self.use_swizzle = (
            get_moe_a2a_backend().is_megamoe() and deep_gemm_sm120.use_swizzle()
        )

        if self.config.gemm1_alpha is not None and self.config.activation != "situ":
            # oai-swiglu (MiniMax-M3 / gpt-oss). Validated once here so every
            # runner branch below can assume the activation is well formed
            # instead of silently degrading to plain silu_and_mul.
            # SiTU (Kimi-K3) also sets gemm1_alpha/gemm1_clamp_limit (reused as
            # situ_beta/situ_linear_beta) and validates them in its own runner
            # branches, so it is excluded from this oai-swiglu-only check.
            assert self.config.gemm1_clamp_limit is not None, (
                "gemm1_alpha requires gemm1_clamp_limit"
            )
            assert self.swiglu_limit is None, (
                "swiglu_limit (DeepSeek V4) and gemm1_alpha (oai-swiglu) are "
                "mutually exclusive"
            )
            assert not self.use_swizzle, "swizzle is not supported with gemm1_alpha"

    def run(
        self,
        runner_input: DeepGemmRunnerInput,
        quant_info: DeepGemmMoeQuantInfo,
        running_state: dict,
        hooks: Optional[Any] = None,
    ) -> DeepGemmRunnerOutput:
        weight_dtype = quant_info.w13_weight.dtype
        if self.config.silu_mul_keep_fp32 and weight_dtype != torch.float8_e4m3fn:
            raise ValueError("silu_mul_keep_fp32 requires FP8 expert weights")
        if self.silu_clamp is not None:
            if weight_dtype == torch.bfloat16:
                raise ValueError("BF16 post-SiLU clamp must use the Triton MoE runner")
            if (
                weight_dtype != torch.float8_e4m3fn
                or not quant_info.use_fp8
                or quant_info.per_channel_quant
            ):
                raise ValueError(
                    "DeepGEMM post-SiLU clamp requires block-wise FP8 experts; "
                    "use another MoE runner for this quantization layout"
                )
        alignment = (
            running_state.get("contiguous_layout_alignment")
            if not runner_input.use_masked_gemm
            else None
        )
        with deep_gemm_wrapper.contiguous_layout_alignment_scope(alignment):
            if SGLANG_PROFILE_NVTX:
                topkid_pushed = False
                w1 = quant_info.w13_weight
                hidden_states = runner_input.hidden_states
                M = hidden_states.shape[0]
                E = w1.shape[0]
                H = w1.shape[2]
                In = w1.shape[1]
                topk = self.config.top_k

                if torch.cuda.is_current_stream_capturing():
                    th_nvtx_range_push(f"D_MoE,M_{M}_E_{E}_H_{H}_In_{In}_topk_{topk}")
                else:
                    th_nvtx_range_push(f"P_MoE,M_{M}_E_{E}_H_{H}_In_{In}_topk_{topk}")

                if (
                    SGLANG_PROFILE_NVTX_PRINT_TOPID
                    and not torch.cuda.is_current_stream_capturing()
                ):
                    num_recv_tokens_per_expert = (
                        runner_input.masked_m
                        if runner_input.use_masked_gemm
                        else torch.bincount(
                            runner_input.m_indices[runner_input.m_indices >= 0],
                            minlength=self.config.num_local_experts,
                        )
                    )
                    token_counts_list = (
                        num_recv_tokens_per_expert.flatten().cpu().tolist()
                    )
                    num_activated_experts = (
                        (num_recv_tokens_per_expert > 0).sum().item()
                    )

                    nvtx_tag = (
                        f"MoE,"
                        f"M_{M}_E_{E}_H_{H}_In_{In}_"
                        f"topk_{topk}_"
                        f"topkids{token_counts_list}_"
                        f"unique_{num_activated_experts}"
                    )
                    th_nvtx_range_push(nvtx_tag)
                    topkid_pushed = True

            if not runner_input.use_masked_gemm:
                if weight_dtype == torch.bfloat16:
                    hidden_states = self._run_bf16_contiguous_gemm(
                        runner_input, quant_info, running_state
                    )
                elif quant_info.use_fp8:
                    if not quant_info.per_channel_quant:
                        hidden_states = self._run_contiguous_gemm(
                            runner_input, quant_info, running_state
                        )
                    else:
                        hidden_states = self._run_fp8_channel_contiguous_gemm(
                            runner_input, quant_info, running_state
                        )
                elif quant_info.use_int8:
                    hidden_states = self._run_int8_contiguous_gemm(
                        runner_input, quant_info, running_state
                    )
                elif quant_info.use_int4_w4a8:
                    hidden_states = self._run_int8_int4_nopad_gemm(
                        runner_input, quant_info, running_state
                    )
                elif quant_info.use_mxfp4_w4a8:
                    hidden_states = self._run_w4a8_contiguous_gemm(
                        runner_input, quant_info, running_state
                    )
                elif quant_info.use_mxfp4:
                    hidden_states = self._run_fp4_contiguous_gemm(
                        runner_input, quant_info, running_state
                    )
                elif quant_info.use_int4_w4a16 or (
                    _is_sail and quant_info.use_mxfp4_w4a16
                ):
                    hidden_states = self._run_int4_contiguous_gemm(
                        runner_input, quant_info, running_state
                    )
                else:
                    raise NotImplementedError
            else:
                if weight_dtype == torch.bfloat16:
                    hidden_states = self._run_masked_bf16_gemm(
                        runner_input, quant_info, running_state
                    )
                elif quant_info.use_fp8:
                    if not quant_info.per_channel_quant:
                        hidden_states = self._run_masked_gemm(
                            runner_input, quant_info, running_state
                        )
                    else:
                        hidden_states = self._run_masked_fp8_channel_gemm(
                            runner_input, quant_info, running_state
                        )
                elif quant_info.use_int8:
                    hidden_states = self._run_masked_int8_gemm(
                        runner_input, quant_info, running_state
                    )
                elif quant_info.use_int4_w4a8:
                    hidden_states = self._run_masked_int8_int4_gemm(
                        runner_input, quant_info, running_state
                    )
                elif quant_info.use_mxfp4_w4a8:
                    hidden_states = self._run_w4a8_masked_gemm(
                        runner_input, quant_info, running_state
                    )
                elif quant_info.use_mxfp4:
                    hidden_states = self._run_masked_fp4_gemm(
                        runner_input, quant_info, running_state
                    )
                elif quant_info.use_int4_w4a16 or (
                    _is_sail and quant_info.use_mxfp4_w4a16
                ):
                    hidden_states = self._run_masked_int4_gemm(
                        runner_input, quant_info, running_state
                    )
                else:
                    raise NotImplementedError

            if SGLANG_PROFILE_NVTX:
                if topkid_pushed:
                    th_nvtx_range_pop()
                th_nvtx_range_pop()

        return DeepGemmRunnerOutput(hidden_states=hidden_states)

    def _run_w4a8_contiguous_gemm(
        self,
        runner_input: DeepGemmRunnerInput,
        quant_info: DeepGemmMoeQuantInfo,
        running_state: dict,
    ) -> torch.Tensor:
        import deep_gemm

        hidden_states = runner_input.hidden_states
        all_tokens = running_state["all_tokens"]
        n = quant_info.w13_weight.size(1)
        k = hidden_states.size(1)
        gateup_output = torch.empty(
            (all_tokens, n), device=hidden_states.device, dtype=torch.bfloat16
        )
        hidden_states_scale = runner_input.hidden_states_scale
        assert hidden_states.dtype == torch.float8_e4m3fn, "W4A8 requires FP8 dispatch"
        assert (
            hidden_states_scale is not None
            and hidden_states_scale.dtype == torch.float32
        )
        assert hidden_states_scale.shape == (*hidden_states.shape[:-1], 1), (
            "W4A8 requires per-token scales"
        )
        deep_gemm_wrapper.grouped_gemm_nt_f8f4bf16_nopad(
            (hidden_states, hidden_states_scale),
            (quant_info.w13_weight, quant_info.w13_scale),
            gateup_output,
            runner_input.m_indices,
            running_state.get("m_rows"),
            inv_scale=quant_info.w13_inv_scale,
        )
        if self.config.activation == "situ":
            down_input, down_scale = deep_gemm.activation_and_mul(
                deep_gemm.ActivationMode.SITU,
                deep_gemm.QuantMode.FP8_CHANNEL,
                gateup_output,
                beta=(
                    self.config.gemm1_alpha
                    if self.config.gemm1_alpha is not None
                    else 4.0
                ),
                linear_beta=self.config.gemm1_clamp_limit,
            )
        else:
            down_input, down_scale = deep_gemm.activation_and_mul(
                deep_gemm.ActivationMode.SILU,
                deep_gemm.QuantMode.FP8_CHANNEL,
                gateup_output,
                swiglu_limit=self.swiglu_limit,
            )
        down_k_pad = quant_info.w2_weight.shape[-1] * 2 - down_input.shape[-1]
        if down_k_pad:
            down_input = torch.nn.functional.pad(down_input, (0, down_k_pad))
        down_output = torch.empty(
            (all_tokens, k), device=hidden_states.device, dtype=torch.bfloat16
        )
        deep_gemm_wrapper.grouped_gemm_nt_f8f4bf16_nopad(
            (down_input, down_scale),
            (quant_info.w2_weight, quant_info.w2_scale),
            down_output,
            runner_input.m_indices,
            running_state.get("m_rows"),
            inv_scale=quant_info.w2_inv_scale,
        )
        return down_output

    def _run_w4a8_masked_gemm(
        self,
        runner_input: DeepGemmRunnerInput,
        quant_info: DeepGemmMoeQuantInfo,
        running_state: dict,
    ) -> torch.Tensor:
        import deep_gemm

        hidden_states = runner_input.hidden_states
        e, t, k = hidden_states.shape
        n = quant_info.w13_weight.size(1)
        gateup_output = torch.empty(
            (e, t, n), device=hidden_states.device, dtype=torch.bfloat16
        )
        hidden_states_scale = runner_input.hidden_states_scale
        assert hidden_states.dtype == torch.float8_e4m3fn, "W4A8 requires FP8 dispatch"
        assert (
            hidden_states_scale is not None
            and hidden_states_scale.dtype == torch.float32
        )
        assert hidden_states_scale.shape == (*hidden_states.shape[:-1], 1), (
            "W4A8 requires per-token scales"
        )
        deep_gemm_wrapper.grouped_gemm_nt_f8f4bf16_masked(
            (hidden_states, hidden_states_scale.contiguous()),
            (quant_info.w13_weight, quant_info.w13_scale),
            gateup_output,
            runner_input.masked_m,
            runner_input.expected_m,
            inv_scale=quant_info.w13_inv_scale,
        )
        if self.config.activation == "situ":
            down_input, down_scale = deep_gemm.activation_and_mul_masked(
                deep_gemm.ActivationMode.SITU,
                deep_gemm.QuantMode.FP8_CHANNEL,
                gateup_output,
                runner_input.masked_m,
                beta=(
                    self.config.gemm1_alpha
                    if self.config.gemm1_alpha is not None
                    else 4.0
                ),
                linear_beta=self.config.gemm1_clamp_limit,
                expected_m=runner_input.expected_m,
            )
        else:
            down_input, down_scale = deep_gemm.activation_and_mul_masked(
                deep_gemm.ActivationMode.SILU,
                deep_gemm.QuantMode.FP8_CHANNEL,
                gateup_output,
                runner_input.masked_m,
                expected_m=runner_input.expected_m,
                swiglu_limit=self.swiglu_limit,
            )
        down_k_pad = quant_info.w2_weight.shape[-1] * 2 - down_input.shape[-1]
        if down_k_pad:
            down_input = torch.nn.functional.pad(down_input, (0, down_k_pad))
        down_output = torch.empty(
            (e, t, k), device=hidden_states.device, dtype=torch.bfloat16
        )
        deep_gemm_wrapper.grouped_gemm_nt_f8f4bf16_masked(
            (down_input, down_scale),
            (quant_info.w2_weight, quant_info.w2_scale),
            down_output,
            runner_input.masked_m,
            runner_input.expected_m,
            inv_scale=quant_info.w2_inv_scale,
        )
        return down_output

    def _run_contiguous_gemm(
        self,
        runner_input: DeepGemmRunnerInput,
        quant_info: DeepGemmMoeQuantInfo,
        running_state: dict,
    ) -> torch.Tensor:
        from sglang.kernels.ops.activation.silu_and_mul_clamp import (
            silu_and_mul_contig_post_quant,
        )
        from sglang.kernels.ops.moe.ep_moe_kernels import tma_align_input_scale
        from sglang.kernels.ops.quantization.fp8_kernel import (
            create_per_token_group_quant_fp8_output_scale,
            sglang_per_token_group_quant_fp8,
        )

        hidden_states = runner_input.hidden_states
        hidden_states_scale = runner_input.hidden_states_scale
        all_tokens = running_state["all_tokens"]
        hidden_states_device = running_state["hidden_states_device"]
        hidden_states_dtype = running_state["hidden_states_dtype"]
        hidden_states_shape = running_state["hidden_states_shape"]
        m_indices = runner_input.m_indices
        trace_deepep_v2_contig = (
            envs.SGLANG_DEEPEP_V2_TRACE_CONTIG.get()
            and running_state.get("deepep_v2_expanded", False)
        )
        m_rows = running_state.get("m_rows")

        if all_tokens <= 0:
            return hidden_states.bfloat16()

        N = quant_info.w13_weight.size(1)
        K = hidden_states_shape[1]
        scale_block_size = quant_info.block_shape[1] if quant_info.use_mxfp8 else 128
        if quant_info.w2_block_shape is not None:
            scale_block_size = quant_info.w2_block_shape[1]

        if all_tokens == 0:
            if trace_deepep_v2_contig:
                logger.warning("DeepEP v2 expanded contig runner empty return")
            dispose_tensor(hidden_states)
            dispose_tensor(hidden_states_scale)
            return torch.empty(
                (0, K), device=hidden_states_device, dtype=torch.bfloat16
            )

        recipe_a, recipe_b = quant_info.scale_recipes(
            activation_block_size=runner_input.activation_scale_block_size,
            hidden_size=K,
            activation_scale_width=hidden_states_scale.shape[-1],
        )

        w13_weight_fp8 = (
            quant_info.w13_weight,
            quant_info.w13_scale,
        )
        w2_weight_fp8 = (quant_info.w2_weight, quant_info.w2_scale)

        gateup_output = torch.empty(
            (all_tokens, N),
            device=hidden_states_device,
            dtype=torch.bfloat16,
        )
        if deep_gemm_wrapper.DEEPGEMM_NEED_TMA_ALIGNED_SCALES:
            hidden_states_scale = tma_align_input_scale(hidden_states_scale)

        if not _is_sail:
            deep_gemm_wrapper.grouped_gemm_nt_f8f8bf16_contig(
                (hidden_states, hidden_states_scale),
                w13_weight_fp8,
                gateup_output,
                m_indices,
                recipe_a=recipe_a,
                recipe_b=recipe_b,
            )
        else:
            deep_gemm_wrapper.grouped_gemm_nt_f8f8bf16_nopad(
                (hidden_states, hidden_states_scale),
                w13_weight_fp8,
                gateup_output,
                m_indices,
                m_rows,
            )
        if trace_deepep_v2_contig:
            torch.cuda.synchronize()
            logger.warning("DeepEP v2 expanded contig gateup GEMM returned")

        dispose_tensor(hidden_states)
        dispose_tensor(hidden_states_scale)

        if self.config.activation == "situ":
            situ_beta = self.config.gemm1_alpha
            situ_linear_beta = self.config.gemm1_clamp_limit
            assert situ_beta is not None and situ_linear_beta is not None
            if deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0:
                # Fused SiTU + per-group fp8 quant over the compacted rows,
                # then the proven round-up e8m0 cast (mn-major packed layout).
                rows = gateup_output.shape[0]
                half_n = N // 2
                kg = half_n // scale_block_size
                down_input_fp8 = torch.empty(
                    (rows, half_n),
                    device=gateup_output.device,
                    dtype=torch.float8_e4m3fn,
                )
                s = torch.empty(
                    (rows, kg), device=gateup_output.device, dtype=torch.float32
                )
                _situ_mul_quant_contig_kernel[(rows,)](
                    gateup_output,
                    down_input_fp8,
                    s,
                    half_n,
                    kg,
                    situ_beta,
                    situ_linear_beta,
                    GROUP=scale_block_size,
                    KG_POW2=triton.next_power_of_2(kg),
                    num_warps=8,
                )
                del gateup_output
                down_input_scale = _cast_to_e8m0_with_rounding_up(
                    s.unsqueeze(0)
                ).squeeze(0)
            else:
                from sglang.kernels.ops.quantization.fp8_kernel import (
                    sglang_per_token_group_quant_fp8,
                )

                gate = gateup_output[:, : N // 2].float()
                up = gateup_output[:, N // 2 :].float()
                gate = situ_beta * torch.tanh(gate / situ_beta) * torch.sigmoid(gate)
                up = situ_linear_beta * torch.tanh(up / situ_linear_beta)
                down_input = (gate * up).to(torch.bfloat16)
                del gateup_output

                down_input_fp8, down_input_scale = sglang_per_token_group_quant_fp8(
                    down_input,
                    scale_block_size,
                    column_major_scales=False,
                    scale_tma_aligned=False,
                    scale_ue8m0=False,
                )
                del down_input
        elif self.config.gemm1_alpha is not None and self.config.activation != "situ":
            # oai-swiglu: see _apply_oai_swiglu for why the kernels below cannot
            # be used. This is the DeepEP-normal (prefill) path, so getting it
            # wrong poisons the prompt representation and the KV cache.
            down_input = _apply_oai_swiglu(
                gateup_output,
                gemm1_alpha=self.config.gemm1_alpha,
                gemm1_clamp_limit=self.config.gemm1_clamp_limit,
                gate_up_interleaved=self.config.gate_up_interleaved,
            )
            del gateup_output

            down_input_fp8, down_input_scale = sglang_per_token_group_quant_fp8(
                down_input,
                scale_block_size,
                column_major_scales=deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0,
                scale_tma_aligned=deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0,
                scale_ue8m0=deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0,
            )
            del down_input
        elif self.silu_clamp is not None:
            down_input = self.silu_clamp(gateup_output.view(-1, N))
            del gateup_output
            down_input_fp8, down_input_scale = per_token_group_quant(
                down_input,
                group_size=scale_block_size,
                scale_ue8m0=deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0,
                column_major_scales=deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0,
            )
            del down_input
        elif self.use_swizzle or self.config.silu_mul_keep_fp32:
            swiglu_limit_arg: Optional[float] = self.swiglu_limit
            use_contig_swizzle = self.use_swizzle and not running_state.get(
                "deepep_v2_disable_contig_swizzle", False
            )

            down_input_fp8 = torch.empty(
                (all_tokens, N // 2),
                device=gateup_output.device,
                dtype=torch.float8_e4m3fn,
            )
            down_input_scale = create_per_token_group_quant_fp8_output_scale(
                x_shape=(all_tokens, N // 2),
                device=gateup_output.device,
                group_size=scale_block_size,
                column_major_scales=deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0,
                scale_tma_aligned=deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0,
                scale_ue8m0=deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0,
            )
            silu_and_mul_contig_post_quant(
                input=gateup_output,
                output=down_input_fp8,
                output_scale=down_input_scale,
                quant_group_size=scale_block_size,
                scale_ue8m0=deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0,
                transposed=deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0,
                swiglu_limit=swiglu_limit_arg,
                swizzle=use_contig_swizzle,
            )
            del gateup_output
        else:
            from sglang.kernels.ops.quantization.fp8_kernel import (
                sglang_per_token_group_quant_fp8,
            )

            if self.swiglu_limit is not None:
                gateup_output = _apply_swiglu_limit(
                    gateup_output, swiglu_limit=self.swiglu_limit
                )

            if not _is_musa:
                down_input = torch.empty(
                    (all_tokens, N // 2),
                    device=gateup_output.device,
                    dtype=torch.bfloat16,
                )
                if self.swiglu_limit is not None:
                    # Fuse the SwiGLU limit with the activation. The quantizing
                    # sibling only supports a group size of 128.
                    silu_and_mul_clamp(
                        gateup_output.view(-1, N), down_input, self.swiglu_limit
                    )
                else:
                    _legacy_silu_and_mul(gateup_output.view(-1, N), down_input)
            else:
                if self.swiglu_limit is not None:
                    gateup_output = _apply_swiglu_limit(
                        gateup_output, swiglu_limit=self.swiglu_limit
                    )
                down_input = _silu_and_mul_musa(gateup_output.view(-1, N))
            del gateup_output

            down_input_fp8, down_input_scale = sglang_per_token_group_quant_fp8(
                down_input,
                scale_block_size,
                column_major_scales=deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0,
                scale_tma_aligned=deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0,
                scale_ue8m0=deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0,
            )
            del down_input
        if trace_deepep_v2_contig:
            torch.cuda.synchronize()
            logger.warning("DeepEP v2 expanded contig activation returned")

        deepep_v2_expanded = running_state.get("deepep_v2_expanded", False)
        # Folding the row weight into down_input_scale needs a non-power-of-two
        # scale; ue8m0 is a power of two, so it weights down_output before combine.
        # no_combine asks for raw rows, so the fold must not pre-apply the weight.
        fuse_weight_into_scale = (
            deepep_v2_expanded
            and not self.config.no_combine
            and not deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0
            and running_state.get("topk_weights") is not None
        )
        if fuse_weight_into_scale:
            from sglang.kernels.ops.moe.ep_moe_kernels import scale_expanded_rows_

            scale_expanded_rows_(down_input_scale, running_state["topk_weights"])
            running_state["deepep_v2_weight_prefused"] = True

        # Allocate the MoE output in the NCCL symmetric memory pool when symmetric
        # allocation is required, so the downstream all-reduce takes the low-latency
        # symmetric path. Only this final output enters the pool; intermediate
        # buffers stay on the default allocator to bound pool occupancy.
        with use_symmetric_memory(
            get_parallel().tp_group, disabled=not is_allocation_symmetric()
        ):
            down_output = torch.empty(
                (all_tokens, K),
                device=hidden_states_device,
                dtype=torch.bfloat16,
            )
        if deep_gemm_wrapper.DEEPGEMM_NEED_TMA_ALIGNED_SCALES:
            down_input_scale = tma_align_input_scale(down_input_scale)

        # The down activation is quantized here, independently of dispatch.
        if not _is_sail:
            recipe_a_down, recipe_b_down = quant_info.scale_recipes(
                activation_block_size=scale_block_size,
                hidden_size=down_input_fp8.shape[-1],
                activation_scale_width=down_input_scale.shape[-1],
                down=True,
            )
            deep_gemm_wrapper.grouped_gemm_nt_f8f8bf16_contig(
                (down_input_fp8, down_input_scale),
                w2_weight_fp8,
                down_output,
                m_indices,
                recipe_a=recipe_a_down,
                recipe_b=recipe_b_down,
            )
        else:
            deep_gemm_wrapper.grouped_gemm_nt_f8f8bf16_nopad(
                (down_input_fp8, down_input_scale),
                w2_weight_fp8,
                down_output,
                m_indices,
                m_rows,
            )
        if trace_deepep_v2_contig:
            torch.cuda.synchronize()
            logger.warning("DeepEP v2 expanded contig down GEMM returned")

        return down_output

    def _run_bf16_contiguous_gemm(
        self,
        runner_input: DeepGemmRunnerInput,
        quant_info: DeepGemmMoeQuantInfo,
        running_state: dict,
    ) -> torch.Tensor:
        hidden_states = runner_input.hidden_states
        all_tokens = running_state["all_tokens"]
        hidden_states_device = running_state["hidden_states_device"]
        hidden_states_shape = running_state["hidden_states_shape"]
        m_indices = runner_input.m_indices
        m_rows = running_state.get("m_rows")

        if all_tokens <= 0:
            return hidden_states.bfloat16()

        N = quant_info.w13_weight.size(1)
        K = hidden_states_shape[1]

        w13_weight = quant_info.w13_weight
        w2_weight = quant_info.w2_weight

        # GroupGemm-1: (M, K) (E, N, K) -> (M, N)
        gateup_output = torch.empty(
            (all_tokens, N),
            device=hidden_states_device,
            dtype=torch.bfloat16,
        )

        if not _is_sail:
            deep_gemm_wrapper.grouped_gemm_nt_bf16_contig(
                hidden_states,
                w13_weight,
                gateup_output,
                m_indices,
            )
        else:
            deep_gemm_wrapper.grouped_gemm_nt_bf16_nopad(
                hidden_states,
                w13_weight,
                gateup_output,
                m_indices,
                m_rows,
            )

        dispose_tensor(hidden_states)

        # Act: (M, N) -> (M, N/2)
        if self.config.gemm1_alpha is not None and self.config.activation != "situ":
            down_input = _apply_oai_swiglu(
                gateup_output,
                gemm1_alpha=self.config.gemm1_alpha,
                gemm1_clamp_limit=self.config.gemm1_clamp_limit,
                gate_up_interleaved=self.config.gate_up_interleaved,
            )
        else:
            if self.swiglu_limit is not None:
                gateup_output = _apply_swiglu_limit(
                    gateup_output, swiglu_limit=self.swiglu_limit
                )

            if not _is_musa:
                down_input = torch.empty(
                    (
                        all_tokens,
                        N // 2,
                    ),
                    device=gateup_output.device,
                    dtype=torch.bfloat16,
                )
                _legacy_silu_and_mul(gateup_output.view(-1, N), down_input)
            else:
                down_input = _silu_and_mul_musa(gateup_output.view(-1, N))
        del gateup_output

        # GroupGemm-2: (M, N/2) (E, K, N/2) -> (M, K)
        with use_symmetric_memory(
            get_parallel().tp_group, disabled=not is_allocation_symmetric()
        ):
            down_output = torch.empty(
                (all_tokens, K),
                device=hidden_states_device,
                dtype=torch.bfloat16,
            )
        if not _is_sail:
            deep_gemm_wrapper.grouped_gemm_nt_bf16_contig(
                down_input,
                w2_weight,
                down_output,
                m_indices,
            )
        else:
            deep_gemm_wrapper.grouped_gemm_nt_bf16_nopad(
                down_input,
                w2_weight,
                down_output,
                m_indices,
                m_rows,
            )

        return down_output

    def _run_fp8_channel_contiguous_gemm(
        self,
        runner_input: DeepGemmRunnerInput,
        quant_info: DeepGemmMoeQuantInfo,
        running_state: dict,
    ) -> torch.Tensor:
        from sglang.kernels.ops.quantization.fp8_kernel import (
            sglang_per_token_quant_fp8,
        )

        hidden_states = runner_input.hidden_states
        hidden_states_scale = runner_input.hidden_states_scale
        all_tokens = running_state["all_tokens"]
        hidden_states_device = running_state["hidden_states_device"]
        hidden_states_shape = running_state["hidden_states_shape"]
        m_indices = runner_input.m_indices
        m_rows = running_state.get("m_rows")

        if all_tokens <= 0:
            return hidden_states.bfloat16()

        N = quant_info.w13_weight.size(1)
        K = hidden_states_shape[1]

        w13_weight_quant = (
            quant_info.w13_weight,
            quant_info.w13_scale,
        )
        w2_weight_quant = (quant_info.w2_weight, quant_info.w2_scale)

        gateup_output = torch.empty(
            (all_tokens, N),
            device=hidden_states_device,
            dtype=torch.bfloat16,
        )
        deep_gemm_wrapper.grouped_gemm_nt_i8i8bf16_nopad(
            (hidden_states, hidden_states_scale),
            w13_weight_quant,
            gateup_output,
            m_indices,
            m_rows,
        )

        dispose_tensor(hidden_states)
        dispose_tensor(hidden_states_scale)

        if (
            _is_sail
            and not self.config.gate_up_interleaved
            and self.config.activation != "situ"
        ):
            # PPU: fused activation + per-token fp8 quant via the JIT kernel,
            # covering plain silu, the DeepSeek-V4 clamp, and oai-swiglu
            # (MiniMax-M3), each matching its bf16 eager reference below.
            # SiTU (which reuses gemm1_alpha as situ_beta), and the gpt-oss
            # interleaved layout fall through to the eager path.
            from sglang.kernels.ops.activation.silu_mul_quant import (
                silu_and_mul_post_per_token_quant_fp8,
            )

            down_input_int8, down_input_scale = silu_and_mul_post_per_token_quant_fp8(
                gateup_output,
                swiglu_limit=self.swiglu_limit,
                gemm1_alpha=self.config.gemm1_alpha,
                gemm1_clamp_limit=self.config.gemm1_clamp_limit,
            )
            del gateup_output
        else:
            if self.config.gemm1_alpha is not None and self.config.activation != "situ":
                down_input = _apply_oai_swiglu(
                    gateup_output,
                    gemm1_alpha=self.config.gemm1_alpha,
                    gemm1_clamp_limit=self.config.gemm1_clamp_limit,
                    gate_up_interleaved=self.config.gate_up_interleaved,
                )
            else:
                if self.swiglu_limit is not None:
                    gateup_output = _apply_swiglu_limit(
                        gateup_output, swiglu_limit=self.swiglu_limit
                    )

                down_input = torch.empty(
                    (
                        all_tokens,
                        N // 2,
                    ),
                    device=gateup_output.device,
                    dtype=torch.bfloat16,
                )
                _legacy_silu_and_mul(gateup_output.view(-1, N), down_input)
            del gateup_output

            down_input_int8, down_input_scale = sglang_per_token_quant_fp8(down_input)
            del down_input

        down_output = torch.empty(
            (all_tokens, K),
            device=hidden_states_device,
            dtype=torch.bfloat16,
        )

        deep_gemm_wrapper.grouped_gemm_nt_i8i8bf16_nopad(
            (down_input_int8, down_input_scale),
            w2_weight_quant,
            down_output,
            m_indices,
            m_rows,
        )

        return down_output

    def _run_int8_contiguous_gemm(
        self,
        runner_input: DeepGemmRunnerInput,
        quant_info: DeepGemmMoeQuantInfo,
        running_state: dict,
    ) -> torch.Tensor:
        from sglang.kernels.ops.quantization.int8_kernel import per_token_quant_int8

        hidden_states = runner_input.hidden_states
        hidden_states_scale = runner_input.hidden_states_scale
        all_tokens = running_state["all_tokens"]
        hidden_states_device = running_state["hidden_states_device"]
        hidden_states_shape = running_state["hidden_states_shape"]
        m_indices = runner_input.m_indices
        m_rows = running_state.get("m_rows")

        if all_tokens <= 0:
            return hidden_states.bfloat16()

        N = quant_info.w13_weight.size(1)
        K = hidden_states_shape[1]

        w13_weight_quant = (
            quant_info.w13_weight,
            quant_info.w13_scale,
        )
        w2_weight_quant = (quant_info.w2_weight, quant_info.w2_scale)

        gateup_output = torch.empty(
            (all_tokens, N),
            device=hidden_states_device,
            dtype=torch.bfloat16,
        )
        deep_gemm_wrapper.grouped_gemm_nt_i8i8bf16_nopad(
            (hidden_states, hidden_states_scale),
            w13_weight_quant,
            gateup_output,
            m_indices,
            m_rows,
        )

        dispose_tensor(hidden_states)
        dispose_tensor(hidden_states_scale)

        if self.config.gemm1_alpha is not None and self.config.activation != "situ":
            down_input = _apply_oai_swiglu(
                gateup_output,
                gemm1_alpha=self.config.gemm1_alpha,
                gemm1_clamp_limit=self.config.gemm1_clamp_limit,
                gate_up_interleaved=self.config.gate_up_interleaved,
            )
        else:
            if self.swiglu_limit is not None:
                gateup_output = _apply_swiglu_limit(
                    gateup_output, swiglu_limit=self.swiglu_limit
                )

            down_input = torch.empty(
                (
                    all_tokens,
                    N // 2,
                ),
                device=gateup_output.device,
                dtype=torch.bfloat16,
            )
            _legacy_silu_and_mul(gateup_output.view(-1, N), down_input)
        del gateup_output

        down_input_int8, down_input_scale = per_token_quant_int8(down_input)
        del down_input

        down_output = torch.empty(
            (all_tokens, K),
            device=hidden_states_device,
            dtype=torch.bfloat16,
        )

        deep_gemm_wrapper.grouped_gemm_nt_i8i8bf16_nopad(
            (down_input_int8, down_input_scale),
            w2_weight_quant,
            down_output,
            m_indices,
            m_rows,
        )

        return down_output

    def _run_int8_int4_nopad_gemm(
        self,
        runner_input: DeepGemmRunnerInput,
        quant_info: DeepGemmMoeQuantInfo,
        running_state: dict,
    ) -> torch.Tensor:
        """W4A8-Int8 variant of _run_int8_contiguous_gemm: int8 activations x
        packed int4 weights -> bf16 output (weights dequantized to int8 in-kernel)."""
        from sglang.kernels.ops.quantization.int8_kernel import per_token_quant_int8

        hidden_states = runner_input.hidden_states
        assert hidden_states.dtype == torch.int8, (
            f"W4A8-Int8 nopad kernel requires INT8 activations from the dispatcher, "
            f"got {hidden_states.dtype}. Check --deepep-dispatcher-output-dtype and "
            f"SGLANG_DEEPEP_BF16_DISPATCH overrides."
        )
        hidden_states_scale = runner_input.hidden_states_scale
        all_tokens = running_state["all_tokens"]
        hidden_states_device = running_state["hidden_states_device"]
        hidden_states_shape = running_state["hidden_states_shape"]
        m_indices = runner_input.m_indices
        m_rows = running_state.get("m_rows")

        if all_tokens <= 0:
            return hidden_states.bfloat16()

        N = quant_info.w13_weight.size(1)
        K = hidden_states_shape[1]

        w13_weight_quant = (
            quant_info.w13_weight,
            quant_info.w13_scale,
        )
        w2_weight_quant = (quant_info.w2_weight, quant_info.w2_scale)

        gateup_output = torch.empty(
            (all_tokens, N),
            device=hidden_states_device,
            dtype=torch.bfloat16,
        )
        deep_gemm_wrapper.grouped_gemm_nt_i8i4bf16_nopad(
            (hidden_states, hidden_states_scale),
            w13_weight_quant,
            gateup_output,
            m_indices,
            m_rows,
        )

        dispose_tensor(hidden_states)
        dispose_tensor(hidden_states_scale)

        if self.config.gemm1_alpha is not None and self.config.activation != "situ":
            # oai-swiglu (MiniMax-M3 / gpt-oss). SiTU (Kimi-K3) also sets
            # gemm1_alpha (reused as situ_beta), so it is excluded here and
            # served by the situ branch in the else arm below.
            down_input = _apply_oai_swiglu(
                gateup_output,
                gemm1_alpha=self.config.gemm1_alpha,
                gemm1_clamp_limit=self.config.gemm1_clamp_limit,
                gate_up_interleaved=self.config.gate_up_interleaved,
            )
        else:
            if self.swiglu_limit is not None:
                gateup_output = _apply_swiglu_limit(
                    gateup_output, swiglu_limit=self.swiglu_limit
                )

            down_input = torch.empty(
                (
                    all_tokens,
                    N // 2,
                ),
                device=gateup_output.device,
                dtype=torch.bfloat16,
            )
            if self.config.activation == "situ":
                self._apply_situ_and_mul(gateup_output.view(-1, N), down_input)
            else:
                _legacy_silu_and_mul(gateup_output.view(-1, N), down_input)
        del gateup_output

        down_input_int8, down_input_scale = per_token_quant_int8(down_input)
        del down_input

        down_output = torch.empty(
            (all_tokens, K),
            device=hidden_states_device,
            dtype=torch.bfloat16,
        )

        deep_gemm_wrapper.grouped_gemm_nt_i8i4bf16_nopad(
            (down_input_int8, down_input_scale),
            w2_weight_quant,
            down_output,
            m_indices,
            m_rows,
        )

        return down_output

    def _run_fp4_contiguous_gemm(
        self,
        runner_input: DeepGemmRunnerInput,
        quant_info: DeepGemmMoeQuantInfo,
        running_state: dict,
    ) -> torch.Tensor:
        from deep_gemm import preprocess_mxfp4_scales

        from sglang.kernels.ops.activation.silu_mul_quant import (
            silu_and_mul_post_quant_mxfp4,
        )
        from sglang.srt.layers.quantization.ppu_mxfp4_utils import downcast_to_mxfp4

        hidden_states = runner_input.hidden_states
        hidden_states_scale = runner_input.hidden_states_scale
        all_tokens = running_state["all_tokens"]
        hidden_states_device = running_state["hidden_states_device"]
        hidden_states_dtype = running_state["hidden_states_dtype"]
        hidden_states_shape = running_state["hidden_states_shape"]
        m_indices = runner_input.m_indices
        m_rows = running_state.get("m_rows")

        if all_tokens <= 0:
            return torch.zeros(
                (0, 2 * hidden_states.size(1)),
                dtype=torch.bfloat16,
                device=hidden_states.device,
            )

        N = quant_info.w13_weight.size(1)
        K = hidden_states_shape[1]

        w13_weight_quant = (
            quant_info.w13_weight,
            quant_info.w13_scale,
        )
        w2_weight_quant = (quant_info.w2_weight, quant_info.w2_scale)
        b13 = quant_info.b13
        b2 = quant_info.b2

        gateup_output = torch.empty(
            (all_tokens, N),
            device=hidden_states_device,
            dtype=torch.bfloat16,
        )
        # [WA] before deepep normal mode support uint16_t column major scale
        hidden_states_scale = preprocess_mxfp4_scales(hidden_states_scale)
        deep_gemm_wrapper.grouped_gemm_nt_f4f4bf16_nopad(
            (hidden_states, hidden_states_scale),
            w13_weight_quant,
            b13,
            gateup_output,
            m_indices,
            m_rows,
        )

        dispose_tensor(hidden_states)
        dispose_tensor(hidden_states_scale)

        if _is_sail and self.config.activation == "situ":
            down_input_fp4 = torch.empty(
                (all_tokens, N // 4),
                device=gateup_output.device,
                dtype=torch.uint8,
            )
            down_input_scale = torch.empty(
                (N // 128, all_tokens),
                device=gateup_output.device,
                dtype=torch.uint16,
            )
            self._apply_situ_and_mul(
                gateup_output,
                down_input_fp4,
                down_input_scale=down_input_scale,
            )
            down_input_scale = down_input_scale.t()
        elif self.config.gemm1_alpha is not None and self.config.activation != "situ":
            # gpt-oss: the fused silu+mul+mxfp4 kernel has no alpha/clamp-limit
            # variant, so run the activation separately and then quantize.
            # downcast_to_mxfp4 emits the same preprocessed scale layout (uint16
            # packed, transposed-contiguous) as the fused kernel, which is what
            # grouped_gemm_nt_f4f4bf16_nopad expects.
            down_input = _apply_oai_swiglu(
                gateup_output,
                gemm1_alpha=self.config.gemm1_alpha,
                gemm1_clamp_limit=self.config.gemm1_clamp_limit,
                gate_up_interleaved=self.config.gate_up_interleaved,
            )

            down_input_fp4, down_input_scale = downcast_to_mxfp4(down_input, axis=1)
            del down_input
        elif _is_sail:
            down_input_fp4, down_input_scale = silu_and_mul_post_quant_mxfp4(
                gateup_output, swiglu_limit=self.swiglu_limit
            )
        else:
            from sglang.srt.layers.quantization.ppu_mxfp4_utils import downcast_to_mxfp4

            if self.swiglu_limit is not None:
                gateup_output = _apply_swiglu_limit(
                    gateup_output, swiglu_limit=self.swiglu_limit
                )
            down_input = gateup_output.new_empty((all_tokens, N // 2))
            _legacy_silu_and_mul(gateup_output.view(-1, N), down_input)
            down_input_fp4, down_input_scale = downcast_to_mxfp4(down_input, axis=1)
        del gateup_output

        down_output = torch.empty(
            (all_tokens, K * 2),
            device=hidden_states_device,
            dtype=torch.bfloat16,
        )
        deep_gemm_wrapper.grouped_gemm_nt_f4f4bf16_nopad(
            (down_input_fp4, down_input_scale),
            w2_weight_quant,
            b2,
            down_output,
            m_indices,
            m_rows,
        )

        return down_output

    def _apply_situ_and_mul(
        self,
        gateup_output: torch.Tensor,
        down_input: torch.Tensor,
        masked_m: Optional[torch.Tensor] = None,
        down_input_scale: Optional[torch.Tensor] = None,
        expected_m: Optional[int] = None,
    ) -> None:
        from sglang.kernels.ops.activation import situ_and_mul, situ_and_mul_masked

        beta = self.config.gemm1_alpha if self.config.gemm1_alpha is not None else 4.0
        linear_beta = self.config.gemm1_clamp_limit
        if down_input_scale is not None:
            from sglang.kernels.ops.activation import (
                situ_and_mul_masked_post_quant_mxfp4,
                situ_and_mul_post_quant_mxfp4,
            )

            if masked_m is None:
                situ_and_mul_post_quant_mxfp4(
                    gateup_output,
                    down_input,
                    down_input_scale,
                    beta,
                    linear_beta,
                )
            else:
                situ_and_mul_masked_post_quant_mxfp4(
                    gateup_output,
                    down_input,
                    down_input_scale,
                    masked_m,
                    beta,
                    linear_beta,
                    self.config.top_k,
                    expected_m,
                )
            return

        if masked_m is None:
            situ_and_mul(gateup_output, down_input, beta, linear_beta)
        else:
            situ_and_mul_masked(
                gateup_output,
                down_input,
                masked_m,
                beta,
                linear_beta,
                self.config.top_k,
                expected_m,
            )

    def _run_int4_contiguous_gemm(
        self,
        runner_input: DeepGemmRunnerInput,
        quant_info: DeepGemmMoeQuantInfo,
        running_state: dict,
    ) -> torch.Tensor:
        hidden_states = runner_input.hidden_states
        all_tokens = running_state["all_tokens"]
        hidden_states_device = running_state["hidden_states_device"]
        hidden_states_shape = running_state["hidden_states_shape"]
        m_indices = runner_input.m_indices
        m_rows = running_state.get("m_rows")

        if all_tokens <= 0:
            return hidden_states.bfloat16()

        use_ppu_w4a16_mma = (
            _is_sail
            and quant_info.use_mxfp4_w4a16
            and quant_info.w13_weight.dtype == torch.uint8
        )
        N = quant_info.w2_weight.size(1) * 32
        if use_ppu_w4a16_mma:
            N = quant_info.w13_weight.size(1)
        K = hidden_states_shape[1]

        w13_weight_quant = (quant_info.w13_weight, quant_info.w13_scale)
        w2_weight_quant = (quant_info.w2_weight, quant_info.w2_scale)

        gateup_output = torch.empty(
            (all_tokens, N),
            device=hidden_states_device,
            dtype=torch.bfloat16,
        )
        deep_gemm_wrapper.grouped_gemm_nt_bf16i4bf16_nopad(
            hidden_states,
            w13_weight_quant,
            gateup_output,
            m_indices,
            m_rows,
        )

        dispose_tensor(hidden_states)

        if self.config.gemm1_alpha is not None and self.config.activation != "situ":
            # oai-swiglu (MiniMax-M3 / gpt-oss). SiTU (Kimi-K3) also sets
            # gemm1_alpha (reused as situ_beta), so it is excluded here and
            # served by the situ branch in the else arm below.
            down_input = _apply_oai_swiglu(
                gateup_output,
                gemm1_alpha=self.config.gemm1_alpha,
                gemm1_clamp_limit=self.config.gemm1_clamp_limit,
                gate_up_interleaved=self.config.gate_up_interleaved,
            )
        else:
            if self.swiglu_limit is not None:
                gateup_output = _apply_swiglu_limit(
                    gateup_output, swiglu_limit=self.swiglu_limit
                )

            down_input = torch.empty(
                (all_tokens, N // 2),
                device=gateup_output.device,
                dtype=torch.bfloat16,
            )
            if self.config.activation == "situ":
                self._apply_situ_and_mul(gateup_output.view(-1, N), down_input)
            else:
                _legacy_silu_and_mul(gateup_output.view(-1, N), down_input)
        del gateup_output

        down_output = torch.empty(
            (all_tokens, K),
            device=hidden_states_device,
            dtype=torch.bfloat16,
        )
        deep_gemm_wrapper.grouped_gemm_nt_bf16i4bf16_nopad(
            down_input,
            w2_weight_quant,
            down_output,
            m_indices,
            m_rows,
        )

        return down_output

    def _run_masked_gemm(
        self,
        runner_input: DeepGemmRunnerInput,
        quant_info: DeepGemmMoeQuantInfo,
        running_state: dict,
    ) -> torch.Tensor:
        from sglang.srt.layers import deep_gemm_wrapper

        hidden_states = runner_input.hidden_states
        hidden_states_scale = runner_input.hidden_states_scale
        masked_m = runner_input.masked_m
        expected_m = runner_input.expected_m

        w13_weight = quant_info.w13_weight
        w2_weight = quant_info.w2_weight
        w13_scale = quant_info.w13_scale
        w2_scale = quant_info.w2_scale

        hidden_states_device = running_state["hidden_states_device"]
        trace_deepep_v2_masked = envs.SGLANG_DEEPEP_V2_TRACE_MASKED.get()
        if trace_deepep_v2_masked:
            logger.warning(
                "DeepEP v2 masked runner enter: hidden=%s hidden_stride=%s "
                "scale=%s scale_stride=%s masked_m=%s expected_m=%s",
                tuple(hidden_states.shape),
                hidden_states.stride(),
                (
                    None
                    if hidden_states_scale is None
                    else tuple(hidden_states_scale.shape)
                ),
                None if hidden_states_scale is None else hidden_states_scale.stride(),
                masked_m.detach().cpu().tolist(),
                expected_m,
            )

        use_mxfp8 = quant_info.use_mxfp8
        scale_block_size = quant_info.block_shape[1] if quant_info.block_shape else 128
        if quant_info.w2_block_shape is not None:
            scale_block_size = quant_info.w2_block_shape[1]

        recipe_a, recipe_b = quant_info.scale_recipes(
            activation_block_size=runner_input.activation_scale_block_size,
            hidden_size=hidden_states.shape[-1],
            activation_scale_width=hidden_states_scale.shape[-1],
        )

        # GroupGemm-0
        if deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0:
            if hidden_states_scale.dtype != torch.int:
                b, s_mn, s_k = hidden_states_scale.shape
                assert s_mn % 4 == 0 and s_k % 4 == 0, (
                    f"scales must be aligned to 4, but got ({b}, {s_mn}, {s_k})"
                )
                hidden_states_scale = _cast_to_e8m0_with_rounding_up(
                    hidden_states_scale
                )
        elif deep_gemm_wrapper.DEEPGEMM_NEED_TMA_ALIGNED_SCALES:
            hidden_states_scale = deep_gemm_wrapper.get_mn_major_tma_aligned_tensor(
                hidden_states_scale
            )

        num_groups, m, k = hidden_states.shape
        n = w13_weight.size(1)
        try:
            gateup_output = torch.empty(
                (num_groups, m, n), device=hidden_states_device, dtype=torch.bfloat16
            )
        except torch.OutOfMemoryError:
            logger.error(
                "Masked grouped-GEMM workspace allocation failed "
                "(num_groups=%d m=%d n=%d). If this happens under saturated "
                "dp-attention prefill, try SGLANG_OPT_DG_MASKED_M_CAP=1.",
                num_groups,
                m,
                n,
            )
            raise
        deep_gemm_wrapper.grouped_gemm_nt_f8f8bf16_masked(
            (hidden_states, hidden_states_scale),
            (w13_weight, w13_scale),
            gateup_output,
            masked_m,
            expected_m,
            recipe_a=recipe_a,
            recipe_b=recipe_b,
        )
        if trace_deepep_v2_masked:
            torch.cuda.synchronize()
            logger.warning("DeepEP v2 masked runner gateup GEMM returned")
        dispose_tensor(hidden_states)
        dispose_tensor(hidden_states_scale)

        swiglu_limit_arg: Optional[float] = None
        if self.swiglu_limit is not None:
            swiglu_limit_arg = self.swiglu_limit

        # Round the product to BF16 before quantizing it with the current GEMM recipe.
        if self.silu_clamp is not None:
            activation = self.silu_clamp(
                gateup_output.view(-1, gateup_output.shape[-1])
            )
            activation = activation.view(*gateup_output.shape[:-1], -1)
            down_input, down_input_scale = per_token_group_quant(
                activation,
                group_size=scale_block_size,
                scale_ue8m0=deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0,
                masked_m=masked_m,
                column_major_scales=True,
            )
            del activation
        elif self.config.activation == "situ":
            scale_block_size = 128
            down_input, down_input_scale = _varlen_deep_gemm_situ_mul_quant(
                gateup_output,
                masked_m,
                group_size=scale_block_size,
                topk=self.config.top_k,
                beta=self.config.gemm1_alpha,
                linear_beta=self.config.gemm1_clamp_limit,
            )
        else:
            topk_ids_rs = running_state.get("topk_ids")
            num_real_tokens = (
                topk_ids_rs.shape[0]
                if (
                    use_mxfp8
                    and deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0
                    and topk_ids_rs is not None
                    and "src2dst" in running_state
                )
                else None
            )
            down_input, down_input_scale = _varlen_deep_gemm_silu_mul_quant(
                gateup_output,
                masked_m,
                group_size=scale_block_size,
                topk=self.config.top_k,
                swiglu_limit=swiglu_limit_arg,
                swizzle=self.use_swizzle,
                gemm1_alpha=self.config.gemm1_alpha,
                gemm1_clamp_limit=self.config.gemm1_clamp_limit,
                num_real_tokens=num_real_tokens,
                silu_mul_keep_fp32=self.config.silu_mul_keep_fp32,
                expected_m=expected_m,
            )
        if trace_deepep_v2_masked:
            torch.cuda.synchronize()
            logger.warning("DeepEP v2 masked runner activation returned")
        del gateup_output

        # GroupGemm-1
        n = w2_weight.shape[1]

        if (
            use_mxfp8
            and deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0
            and down_input_scale.dtype != torch.int32
        ):
            import deep_gemm.utils.layout

            down_input_scale = (
                deep_gemm.utils.layout.get_mn_major_tma_aligned_packed_ue8m0_tensor(
                    down_input_scale
                )
            )
        elif deep_gemm_wrapper.DEEPGEMM_NEED_TMA_ALIGNED_SCALES:
            down_input_scale = deep_gemm_wrapper.get_mn_major_tma_aligned_tensor(
                down_input_scale
            )

        recipe_a_down, recipe_b_down = quant_info.scale_recipes(
            activation_block_size=scale_block_size,
            hidden_size=down_input.shape[-1],
            activation_scale_width=down_input_scale.shape[-1],
            down=True,
        )
        with use_symmetric_memory(
            get_parallel().tp_group, disabled=not is_allocation_symmetric()
        ):
            down_output = torch.empty(
                (num_groups, m, n), device=hidden_states_device, dtype=torch.bfloat16
            )

        down_gemm_overlap_args = running_state.get("down_gemm_overlap_args", None)
        if down_gemm_overlap_args is None:
            gemm_overlap_args_dict = {}
        else:
            down_gemm_overlap_args.start_event.record()
            max_block_n = 160 if (_is_h20() and runner_input.expected_m <= 64) else 256
            gemm_overlap_args_dict = {
                "overlap_args": down_gemm_overlap_args,
                "max_block_n": max_block_n,
            }

        deep_gemm_return_value = deep_gemm_wrapper.grouped_gemm_nt_f8f8bf16_masked(
            (down_input, down_input_scale),
            (w2_weight, w2_scale),
            down_output,
            masked_m,
            expected_m,
            recipe_a=recipe_a_down,
            recipe_b=recipe_b_down,
            **gemm_overlap_args_dict,
        )
        if trace_deepep_v2_masked:
            torch.cuda.synchronize()
            logger.warning("DeepEP v2 masked runner down GEMM returned")
        meta_overlap_args = running_state.get("meta_overlap_args", None)
        # Returns (block_m, threshold) only with down-gemm overlap, else None;
        # meta_overlap_args may be set without overlap, so guard the unpack.
        if meta_overlap_args is not None and deep_gemm_return_value is not None:
            block_m, threshold = deep_gemm_return_value
            meta_overlap_args["block_m"] = block_m
            meta_overlap_args["threshold"] = threshold

        return down_output

    def _run_masked_bf16_gemm(
        self,
        runner_input: DeepGemmRunnerInput,
        quant_info: DeepGemmMoeQuantInfo,
        running_state: dict,
    ) -> torch.Tensor:
        from sglang.kernels.ops.moe.ep_moe_kernels import silu_and_mul_masked_fwd
        from sglang.srt.layers import deep_gemm_wrapper

        hidden_states = runner_input.hidden_states
        masked_m = runner_input.masked_m
        expected_m = runner_input.expected_m

        w13_weight = quant_info.w13_weight
        w2_weight = quant_info.w2_weight

        hidden_states_device = running_state["hidden_states_device"]

        # GroupGemm-0
        num_groups, m, k = hidden_states.shape
        n = w13_weight.size(1)
        gateup_output = torch.empty(
            (num_groups, m, n), device=hidden_states_device, dtype=torch.bfloat16
        )
        deep_gemm_wrapper.grouped_gemm_nt_bf16_masked(
            hidden_states,
            w13_weight,
            gateup_output,
            masked_m,
            expected_m,
        )
        dispose_tensor(hidden_states)

        swiglu_limit_arg: Optional[float] = None
        if self.swiglu_limit is not None:
            gateup_output = einops.rearrange(
                gateup_output, "grp tok hidden -> (grp tok) hidden"
            )
            gateup_output = _apply_swiglu_limit(
                gateup_output, swiglu_limit=self.swiglu_limit
            )
            gateup_output = einops.rearrange(
                gateup_output, "(grp tok) hidden -> grp tok hidden", grp=num_groups
            )

        down_input = torch.empty(
            (
                gateup_output.shape[0],
                gateup_output.shape[1],
                gateup_output.shape[2] // 2,
            ),
            device=hidden_states_device,
            dtype=torch.bfloat16,
        )

        # Act
        silu_and_mul_masked_fwd(
            gateup_output,
            down_input,
            masked_m,
            gemm1_alpha=(self.config.gemm1_alpha or 0.0)
            if self.config.activation != "situ"
            else 0.0,
            gemm1_clamp_limit=(self.config.gemm1_clamp_limit or 0.0)
            if self.config.activation != "situ"
            else 0.0,
        )
        del gateup_output

        # GroupGemm-1
        n = w2_weight.shape[1]

        with use_symmetric_memory(
            get_parallel().tp_group, disabled=not is_allocation_symmetric()
        ):
            down_output = torch.empty(
                (num_groups, m, n), device=hidden_states_device, dtype=torch.bfloat16
            )

        down_gemm_overlap_args = running_state.get("down_gemm_overlap_args", None)
        if down_gemm_overlap_args is None or not _is_sail:
            gemm_overlap_args_dict = {}
        else:
            down_gemm_overlap_args.start_event.record()
            max_block_n = (
                160
                if (not _is_sail and _is_h20() and runner_input.expected_m <= 64)
                else 256
            )
            gemm_overlap_args_dict = {
                "overlap_args": down_gemm_overlap_args,
                "max_block_n": max_block_n,
            }

        deep_gemm_return_value = deep_gemm_wrapper.grouped_gemm_nt_bf16_masked(
            down_input,
            w2_weight,
            down_output,
            masked_m,
            expected_m,
            **gemm_overlap_args_dict,
        )

        meta_overlap_args = running_state.get("meta_overlap_args", None)
        if meta_overlap_args is not None:
            block_m, threshold = deep_gemm_return_value
            meta_overlap_args["block_m"] = block_m
            meta_overlap_args["threshold"] = threshold

        return down_output

    def _run_masked_fp8_channel_gemm(
        self,
        runner_input: DeepGemmRunnerInput,
        quant_info: DeepGemmMoeQuantInfo,
        running_state: dict,
    ) -> torch.Tensor:
        from sglang.srt.layers import deep_gemm_wrapper

        hidden_states = runner_input.hidden_states
        hidden_states_scale = runner_input.hidden_states_scale
        masked_m = runner_input.masked_m
        expected_m = runner_input.expected_m

        w13_weight = quant_info.w13_weight
        w2_weight = quant_info.w2_weight
        w13_scale = quant_info.w13_scale
        w2_scale = quant_info.w2_scale

        hidden_states_device = running_state["hidden_states_device"]

        # GroupGemm-0
        if deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0:
            if hidden_states_scale.dtype != torch.int:
                b, s_mn, s_k = hidden_states_scale.shape
                assert s_mn % 4 == 0 and s_k % 4 == 0, (
                    f"scales must be aligned to 4, but got ({b}, {s_mn}, {s_k})"
                )
                hidden_states_scale = _cast_to_e8m0_with_rounding_up(
                    hidden_states_scale
                )
        else:
            pass

        num_groups, m, k = hidden_states.shape
        n = w13_weight.size(1)
        gateup_output = torch.empty(
            (num_groups, m, n), device=hidden_states_device, dtype=torch.bfloat16
        )

        deep_gemm_wrapper.grouped_gemm_nt_f8f8bf16_masked(
            (hidden_states, hidden_states_scale),
            (w13_weight, w13_scale),
            gateup_output,
            masked_m,
            expected_m,
        )
        dispose_tensor(hidden_states)
        dispose_tensor(hidden_states_scale)

        swiglu_limit_arg: Optional[float] = None
        if self.swiglu_limit is not None:
            swiglu_limit_arg = self.swiglu_limit

        if self.config.activation == "situ":
            from sglang.kernels.ops.activation.kimi_k3_situ_and_mul import (
                situ_and_mul_masked,
            )
            from sglang.kernels.ops.quantization.fp8_kernel import (
                sglang_per_token_quant_fp8,
            )

            # The fused SiTU quantizer specializes 128-element groups. This
            # channel-wise GEMM needs a single scale for the complete row.
            activated = situ_and_mul_masked(
                gateup_output,
                None,
                masked_m,
                beta=self.config.gemm1_alpha,
                linear_beta=self.config.gemm1_clamp_limit,
                topk=self.config.top_k,
                expected_m=expected_m,
            )
            down_input, down_input_scale = sglang_per_token_quant_fp8(
                activated.flatten(0, 1), dtype=hidden_states.dtype
            )
            down_input = down_input.view_as(activated)
            down_input_scale = down_input_scale.view(*activated.shape[:-1], 1)
        else:
            # Act: channel-wise weights consume one FP8 activation scale per token.
            down_input, down_input_scale = _masked_deep_gemm_silu_mul_quant(
                gateup_output,
                masked_m,
                out_dtype=hidden_states.dtype,
                expected_m=expected_m,
                swiglu_limit=swiglu_limit_arg,
                gemm1_alpha=(self.config.gemm1_alpha or 0.0)
                if self.config.activation != "situ"
                else 0.0,
                gemm1_clamp_limit=(self.config.gemm1_clamp_limit or 0.0)
                if self.config.activation != "situ"
                else 0.0,
                silu_mul_keep_fp32=self.config.silu_mul_keep_fp32,
            )
        del gateup_output

        # GroupGemm-1
        n = w2_weight.shape[1]

        down_output = torch.empty(
            (num_groups, m, n), device=down_input.device, dtype=torch.bfloat16
        )

        down_gemm_overlap_args = running_state.get("down_gemm_overlap_args", None)
        if down_gemm_overlap_args is None:
            gemm_overlap_args_dict = {}
        else:
            down_gemm_overlap_args.start_event.record()
            max_block_n = (
                160
                if (not _is_sail and _is_h20() and runner_input.expected_m <= 64)
                else 256
            )
            gemm_overlap_args_dict = {
                "overlap_args": down_gemm_overlap_args,
                "max_block_n": max_block_n,
            }

        deep_gemm_return_value = deep_gemm_wrapper.grouped_gemm_nt_f8f8bf16_masked(
            (down_input, down_input_scale),
            (w2_weight, w2_scale),
            down_output,
            masked_m,
            expected_m,
            **gemm_overlap_args_dict,
        )

        meta_overlap_args = running_state.get("meta_overlap_args", None)
        if meta_overlap_args is not None:
            block_m, threshold = deep_gemm_return_value
            meta_overlap_args["block_m"] = block_m
            meta_overlap_args["threshold"] = threshold

        return down_output

    def _run_masked_int8_gemm(
        self,
        runner_input: DeepGemmRunnerInput,
        quant_info: DeepGemmMoeQuantInfo,
        running_state: dict,
    ) -> torch.Tensor:
        from sglang.kernels.ops.moe.ep_moe_kernels import (
            silu_and_mul_masked_post_quant_fwd,
        )
        from sglang.srt.layers import deep_gemm_wrapper

        hidden_states = runner_input.hidden_states
        hidden_states_scale = runner_input.hidden_states_scale
        masked_m = runner_input.masked_m
        expected_m = runner_input.expected_m

        w13_weight = quant_info.w13_weight
        w2_weight = quant_info.w2_weight
        w13_scale = quant_info.w13_scale
        w2_scale = quant_info.w2_scale

        hidden_states_device = running_state["hidden_states_device"]

        # GroupGemm-0
        if deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0:
            if hidden_states_scale.dtype != torch.int:
                b, s_mn, s_k = hidden_states_scale.shape
                assert s_mn % 4 == 0 and s_k % 4 == 0, (
                    f"scales must be aligned to 4, but got ({b}, {s_mn}, {s_k})"
                )
                hidden_states_scale = _cast_to_e8m0_with_rounding_up(
                    hidden_states_scale
                )
        else:
            pass

        num_groups, m, k = hidden_states.shape
        n = w13_weight.size(1)
        gateup_output = torch.empty(
            (num_groups, m, n), device=hidden_states_device, dtype=torch.bfloat16
        )

        deep_gemm_wrapper.grouped_gemm_nt_i8i8bf16_masked(
            (hidden_states, hidden_states_scale),
            (w13_weight, w13_scale),
            gateup_output,
            masked_m,
            expected_m,
        )
        dispose_tensor(hidden_states)
        dispose_tensor(hidden_states_scale)

        swiglu_limit_arg: Optional[float] = None
        if self.swiglu_limit is not None:
            swiglu_limit_arg = self.swiglu_limit

        # Act
        scale_block_size = gateup_output.shape[2] // 2
        down_input = torch.empty(
            (
                gateup_output.shape[0],
                gateup_output.shape[1],
                gateup_output.shape[2] // 2,
            ),
            device=gateup_output.device,
            dtype=hidden_states.dtype,
        )
        down_input_scale = torch.empty(
            (
                gateup_output.shape[0],
                gateup_output.shape[1],
                1,
            ),
            device=gateup_output.device,
            dtype=torch.float32,
        )
        silu_and_mul_masked_post_quant_fwd(
            gateup_output,
            down_input,
            down_input_scale,
            scale_block_size,
            masked_m,
            use_fp8=hidden_states.dtype == torch.float8_e4m3fn
            or hidden_states.dtype == torch.float8_e5m2,
            use_int8=hidden_states.dtype == torch.int8,
            scale_ue8m0=deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0,
            swiglu_limit=swiglu_limit_arg,
            gemm1_alpha=(self.config.gemm1_alpha or 0.0)
            if self.config.activation != "situ"
            else 0.0,
            gemm1_clamp_limit=(self.config.gemm1_clamp_limit or 0.0)
            if self.config.activation != "situ"
            else 0.0,
        )
        del gateup_output

        # GroupGemm-1
        n = w2_weight.shape[1]

        down_output = torch.empty(
            (num_groups, m, n), device=down_input.device, dtype=torch.bfloat16
        )

        down_gemm_overlap_args = running_state.get("down_gemm_overlap_args", None)
        if down_gemm_overlap_args is None:
            gemm_overlap_args_dict = {}
        else:
            down_gemm_overlap_args.start_event.record()
            max_block_n = (
                160
                if (not _is_sail and _is_h20() and runner_input.expected_m <= 64)
                else 256
            )
            gemm_overlap_args_dict = {
                "overlap_args": down_gemm_overlap_args,
                "max_block_n": max_block_n,
            }

        deep_gemm_return_value = deep_gemm_wrapper.grouped_gemm_nt_i8i8bf16_masked(
            (down_input, down_input_scale),
            (w2_weight, w2_scale),
            down_output,
            masked_m,
            expected_m,
            **gemm_overlap_args_dict,
        )

        meta_overlap_args = running_state.get("meta_overlap_args", None)
        if meta_overlap_args is not None:
            block_m, threshold = deep_gemm_return_value
            meta_overlap_args["block_m"] = block_m
            meta_overlap_args["threshold"] = threshold

        return down_output

    def _run_masked_int8_int4_gemm(
        self,
        runner_input: DeepGemmRunnerInput,
        quant_info: DeepGemmMoeQuantInfo,
        running_state: dict,
    ) -> torch.Tensor:
        """W4A8-Int8 variant of _run_masked_int8_gemm: int8 activations x
        packed int4 weights -> bf16 output (weights dequantized to int8 in-kernel)."""
        from sglang.srt.layers import deep_gemm_wrapper

        hidden_states = runner_input.hidden_states
        assert hidden_states.dtype == torch.int8, (
            f"W4A8-Int8 masked kernel requires INT8 activations from the dispatcher, "
            f"got {hidden_states.dtype}. Check --deepep-dispatcher-output-dtype and "
            f"SGLANG_DEEPEP_BF16_DISPATCH overrides."
        )
        hidden_states_scale = runner_input.hidden_states_scale
        masked_m = runner_input.masked_m
        expected_m = runner_input.expected_m

        w13_weight = quant_info.w13_weight
        w2_weight = quant_info.w2_weight
        w13_scale = quant_info.w13_scale
        w2_scale = quant_info.w2_scale

        hidden_states_device = running_state["hidden_states_device"]

        # GroupGemm-0
        num_groups, m, k = hidden_states.shape
        n = w13_weight.size(1)
        gateup_output = torch.empty(
            (num_groups, m, n), device=hidden_states_device, dtype=torch.bfloat16
        )

        deep_gemm_wrapper.grouped_gemm_nt_i8i4bf16_masked(
            (hidden_states, hidden_states_scale),
            (w13_weight, w13_scale),
            gateup_output,
            masked_m,
            expected_m,
        )
        dispose_tensor(hidden_states)
        dispose_tensor(hidden_states_scale)

        # Act + INT8 per-token quant
        down_input = torch.empty(
            (
                gateup_output.shape[0],
                gateup_output.shape[1],
                gateup_output.shape[2] // 2,
            ),
            device=gateup_output.device,
            dtype=torch.int8,
        )
        down_input_scale = torch.empty(
            (
                gateup_output.shape[0],
                gateup_output.shape[1],
                1,
            ),
            device=gateup_output.device,
            dtype=torch.float32,
        )

        if self.config.activation == "situ":
            from sglang.kernels.ops.moe.kimi_k3_situ_and_mul_quant import (
                situ_and_mul_masked_post_quant_int8,
            )

            # SiTU config mapping follows the repo-wide convention:
            # gemm1_alpha <- activation_situ_beta,
            # gemm1_clamp_limit <- activation_situ_linear_beta.
            beta = (
                self.config.gemm1_alpha if self.config.gemm1_alpha is not None else 4.0
            )
            linear_beta = self.config.gemm1_clamp_limit
            # This INT8 kernel always softcaps the up operand (no "no-softcap"
            # mode), so an unset clamp limit has no valid meaning here.
            assert linear_beta is not None, (
                "SiTU W4A8-Int8 masked path requires gemm1_clamp_limit "
                "(activation_situ_linear_beta) to be set"
            )
            situ_and_mul_masked_post_quant_int8(
                gateup_output,
                down_input,
                down_input_scale,
                masked_m,
                beta,
                linear_beta,
                self.config.top_k,
                expected_m,
            )
        else:
            from sglang.kernels.ops.moe.ep_moe_kernels import (
                silu_and_mul_masked_post_quant_fwd,
            )

            swiglu_limit_arg: Optional[float] = None
            if self.swiglu_limit is not None:
                swiglu_limit_arg = self.swiglu_limit

            scale_block_size = gateup_output.shape[2] // 2
            silu_and_mul_masked_post_quant_fwd(
                gateup_output,
                down_input,
                down_input_scale,
                scale_block_size,
                masked_m,
                use_fp8=False,
                use_int8=True,
                scale_ue8m0=deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0,
                swiglu_limit=swiglu_limit_arg,
                gemm1_alpha=self.config.gemm1_alpha or 0.0,
                gemm1_clamp_limit=self.config.gemm1_clamp_limit or 0.0,
            )
        del gateup_output

        # GroupGemm-1
        n = w2_weight.shape[1]

        down_output = torch.empty(
            (num_groups, m, n), device=down_input.device, dtype=torch.bfloat16
        )

        down_gemm_overlap_args = running_state.get("down_gemm_overlap_args", None)
        if down_gemm_overlap_args is None:
            gemm_overlap_args_dict = {}
        else:
            down_gemm_overlap_args.start_event.record()
            max_block_n = 160 if (_is_h20() and runner_input.expected_m <= 64) else 256
            gemm_overlap_args_dict = {
                "overlap_args": down_gemm_overlap_args,
                "max_block_n": max_block_n,
            }

        deep_gemm_return_value = deep_gemm_wrapper.grouped_gemm_nt_i8i4bf16_masked(
            (down_input, down_input_scale),
            (w2_weight, w2_scale),
            down_output,
            masked_m,
            expected_m,
            **gemm_overlap_args_dict,
        )

        meta_overlap_args = running_state.get("meta_overlap_args", None)
        if meta_overlap_args is not None:
            block_m, threshold = deep_gemm_return_value
            meta_overlap_args["block_m"] = block_m
            meta_overlap_args["threshold"] = threshold

        return down_output

    def _run_masked_fp4_gemm(
        self,
        runner_input: DeepGemmRunnerInput,
        quant_info: DeepGemmMoeQuantInfo,
        running_state: dict,
    ) -> torch.Tensor:

        from sglang.kernels.ops.activation.silu_mul_quant import (
            silu_and_mul_masked_post_quant_mxfp4,
        )
        from sglang.srt.layers import deep_gemm_wrapper

        assert self.config.gemm1_alpha is None or self.config.activation == "situ", (
            "oai-swiglu (MiniMax-M3 / gpt-oss) is not supported on the masked "
            "mxfp4 path: silu_and_mul_masked_post_quant_mxfp4 has no "
            "alpha/clamp-limit variant, and neither the Triton alpha branch "
            "nor downcast_to_mxfp4 produces the e2m1 + [E, S//2, T] scale "
            "layout that grouped_gemm_nt_f4f4bf16_masked expects. Use "
            "--deepep-mode normal, or disable the deep_gemm MoE runner. "
            "(SiTU / Kimi-K3 is exempt: it reuses gemm1_alpha as situ_beta and "
            "is served by the dedicated situ branch further below.)"
        )

        hidden_states = runner_input.hidden_states
        hidden_states_scale = runner_input.hidden_states_scale
        masked_m = runner_input.masked_m
        expected_m = runner_input.expected_m

        w13_weight = quant_info.w13_weight
        w2_weight = quant_info.w2_weight
        b13 = quant_info.b13
        b2 = quant_info.b2
        w13_scale = quant_info.w13_scale
        w2_scale = quant_info.w2_scale

        hidden_states_device = running_state["hidden_states_device"]

        # GroupGemm-0
        num_groups, m, k = hidden_states.shape
        n = w13_weight.size(1)
        gateup_output = torch.empty(
            (num_groups, m, n), device=hidden_states_device, dtype=torch.bfloat16
        )

        deep_gemm_wrapper.grouped_gemm_nt_f4f4bf16_masked(
            (hidden_states, hidden_states_scale),
            (w13_weight, w13_scale),
            b13,
            gateup_output,
            masked_m,
            expected_m,
        )
        dispose_tensor(hidden_states)
        dispose_tensor(hidden_states_scale)

        swiglu_limit_arg: Optional[float] = None
        if self.swiglu_limit is not None:
            swiglu_limit_arg = self.swiglu_limit

        # Act
        if _is_sail and self.config.activation == "situ":
            down_input = torch.empty(
                (num_groups, m, n // 4),
                device=hidden_states_device,
                dtype=torch.uint8,
            )
            down_input_scale = torch.empty(
                (num_groups, n // 128, m),
                device=hidden_states_device,
                dtype=torch.uint16,
            )
            self._apply_situ_and_mul(
                gateup_output,
                down_input,
                masked_m=masked_m,
                down_input_scale=down_input_scale,
                expected_m=expected_m,
            )
        elif _is_sail:
            down_input, down_input_scale = silu_and_mul_masked_post_quant_mxfp4(
                gateup_output,
                masked_m,
                swiglu_limit=swiglu_limit_arg,
                expected_m=expected_m,
            )
        else:
            from sglang.kernels.ops.moe.ep_moe_kernels import (
                silu_and_mul_masked_post_quant_fwd,
            )

            E, T, two_H = gateup_output.shape
            down_input = torch.empty(
                (E, T, two_H // 4), dtype=torch.uint8, device=gateup_output.device
            )
            down_input_scale = torch.empty(
                (E, two_H // 128, T), dtype=torch.uint16, device=gateup_output.device
            )
            silu_and_mul_masked_post_quant_fwd(
                gateup_output,
                down_input,
                down_input_scale,
                32,
                masked_m,
                use_fp8=False,
                use_int8=False,
                use_mxfp4=True,
                swiglu_limit=swiglu_limit_arg,
            )
        del gateup_output

        # GroupGemm-1
        n = w2_weight.shape[1]

        down_output = torch.empty(
            (num_groups, m, n), device=hidden_states_device, dtype=torch.bfloat16
        )

        down_gemm_overlap_args = running_state.get("down_gemm_overlap_args", None)
        if down_gemm_overlap_args is None:
            gemm_overlap_args_dict = {}
        else:
            down_gemm_overlap_args.start_event.record()
            max_block_n = (
                160
                if (not _is_sail and _is_h20() and runner_input.expected_m <= 64)
                else 256
            )
            gemm_overlap_args_dict = {
                "overlap_args": down_gemm_overlap_args,
                "max_block_n": max_block_n,
            }

        # DeepGemm kernel expects [E, T, S//2] for mxfp4 scale
        down_input_scale = down_input_scale.permute(0, 2, 1)
        deep_gemm_return_value = deep_gemm_wrapper.grouped_gemm_nt_f4f4bf16_masked(
            (down_input, down_input_scale),
            (w2_weight, w2_scale),
            b2,
            down_output,
            masked_m,
            expected_m,
            **gemm_overlap_args_dict,
        )
        meta_overlap_args = running_state.get("meta_overlap_args", None)
        if meta_overlap_args is not None:
            block_m, threshold = deep_gemm_return_value
            meta_overlap_args["block_m"] = block_m
            meta_overlap_args["threshold"] = threshold

        return down_output

    def _run_masked_int4_gemm(
        self,
        runner_input: DeepGemmRunnerInput,
        quant_info: DeepGemmMoeQuantInfo,
        running_state: dict,
    ) -> torch.Tensor:
        from sglang.kernels.ops.moe.ep_moe_kernels import silu_and_mul_masked_fwd
        from sglang.srt.layers import deep_gemm_wrapper

        assert self.swiglu_limit is None

        hidden_states = runner_input.hidden_states
        masked_m = runner_input.masked_m
        expected_m = runner_input.expected_m

        w13_weight = quant_info.w13_weight
        w2_weight = quant_info.w2_weight
        w13_scale = quant_info.w13_scale
        w2_scale = quant_info.w2_scale

        hidden_states_device = running_state["hidden_states_device"]

        # GroupGemm-0
        num_groups, m, k = hidden_states.shape
        use_ppu_w4a16_mma = (
            _is_sail and quant_info.use_mxfp4_w4a16 and w13_weight.dtype == torch.uint8
        )
        n = w2_weight.size(1) * 32
        if use_ppu_w4a16_mma:
            n = w13_weight.size(1)
        gateup_output = torch.empty(
            (num_groups, m, n), device=hidden_states_device, dtype=torch.bfloat16
        )

        deep_gemm_wrapper.grouped_gemm_nt_bf16i4bf16_masked(
            hidden_states,
            (w13_weight, w13_scale),
            gateup_output,
            masked_m,
            expected_m,
        )
        dispose_tensor(hidden_states)

        # Act
        down_input = torch.empty(
            (
                gateup_output.shape[0],
                gateup_output.shape[1],
                gateup_output.shape[2] // 2,
            ),
            device=hidden_states_device,
            dtype=torch.bfloat16,
        )
        if self.config.activation == "situ":
            self._apply_situ_and_mul(
                gateup_output, down_input, masked_m, expected_m=expected_m
            )
        else:
            silu_and_mul_masked_fwd(
                gateup_output,
                down_input,
                masked_m,
                gemm1_alpha=(self.config.gemm1_alpha or 0.0)
                if self.config.activation != "situ"
                else 0.0,
                gemm1_clamp_limit=(self.config.gemm1_clamp_limit or 0.0)
                if self.config.activation != "situ"
                else 0.0,
            )
        del gateup_output

        # GroupGemm-1
        down_output = torch.empty(
            (num_groups, m, k), device=down_input.device, dtype=torch.bfloat16
        )

        down_gemm_overlap_args = running_state.get("down_gemm_overlap_args", None)
        if down_gemm_overlap_args is None:
            gemm_overlap_args_dict = {}
        else:
            down_gemm_overlap_args.start_event.record()
            max_block_n = (
                160
                if (not _is_sail and _is_h20() and runner_input.expected_m <= 64)
                else 256
            )
            gemm_overlap_args_dict = {
                "overlap_args": down_gemm_overlap_args,
                "max_block_n": max_block_n,
            }

        deep_gemm_return_value = deep_gemm_wrapper.grouped_gemm_nt_bf16i4bf16_masked(
            down_input,
            (w2_weight, w2_scale),
            down_output,
            masked_m,
            expected_m,
            **gemm_overlap_args_dict,
        )

        meta_overlap_args = running_state.get("meta_overlap_args", None)
        if meta_overlap_args is not None:
            block_m, threshold = deep_gemm_return_value
            meta_overlap_args["block_m"] = block_m
            meta_overlap_args["threshold"] = threshold

        return down_output

    @property
    def runner_backend(self) -> MoeRunnerBackend:
        return MoeRunnerBackend.DEEP_GEMM


@register_pre_permute("standard", "deep_gemm")
def pre_permute_standard_to_deep_gemm(
    dispatch_output: StandardDispatchOutput,
    quant_info: DeepGemmMoeQuantInfo,
    runner_config: MoeRunnerConfig,
    running_state: dict,
    expert_start: int = 0,
) -> DeepGemmRunnerInput:
    from sglang.kernels.ops.moe.ep_moe_kernels import (
        ep_scatter,
        fused_moe_dispatch_index,
        moe_ep_deepgemm_preprocess,
    )

    hidden_states, topk_output = (
        dispatch_output.hidden_states,
        dispatch_output.topk_output,
    )
    topk_weights, topk_ids, _ = topk_output
    # SM120's DeepGEMM grouped GEMM consumes standard-layout activations only.
    # Feeding it the shared masked/swizzled layout does not raise -- it silently
    # returns wrong results (GSM8K 0.96 -> 0.06, measured on 4x RTX 6000D), so
    # refuse the combination rather than corrupt output.
    assert deep_gemm_sm120.is_supported(), (
        "--moe-runner-backend deep_gemm on consumer Blackwell (SM120) requires "
        "the standard-layout MoE path, which is unavailable in this build."
    )
    sm120_input = deep_gemm_sm120.maybe_pre_permute(
        hidden_states, topk_ids, topk_weights, quant_info, runner_config, running_state
    )
    if sm120_input is not None:
        return sm120_input

    hidden_states_shape = hidden_states.shape
    hidden_states_dtype = hidden_states.dtype
    hidden_states_device = hidden_states.device
    hidden_states_ref = hidden_states

    topk_weights, topk_ids = topk_weights, topk_ids

    if (
        deep_gemm_sm120.allows_masked_standard_layout()
        and _should_use_masked_standard_layout(runner_config, quant_info, hidden_states)
    ) or _is_sail:
        if quant_info.use_fp8 or quant_info.use_mxfp4_w4a8:
            output_dtype = torch.float8_e4m3fn
        elif quant_info.use_int8 or quant_info.use_int4_w4a8:
            output_dtype = torch.int8
        elif quant_info.use_mxfp4:
            output_dtype = torch.uint8
        elif quant_info.w13_weight.dtype == torch.bfloat16:
            output_dtype = torch.bfloat16
        else:
            raise NotImplementedError
        masked_m, _, src2dst, hidden_states, hidden_states_scale = (
            moe_ep_deepgemm_preprocess(
                topk_ids,
                runner_config.num_local_experts,
                hidden_states,
                runner_config.top_k,
                quant_info.block_shape,
                output_dtype=output_dtype,
                use_mxfp8=quant_info.use_mxfp8,
                expert_start=expert_start,
            )
        )
        # Use the global expert count because expected_m is a tuning hint, not
        # the per-rank buffer capacity.
        expected_m = max(
            1,
            ceil_div(
                hidden_states_shape[0] * runner_config.top_k,
                runner_config.num_experts,
            ),
        )

        if runner_config.inplace:
            dispose_tensor(hidden_states_ref)

        running_state["topk_ids"] = topk_ids
        running_state["topk_weights"] = topk_weights
        running_state["hidden_states_shape"] = hidden_states_shape
        running_state["hidden_states_dtype"] = hidden_states_dtype
        running_state["hidden_states_device"] = hidden_states_device
        running_state["src2dst"] = src2dst
        return DeepGemmRunnerInput(
            hidden_states=hidden_states,
            hidden_states_scale=hidden_states_scale,
            use_masked_gemm=True,
            masked_m=masked_m,
            expected_m=expected_m,
            activation_scale_block_size=(
                hidden_states_shape[-1]
                if quant_info.use_mxfp4_w4a8
                else quant_info.block_shape[1]
                if quant_info.block_shape
                else 128
            ),
        )

    # The compact layout avoids scaling masked buffers with the expert count.
    # Scatter and post-permute skip non-local experts mapped to -1.
    num_experts = runner_config.num_local_experts
    num_assignments = topk_ids.numel()
    block_e = deep_gemm_wrapper.get_contiguous_layout_alignment(
        num_assignments, num_experts
    )
    all_tokens = _get_compact_all_tokens(num_assignments, num_experts, block_e)

    tokens_per_expert, unused_masked_dst = fused_moe_dispatch_index(
        topk_ids, num_experts, 1, expert_start=expert_start
    )
    dispose_tensor(unused_masked_dst)
    valid_tokens_per_expert = tokens_per_expert
    if _is_cuda:
        tokens_per_expert = pad_expert_counts(tokens_per_expert, block_e, all_tokens)
    else:
        # The Triton kernel is CUDA-only. Keep the existing MUSA-compatible
        # tensor implementation for other DeepGEMM backends.
        tokens_per_expert = (ceil_div(tokens_per_expert, block_e) * block_e).to(
            torch.int32
        )
        tokens_per_expert[-1].add_(all_tokens - tokens_per_expert.sum())

    k = hidden_states.size(1)
    output_dtype = (
        torch.bfloat16
        if quant_info.w13_weight.dtype == torch.bfloat16
        else torch.float8_e4m3fn
    )
    if output_dtype == torch.bfloat16:
        packed_input_source = hidden_states
        packed_input_source_scale = None
        packed_input = torch.empty(
            (all_tokens, k), device=hidden_states_device, dtype=torch.bfloat16
        )
        # ep_scatter ignores scales for BF16, but a real tensor keeps its
        # Triton signature uniform across the existing DeepEP caller.
        packed_input_scale = torch.empty(
            (all_tokens, 1), device=hidden_states_device, dtype=torch.float32
        )
    else:
        from sglang.kernels.ops.quantization.fp8_kernel import (
            sglang_per_token_group_quant_fp8,
        )

        block_k = quant_info.block_shape[1] if quant_info.block_shape else 128
        packed_input_source, packed_input_source_scale = (
            sglang_per_token_group_quant_fp8(
                hidden_states,
                block_k,
                column_major_scales=deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0,
                scale_tma_aligned=deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0,
                scale_ue8m0=deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0,
            )
        )
        # ep_scatter writes every live row and the grouped GEMM's results for
        # the alignment padding are dropped by post_reorder, so the zeroing is
        # dead work -- 174 MB per layer at bs=64. The sibling dispatch path in
        # this file already allocates its equivalent buffer with torch.empty
        # unless deterministic inference is on; match it.
        deterministic = get_exec().deterministic.enable_deterministic_inference
        packed_input = (torch.zeros if deterministic else torch.empty)(
            (all_tokens, k),
            device=hidden_states_device,
            dtype=torch.float8_e4m3fn,
        )
        scale_width = k // block_k
        if deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0:
            scale_width = ceil_div(scale_width, 4)
        if deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0:
            packed_input_scale = torch.zeros(
                (scale_width, all_tokens),
                device=hidden_states_device,
                dtype=packed_input_source_scale.dtype,
            ).transpose(0, 1)
        else:
            packed_input_scale = torch.zeros(
                (all_tokens, scale_width),
                device=hidden_states_device,
                dtype=packed_input_source_scale.dtype,
            )

    expert_start_loc = torch.empty(
        num_experts, device=hidden_states_device, dtype=torch.int32
    )
    m_indices = torch.empty(all_tokens, device=hidden_states_device, dtype=torch.int32)
    src2dst = torch.empty_like(topk_ids, dtype=torch.int32)
    ep_scatter(
        packed_input_source,
        packed_input_source_scale,
        topk_ids,
        tokens_per_expert,
        valid_tokens_per_expert,
        expert_start_loc,
        packed_input,
        packed_input_scale,
        m_indices,
        src2dst,
        scale_ue8m0=deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0,
        quant_block_size=(quant_info.block_shape[1] if quant_info.block_shape else 128),
        expert_alignment=block_e,
        expert_start=expert_start,
    )
    if packed_input_source is not hidden_states:
        dispose_tensor(packed_input_source)
    if packed_input_source_scale is not None:
        dispose_tensor(packed_input_source_scale)

    # Preserve the input when a shared expert or its gate may still use it.
    if runner_config.inplace:
        dispose_tensor(hidden_states_ref)

    running_state["topk_ids"] = topk_ids
    running_state["topk_weights"] = topk_weights
    running_state["hidden_states_shape"] = hidden_states_shape
    running_state["hidden_states_dtype"] = hidden_states_dtype
    running_state["hidden_states_device"] = hidden_states_device
    running_state["src2dst"] = src2dst
    running_state["all_tokens"] = all_tokens
    running_state["contiguous_layout_alignment"] = block_e

    return DeepGemmRunnerInput(
        hidden_states=packed_input,
        hidden_states_scale=packed_input_scale,
        use_masked_gemm=False,
        m_indices=m_indices,
        activation_scale_block_size=(
            quant_info.block_shape[1] if quant_info.block_shape else 128
        ),
    )


@register_pre_permute("flashinfer", "deep_gemm")
def pre_permute_flashinfer_to_deep_gemm(
    dispatch_output: FlashinferDispatchOutput,
    quant_info: DeepGemmMoeQuantInfo,
    runner_config: MoeRunnerConfig,
    running_state: dict,
) -> DeepGemmRunnerInput:
    """Feed one-sided A2A output into DeepGEMM with fused expert remapping."""

    from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatchOutput

    if dispatch_output.hidden_states.dtype != torch.bfloat16:
        raise TypeError(
            "FlashInfer A2A + DeepGEMM requires a BF16 dispatch payload, got "
            f"{dispatch_output.hidden_states.dtype}."
        )
    if dispatch_output.hidden_states_scale is not None:
        raise ValueError(
            "FlashInfer A2A + DeepGEMM expects unquantized BF16 dispatch; "
            "hidden_states_scale must be None."
        )
    if dispatch_output.topk_output.topk_ids.dtype != torch.int32:
        raise TypeError(
            "FlashInfer A2A expert IDs must be int32 before DeepGEMM, got "
            f"{dispatch_output.topk_output.topk_ids.dtype}."
        )

    standard_output = StandardDispatchOutput(
        hidden_states=dispatch_output.hidden_states,
        hidden_states_scale=None,
        topk_output=dispatch_output.topk_output,
    )
    expert_start = get_parallel().moe_ep_rank * runner_config.num_local_experts
    return pre_permute_standard_to_deep_gemm(
        standard_output,
        quant_info,
        runner_config,
        running_state,
        expert_start=expert_start,
    )


@register_post_permute("deep_gemm", "standard")
def post_permute_deep_gemm_to_standard(
    runner_output: DeepGemmRunnerOutput,
    quant_info: DeepGemmMoeQuantInfo,
    runner_config: MoeRunnerConfig,
    running_state: dict,
) -> StandardCombineInput:
    from sglang.kernels.ops.moe.ep_moe_kernels import post_reorder_deepgemm
    from sglang.srt.layers.moe.token_dispatcher.standard import StandardCombineInput

    sm120_output = deep_gemm_sm120.maybe_post_permute(
        runner_output, runner_config, running_state
    )
    if sm120_output is not None:
        return sm120_output

    hidden_states_shape = running_state["hidden_states_shape"]
    hidden_states_dtype = running_state["hidden_states_dtype"]
    hidden_states_device = running_state["hidden_states_device"]
    topk_ids = running_state["topk_ids"]
    topk_weights = running_state["topk_weights"]

    src2dst = running_state["src2dst"]

    with use_symmetric_memory(
        get_parallel().tp_group, disabled=not is_allocation_symmetric()
    ):
        output = torch.empty(
            hidden_states_shape, dtype=hidden_states_dtype, device=hidden_states_device
        )
    post_reorder_deepgemm(
        runner_output.hidden_states,
        output,
        src2dst,
        topk_ids,
        topk_weights,
        runner_config.top_k,
        hidden_states_shape[0],
        hidden_states_shape[1],
        (
            runner_config.routed_scaling_factor
            if runner_config.routed_scaling_factor is not None
            else 1.0
        ),
    )
    dispose_tensor(runner_output.hidden_states)

    return StandardCombineInput(
        hidden_states=output,
    )


@register_post_permute("deep_gemm", "flashinfer")
def post_permute_deep_gemm_to_flashinfer(
    runner_output: DeepGemmRunnerOutput,
    quant_info: DeepGemmMoeQuantInfo,
    runner_config: MoeRunnerConfig,
    running_state: dict,
):
    """Reuse DeepGEMM's weighted post-permute and hand BF16 to A2A combine."""

    from sglang.srt.layers.moe.token_dispatcher.flashinfer import (
        FlashinferCombineInput,
    )

    standard_input = post_permute_deep_gemm_to_standard(
        runner_output, quant_info, runner_config, running_state
    )
    if standard_input.hidden_states.dtype != torch.bfloat16:
        raise TypeError(
            "FlashInfer A2A + DeepGEMM combine payload must be BF16, got "
            f"{standard_input.hidden_states.dtype}."
        )
    return FlashinferCombineInput(hidden_states=standard_input.hidden_states)


@register_pre_permute("deepep_ll", "deep_gemm")
def pre_permute_deepep_ll_to_deep_gemm(
    dispatch_output: DeepEPLLDispatchOutput,
    quant_info: DeepGemmMoeQuantInfo,
    runner_config: MoeRunnerConfig,
    running_state: dict,
) -> DeepGemmRunnerInput:
    hidden_states, hidden_states_scale, topk_ids, topk_weights, masked_m, expected_m = (
        dispatch_output
    )

    running_state["topk_ids"] = topk_ids
    running_state["topk_weights"] = topk_weights
    running_state["hidden_states_shape"] = hidden_states.shape
    running_state["hidden_states_dtype"] = hidden_states.dtype
    running_state["hidden_states_device"] = hidden_states.device
    return DeepGemmRunnerInput(
        hidden_states=hidden_states,
        hidden_states_scale=hidden_states_scale,
        use_masked_gemm=True,
        masked_m=masked_m,
        expected_m=expected_m,
        activation_scale_block_size=(
            hidden_states.shape[-1] if quant_info.use_mxfp4_w4a8 else 128
        ),
    )


@register_post_permute("deep_gemm", "deepep_ll")
def post_permute_deep_gemm_to_deepep_ll(
    runner_output: DeepGemmRunnerOutput,
    quant_info: DeepGemmMoeQuantInfo,
    runner_config: MoeRunnerConfig,
    running_state: dict,
) -> DeepEPLLCombineInput:
    from sglang.srt.layers.moe.token_dispatcher.deepep import DeepEPLLCombineInput

    return DeepEPLLCombineInput(
        hidden_states=runner_output.hidden_states,
        topk_ids=running_state["topk_ids"],
        topk_weights=running_state["topk_weights"],
    )


@register_pre_permute("deepep_normal", "deep_gemm")
def pre_permute_deepep_normal_to_deep_gemm(
    dispatch_output: DeepEPNormalDispatchOutput,
    quant_info: DeepGemmMoeQuantInfo,
    runner_config: MoeRunnerConfig,
    running_state: dict,
) -> DeepGemmRunnerInput:
    from sglang.kernels.ops.moe.ep_moe_kernels import ep_scatter, ep_scatter_sail

    (
        hidden_states,
        hidden_states_scale,
        topk_ids,
        topk_weights,
        num_recv_tokens_per_expert,
    ) = dispatch_output
    assert runner_config.activation in ("silu", "situ")

    all_tokens = sum(num_recv_tokens_per_expert)
    running_state["all_tokens"] = all_tokens

    K = hidden_states.shape[1]

    hidden_states_shape = hidden_states.shape
    hidden_states_device = hidden_states.device
    hidden_states_dtype = hidden_states.dtype

    running_state["hidden_states_shape"] = hidden_states_shape
    running_state["hidden_states_device"] = hidden_states_device
    running_state["hidden_states_dtype"] = hidden_states_dtype
    running_state["topk_ids"] = topk_ids
    running_state["topk_weights"] = topk_weights

    # Deterministic inference zero-fills the scatter buffers: expert-alignment
    # padding leaves slots that ep_scatter never writes, and pad garbage in
    # input_tensor would leak batch-dependent values into the grouped GEMM.
    # The scale buffer only matters for FP8 activations sharing this
    # pre-permute (ep_scatter skips scales entirely for BF16 dispatch).
    deterministic = get_exec().deterministic.enable_deterministic_inference
    buffer_init = torch.zeros if deterministic else torch.empty

    input_tensor = buffer_init(
        (all_tokens, K),
        device=hidden_states.device,
        dtype=hidden_states.dtype,
    )
    block_k = 128
    is_block_wise = quant_info.block_shape is not None
    if quant_info.use_mxfp4_w4a8:
        block_k = K
        is_block_wise = False
        assert hidden_states.dtype == torch.float8_e4m3fn
        assert hidden_states_scale.shape == (hidden_states.shape[0], 1)
        input_tensor_scale = buffer_init(
            (all_tokens, 1), device=hidden_states.device, dtype=torch.float32
        )
    elif deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0:
        # TODO check whether need `zeros`
        input_tensor_scale = torch.zeros(
            (ceil_div(K // 128, 4), all_tokens),
            device=hidden_states.device,
            dtype=torch.int,
        ).transpose(0, 1)
    else:
        is_block_wise = quant_info.block_shape is not None
        if quant_info.use_fp8 or quant_info.use_mxfp4_w4a8:
            if is_block_wise:
                input_tensor_scale = buffer_init(
                    (all_tokens, K // 128),
                    device=hidden_states.device,
                    dtype=torch.float32,
                )
            else:
                block_k = K
                input_tensor_scale = buffer_init(
                    (all_tokens, 1),
                    device=hidden_states.device,
                    dtype=torch.float32,
                )
        elif quant_info.use_int8 or quant_info.use_int4_w4a8:
            assert not is_block_wise
            block_k = K
            input_tensor_scale = buffer_init(
                (all_tokens, 1),
                device=hidden_states.device,
                dtype=torch.float32,
            )
        elif quant_info.use_mxfp4:
            block_k = quant_info.block_shape[1]
            assert block_k == 16
            input_tensor_scale = buffer_init(
                (all_tokens, K // block_k),
                device=hidden_states.device,
                dtype=torch.uint8,
            )
        else:
            input_tensor_scale = None

    m_indices = buffer_init(all_tokens, device=hidden_states.device, dtype=torch.int32)
    output_index = torch.empty_like(topk_ids)

    if get_offloader().forbid_copy_engine_usage:
        num_recv_tokens_per_expert_gpu = copy_list_to_gpu_no_ce(
            num_recv_tokens_per_expert
        )
    else:
        num_recv_tokens_per_expert_gpu = torch.tensor(
            num_recv_tokens_per_expert,
            dtype=torch.int32,
            pin_memory=True,
            device="cpu",
        ).cuda(non_blocking=True)
    expert_start_loc = torch.empty_like(num_recv_tokens_per_expert_gpu)

    if _is_sail:
        ep_scatter_sail(
            hidden_states,
            topk_ids.to(torch.int32),
            num_recv_tokens_per_expert_gpu,
            expert_start_loc,
            input_tensor,
            m_indices,
            output_index,
            hidden_states_scale,
            input_tensor_scale,
            BLOCK_E=1,
            BLOCK_D=block_k,
            is_block_wise=is_block_wise,
            num_valid_tokens_per_expert=num_recv_tokens_per_expert_gpu,
        )
    else:
        ep_scatter(
            hidden_states,
            hidden_states_scale,
            topk_ids,
            num_recv_tokens_per_expert_gpu,
            num_recv_tokens_per_expert_gpu,
            expert_start_loc,
            input_tensor,
            input_tensor_scale,
            m_indices,
            output_index,
            scale_ue8m0=deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0,
        )
    dispose_tensor(hidden_states)
    if hidden_states_scale is not None:
        dispose_tensor(hidden_states_scale)

    running_state["output_index"] = output_index
    running_state["m_rows"] = num_recv_tokens_per_expert_gpu

    return DeepGemmRunnerInput(
        hidden_states=input_tensor,
        hidden_states_scale=input_tensor_scale,
        use_masked_gemm=False,
        m_indices=m_indices,
        activation_scale_block_size=K if quant_info.use_mxfp4_w4a8 else 128,
    )


@register_post_permute("deep_gemm", "deepep_normal")
def post_permute_deep_gemm_to_deepep_normal(
    runner_output: DeepGemmRunnerOutput,
    quant_info: DeepGemmMoeQuantInfo,
    runner_config: MoeRunnerConfig,
    running_state: dict,
) -> DeepEPNormalCombineInput:
    from sglang.kernels.ops.moe.ep_moe_kernels import ep_gather
    from sglang.srt.layers.moe.token_dispatcher.deepep import DeepEPNormalCombineInput

    hidden_states = runner_output.hidden_states
    topk_ids = running_state["topk_ids"]
    topk_weights = running_state["topk_weights"]
    output_index = running_state["output_index"]

    if quant_info.use_mxfp4:
        M, K = running_state["hidden_states_shape"]
        running_state["hidden_states_shape"] = (M, K * 2)

    gather_out = torch.empty(
        running_state["hidden_states_shape"],
        device=running_state["hidden_states_device"],
        dtype=torch.bfloat16,
    )
    ep_gather(hidden_states, topk_ids, topk_weights, output_index, gather_out)

    return DeepEPNormalCombineInput(
        hidden_states=gather_out,
        topk_ids=running_state["topk_ids"],
        topk_weights=running_state["topk_weights"],
    )


def _varlen_deep_gemm_situ_mul_quant(
    gateup_output: torch.Tensor,
    masked_m: torch.Tensor,
    group_size: int,
    topk: int,
    beta: float,
    linear_beta: float,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Fused SiTU activation + per-group fp8 quant via CUDA JIT kernel."""
    from sglang.kernels.ops.moe.kimi_k3_situ_and_mul_quant import (
        situ_and_mul_masked_post_quant,
    )

    E, N, D_2 = gateup_output.shape
    D = D_2 // 2
    G = D // group_size
    packed_ue8m0 = deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0

    down_input = torch.empty(
        (E, N, D), device=gateup_output.device, dtype=torch.float8_e4m3fn
    )
    if packed_ue8m0:
        down_input_scale = torch.empty(
            (E, G // 4, N), device=gateup_output.device, dtype=torch.int32
        )
    else:
        down_input_scale = torch.empty(
            (E, N, G), device=gateup_output.device, dtype=torch.float32
        )

    situ_and_mul_masked_post_quant(
        gateup_output,
        down_input,
        down_input_scale,
        group_size,
        masked_m,
        beta=beta,
        linear_beta=linear_beta,
        scale_ue8m0=packed_ue8m0,
        topk=topk,
        transposed=packed_ue8m0,
    )

    if packed_ue8m0:
        down_input_scale = down_input_scale.transpose(-1, -2)

    return down_input, down_input_scale


def _masked_deep_gemm_silu_mul_quant(
    gateup_output: torch.Tensor,
    masked_m: torch.Tensor,
    out_dtype: torch.dtype = torch.float8_e4m3fn,
    expected_m: Optional[int] = None,
    swiglu_limit: Optional[float] = None,
    gemm1_alpha: Optional[float] = None,
    gemm1_clamp_limit: Optional[float] = None,
    silu_mul_keep_fp32: bool = False,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Per-token masked quantization shared by channel-wise and varlen routes."""
    E, T, two_H = gateup_output.shape
    H = two_H // 2
    # The Triton fallback only selects oai-swiglu for strictly positive alpha.
    alpha_arg = gemm1_alpha if gemm1_alpha is not None and gemm1_alpha > 0 else None
    if (
        _is_sail
        and gateup_output.dtype == torch.bfloat16
        and out_dtype == torch.float8_e4m3fn
        and two_H % 2 == 0
        and H > 0
        and H % 8 == 0
        and not silu_mul_keep_fp32
        and envs.SGLANG_SAIL_SILU_MUL_MASKED_QUANT_FP8_CHANNEL_CUDA.get()
    ):
        from sglang.kernels.ops.activation.silu_mul_quant import (
            silu_and_mul_masked_post_per_token_quant_fp8,
        )

        return silu_and_mul_masked_post_per_token_quant_fp8(
            gateup_output,
            masked_m,
            swiglu_limit=swiglu_limit,
            expected_m=expected_m,
            scale_ue8m0=deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0,
            gemm1_alpha=alpha_arg,
            gemm1_clamp_limit=gemm1_clamp_limit,
        )

    from sglang.kernels.ops.moe.ep_moe_kernels import (
        silu_and_mul_masked_post_quant_fwd,
    )

    # Both kernels leave rows outside masked_m untouched; do not read padding.
    down_input = torch.empty((E, T, H), device=gateup_output.device, dtype=out_dtype)
    down_input_scale = torch.empty(
        (E, T, 1), device=gateup_output.device, dtype=torch.float32
    )
    silu_and_mul_masked_post_quant_fwd(
        gateup_output,
        down_input,
        down_input_scale,
        H,
        masked_m,
        use_fp8=out_dtype in (torch.float8_e4m3fn, torch.float8_e5m2),
        use_int8=out_dtype == torch.int8,
        scale_ue8m0=deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0,
        swiglu_limit=swiglu_limit,
        gemm1_alpha=gemm1_alpha or 0.0,
        gemm1_clamp_limit=gemm1_clamp_limit or 0.0,
    )
    return down_input, down_input_scale


def _varlen_deep_gemm_silu_mul_quant(
    gateup_output: torch.Tensor,
    masked_m: Optional[torch.Tensor],
    group_size: int,
    topk: int,
    swiglu_limit: Optional[float] = None,
    swizzle: bool = False,
    gemm1_alpha: Optional[float] = None,
    gemm1_clamp_limit: Optional[float] = None,
    num_real_tokens: Optional[int] = None,
    silu_mul_keep_fp32: bool = False,
    expected_m: Optional[int] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    assert masked_m is not None
    hidden_states_device = gateup_output.device
    E, N, D_2 = gateup_output.shape
    D = D_2 // 2
    del D_2
    G = D // group_size

    if silu_mul_keep_fp32 and gemm1_alpha is not None:
        raise ValueError("silu_mul_keep_fp32 does not support gemm1_alpha")

    # Only a full-width group has the per-token scale contract of the SAIL
    # fusion. Grouped/packed/swizzled quantization and FP32 requests stay below.
    if _is_sail and group_size == D and not swizzle and not silu_mul_keep_fp32:
        return _masked_deep_gemm_silu_mul_quant(
            gateup_output,
            masked_m,
            expected_m=(
                expected_m
                if expected_m is not None
                else ceil_div(num_real_tokens * topk, E)
                if num_real_tokens
                else None
            ),
            swiglu_limit=swiglu_limit,
            gemm1_alpha=gemm1_alpha,
            gemm1_clamp_limit=gemm1_clamp_limit,
        )

    # oai-swiglu (gemm1_alpha) stays on the Triton kernel until
    # per_token_group_quant grows an activation-kind axis. The output_scale dtype picks the schedule: packed
    # int32 UE8M0 (no follow-up transform; needs G % 4 == 0 and the
    # num_real_tokens grid bound) when eligible, row-major fp32 otherwise.
    if gemm1_alpha is not None:
        assert swiglu_limit is None, (
            "swiglu_limit and gemm1_alpha are mutually exclusive"
        )
        assert not swizzle, "swizzle is not supported with gemm1_alpha"
        from sglang.kernels.ops.moe.ep_moe_kernels import (
            silu_and_mul_masked_post_quant_fwd,
        )

        use_packed = (
            deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0
            and num_real_tokens is not None
            and G % 4 == 0
            and D % (group_size * 4) == 0
        )
        down_input = torch.empty(
            (E, N, D), device=hidden_states_device, dtype=torch.float8_e4m3fn
        )
        down_input_scale = torch.empty(
            (E, G // 4, N) if use_packed else (E, N, G),
            device=hidden_states_device,
            dtype=torch.int32 if use_packed else torch.float32,
        )
        silu_and_mul_masked_post_quant_fwd(
            gateup_output,
            down_input,
            down_input_scale,
            group_size,
            masked_m,
            scale_ue8m0=deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0,
            gemm1_alpha=gemm1_alpha,
            gemm1_clamp_limit=gemm1_clamp_limit or 0.0,
            num_real_tokens=num_real_tokens,
            topk=topk,
        )
        if use_packed:
            down_input_scale = down_input_scale.transpose(-1, -2)
        return down_input, down_input_scale

    # Only explicit precision requests opt additional callers into this kernel;
    # the generic fused quantizer rounds its SiLU intermediates to BF16.
    if swiglu_limit is not None or swizzle or silu_mul_keep_fp32:
        assert N % 4 == 0 and G % 4 == 0 and D // 8 >= E, (
            "DSV4 JIT activation requires N % 4 == 0, G % 4 == 0 and "
            f"D // 8 >= num_experts, got N={N} G={G} D={D} E={E}"
        )
        packed_ue8m0 = deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0
        down_input = torch.empty(
            (E, N, D), device=hidden_states_device, dtype=torch.float8_e4m3fn
        )
        down_input_scale = torch.empty(
            (E, G // 4, N) if packed_ue8m0 else (E, N, G),
            device=hidden_states_device,
            dtype=torch.int32 if packed_ue8m0 else torch.float32,
        )
        silu_and_mul_masked_post_quant(
            gateup_output,
            down_input,
            down_input_scale,
            group_size,
            masked_m,
            scale_ue8m0=packed_ue8m0,
            topk=topk,
            transposed=packed_ue8m0,
            swiglu_limit=swiglu_limit,
            swizzle=swizzle,
        )
        if packed_ue8m0:
            down_input_scale = down_input_scale.transpose(-1, -2)
        return down_input, down_input_scale

    # Default plain-silu path: the unified JIT masked fused quant. It allocates
    # the outputs itself, with scales directly in the layout deep_gemm consumes
    # (packed-int32 col-major for UE8M0, TMA-aligned col-major fp32 otherwise),
    # so the caller's get_mn_major transform short-circuits.
    if expected_m is None:
        expected_m = ceil_div(num_real_tokens * topk, E) if num_real_tokens else None
    return per_token_group_quant(
        gateup_output,
        group_size=group_size,
        scale_ue8m0=deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0,
        fuse_silu_and_mul=True,
        masked_m=masked_m,
        expected_m=expected_m,
        column_major_scales=True,
    )


@triton.jit
def _situ_mul_quant_contig_kernel(
    g_ptr,  # [rows, 2N] bf16, non-interleaved [gate; up] halves
    q_ptr,  # [rows, N] fp8 out
    s_ptr,  # [rows, KG] fp32 scales out
    N,
    KG,
    situ_beta,
    situ_linear_beta,
    GROUP: tl.constexpr,
    KG_POW2: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    rows2d = tl.arange(0, KG_POW2)[:, None]
    cols = tl.arange(0, GROUP)[None, :]
    offs = rows2d * GROUP + cols
    mask = rows2d < KG
    gate = tl.load(g_ptr + row * 2 * N + offs, mask=mask, other=0.0).to(tl.float32)
    up = tl.load(g_ptr + row * 2 * N + N + offs, mask=mask, other=0.0).to(tl.float32)
    # tanh(x) == 2*sigmoid(2x) - 1 (avoids a libdevice dependency)
    gate_t = 2.0 * tl.sigmoid(2.0 * gate / situ_beta) - 1.0
    gate = situ_beta * gate_t * tl.sigmoid(gate)
    up_t = 2.0 * tl.sigmoid(2.0 * up / situ_linear_beta) - 1.0
    y = gate * situ_linear_beta * up_t
    amax = tl.clamp(tl.max(tl.abs(y), axis=1), min=1e-10, max=float("inf"))
    # Quantize with the power-of-two (UE8M0) scale the GEMM reads, not amax / 448.
    bits = (amax / 448.0).to(tl.int32, bitcast=True)
    exp = (bits >> 23) + ((bits & 0x7FFFFF) != 0).to(tl.int32)
    scale = (exp << 23).to(tl.float32, bitcast=True)
    q = (y / scale[:, None]).to(tl.float8e4nv)
    tl.store(q_ptr + row * N + offs, q, mask=mask)
    srow = tl.arange(0, KG_POW2)
    tl.store(s_ptr + row * KG + srow, scale, mask=srow < KG)


def _apply_swiglu_limit(
    gateup_output: torch.Tensor, swiglu_limit: float
) -> torch.Tensor:
    """Clamp the contiguous runner's owned GEMM workspace in place."""
    assert swiglu_limit == 10

    num_tokens, hidden_size_x2 = gateup_output.shape
    assert gateup_output.dtype == torch.bfloat16

    gate, up = torch.chunk(gateup_output, chunks=2, dim=-1)
    assert gate.shape == (num_tokens, hidden_size_x2 // 2)
    assert up.shape == (num_tokens, hidden_size_x2 // 2)

    # Both halves are views of a fresh GEMM output. Avoid separate clamped
    # copies and their concatenation: large compact prefills need that
    # headroom for the activation and down-projection workspaces.
    up.clamp_(min=-swiglu_limit, max=swiglu_limit)
    gate.clamp_(max=swiglu_limit)
    return gateup_output


@register_pre_permute("deepep_v2", "deep_gemm")
def pre_permute_deepep_v2_to_deep_gemm(
    dispatch_output: DeepEPv2DispatchOutput,
    quant_info: DeepGemmMoeQuantInfo,
    runner_config: MoeRunnerConfig,
    running_state: dict,
) -> DeepGemmRunnerInput:
    from sglang.kernels.ops.moe.ep_moe_kernels import (
        ep_scatter_from_psum,
        fill_m_indices_from_psum,
    )

    hidden_states = dispatch_output.hidden_states
    hidden_states_scale = dispatch_output.hidden_states_scale
    topk_ids = dispatch_output.topk_ids
    topk_weights = dispatch_output.topk_weights
    psum_num_recv_tokens_per_expert = dispatch_output.psum_num_recv_tokens_per_expert
    is_expanded = dispatch_output.is_expanded
    deepep_v2_use_masked = dispatch_output.use_masked_gemm
    deepep_v2_expected_m = dispatch_output.expected_m
    deepep_v2_masked_max_m = dispatch_output.masked_max_m
    deepep_v2_total_expanded = dispatch_output.total_expanded
    deepep_v2_expert_alignment = dispatch_output.expert_alignment
    is_fp8 = hidden_states_scale is not None
    if not is_fp8 and hidden_states.dtype != torch.bfloat16:
        raise RuntimeError(
            "DeepEP v2 -> DeepGEMM requires either FP8 dispatch output with "
            "activation scales or BF16 dispatch output, but the dispatch "
            f"output carried {hidden_states.dtype} without scales."
        )
    assert runner_config.activation == "silu"

    if is_expanded:
        if psum_num_recv_tokens_per_expert is None:
            raise RuntimeError(
                "DeepEP v2 requires the native expert prefix sums from the "
                "ElasticBuffer dispatch handle."
            )
        all_tokens = hidden_states.shape[0]
        running_state["all_tokens"] = all_tokens
        running_state["hidden_states_shape"] = hidden_states.shape
        running_state["hidden_states_device"] = hidden_states.device
        running_state["hidden_states_dtype"] = hidden_states.dtype
        running_state["topk_ids"] = None
        running_state["topk_weights"] = topk_weights
        running_state["deepep_v2_expanded"] = True

        if deepep_v2_use_masked:
            # masked_m bounds each expert independently of buffer capacity.
            from sglang.kernels.ops.moe.ep_moe_kernels import expand_to_masked_slab

            num_local_experts = psum_num_recv_tokens_per_expert.shape[0]
            input_tensor, input_tensor_scale, masked_m = expand_to_masked_slab(
                hidden_states,
                hidden_states_scale,
                psum_num_recv_tokens_per_expert,
                num_local_experts,
                deepep_v2_masked_max_m,
                deepep_v2_expert_alignment,
            )
            running_state["deepep_v2_masked"] = True
            running_state["deepep_v2_psum"] = psum_num_recv_tokens_per_expert
            running_state["deepep_v2_total_expanded"] = deepep_v2_total_expanded
            running_state["deepep_v2_expert_alignment"] = deepep_v2_expert_alignment
            return DeepGemmRunnerInput(
                hidden_states=input_tensor,
                hidden_states_scale=input_tensor_scale,
                use_masked_gemm=True,
                masked_m=masked_m,
                expected_m=deepep_v2_expected_m,
                activation_scale_block_size=(
                    dispatch_output.activation_scale_block_size
                ),
            )

        num_local_experts = psum_num_recv_tokens_per_expert.shape[0]
        m_indices = fill_m_indices_from_psum(
            psum_num_recv_tokens_per_expert,
            num_local_experts,
            all_tokens,
            deepep_v2_expert_alignment,
        )
        return DeepGemmRunnerInput(
            hidden_states=hidden_states,
            hidden_states_scale=hidden_states_scale,
            use_masked_gemm=False,
            m_indices=m_indices,
            activation_scale_block_size=dispatch_output.activation_scale_block_size,
        )

    all_tokens = int(psum_num_recv_tokens_per_expert[-1].item())
    K = hidden_states.shape[1]
    scale_block_size = dispatch_output.activation_scale_block_size
    running_state["all_tokens"] = all_tokens
    running_state["hidden_states_shape"] = hidden_states.shape
    running_state["hidden_states_device"] = hidden_states.device
    running_state["hidden_states_dtype"] = hidden_states.dtype
    running_state["topk_ids"] = topk_ids
    running_state["topk_weights"] = topk_weights

    input_tensor = torch.empty(
        (all_tokens, K), device=hidden_states.device, dtype=hidden_states.dtype
    )
    if not is_fp8:
        input_tensor_scale = None
    elif deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0:
        # Packed UE8M0 scales require zero padding lanes.
        input_tensor_scale = torch.zeros(
            (ceil_div(K // scale_block_size, 4), all_tokens),
            device=hidden_states.device,
            dtype=torch.int,
        ).transpose(0, 1)
    else:
        input_tensor_scale = torch.empty(
            (all_tokens, K // scale_block_size),
            device=hidden_states.device,
            dtype=torch.float32,
        )
    m_indices = torch.empty(all_tokens, device=hidden_states.device, dtype=torch.int32)
    output_index = torch.empty_like(topk_ids)
    # Contiguous psum already includes the 128-row expert alignment.
    expert_start_loc = torch.empty_like(psum_num_recv_tokens_per_expert)
    ep_scatter_from_psum(
        hidden_states,
        hidden_states_scale,
        topk_ids,
        psum_num_recv_tokens_per_expert,
        expert_start_loc,
        input_tensor,
        input_tensor_scale,
        m_indices,
        output_index,
        scale_ue8m0=deep_gemm_wrapper.DEEPGEMM_SCALE_UE8M0,
        quant_block_size=scale_block_size,
    )
    dispose_tensor(hidden_states)
    if hidden_states_scale is not None:
        dispose_tensor(hidden_states_scale)
    running_state["output_index"] = output_index

    return DeepGemmRunnerInput(
        hidden_states=input_tensor,
        hidden_states_scale=input_tensor_scale,
        use_masked_gemm=False,
        m_indices=m_indices,
        activation_scale_block_size=dispatch_output.activation_scale_block_size,
    )


@register_post_permute("deep_gemm", "deepep_v2")
def post_permute_deep_gemm_to_deepep_v2(
    runner_output: DeepGemmRunnerOutput,
    quant_info: DeepGemmMoeQuantInfo,
    runner_config: MoeRunnerConfig,
    running_state: dict,
) -> DeepEPv2CombineInput:
    from sglang.kernels.ops.moe.ep_moe_kernels import ep_gather
    from sglang.srt.layers.moe.token_dispatcher.base import RoutewiseLayout
    from sglang.srt.layers.moe.token_dispatcher.deepep_v2 import DeepEPv2CombineInput

    return_unweighted_routes = runner_config.no_combine
    if running_state.get("deepep_v2_expanded", False):
        hidden_states = runner_output.hidden_states
        topk_weights = running_state["topk_weights"]
        if running_state.get("deepep_v2_masked", False):
            # A routewise finalizer must run before router weighting. Preserve
            # one raw row per route and carry its 1-D weight to that finalizer.
            from sglang.kernels.ops.moe.ep_moe_kernels import masked_slab_to_expand

            output_capacity = running_state["deepep_v2_total_expanded"]
            if topk_weights.ndim != 1 or topk_weights.shape[0] < output_capacity:
                raise ValueError(
                    "DeepEP v2 expanded output exceeds router-weight capacity"
                )
            hidden_states = masked_slab_to_expand(
                hidden_states,
                running_state["deepep_v2_psum"],
                output_capacity,
                running_state["deepep_v2_expert_alignment"],
                topk_weights=None if return_unweighted_routes else topk_weights,
            )
            if not return_unweighted_routes:
                return DeepEPv2CombineInput(hidden_states, None)
            # Match the communication-capacity weights to the output slab.
            return DeepEPv2CombineInput(
                hidden_states=hidden_states,
                topk_weights=topk_weights[: hidden_states.shape[0]],
                routewise_layout=RoutewiseLayout.EXPANDED,
            )
        if return_unweighted_routes:
            return DeepEPv2CombineInput(
                hidden_states, topk_weights, RoutewiseLayout.EXPANDED
            )
        if topk_weights is not None and not running_state.get(
            "deepep_v2_weight_prefused", False
        ):
            # Expanded combine does not consume top-k weights;
            # skip when fold-into-scale already applied them before down_proj.
            # In-place with fp32 weights rounds once; casting the weights to
            # bf16 first costs measurable accuracy.
            hidden_states.mul_(topk_weights.unsqueeze(-1))
        return DeepEPv2CombineInput(hidden_states, None)

    hidden_states = runner_output.hidden_states
    topk_ids = running_state["topk_ids"]
    topk_weights = running_state["topk_weights"]
    output_index = running_state["output_index"]
    if return_unweighted_routes:
        # Restore the route dimension required by a routewise finalizer.
        # output_index maps each received token/expert slot back to the compact
        # expert-sorted DeepGEMM output; -1 denotes a non-local route.
        valid = output_index >= 0
        if hidden_states.shape[0] == 0:
            route_out = hidden_states.new_zeros(
                (*output_index.shape, hidden_states.shape[-1])
            )
        else:
            safe_output_index = output_index.clamp_min(0).to(torch.int64)
            route_out = hidden_states[safe_output_index]
            route_out.masked_fill_(~valid.unsqueeze(-1), 0)
        return DeepEPv2CombineInput(
            hidden_states=route_out,
            topk_weights=topk_weights,
            routewise_layout=RoutewiseLayout.TOKEN_TOPK,
        )
    gather_out = torch.empty(
        running_state["hidden_states_shape"],
        device=running_state["hidden_states_device"],
        dtype=torch.bfloat16,
    )
    ep_gather(hidden_states, topk_ids, topk_weights, output_index, gather_out)
    return DeepEPv2CombineInput(
        hidden_states=gather_out,
        topk_weights=topk_weights,
    )


@torch.compile(dynamic=True)
def _apply_oai_swiglu(
    gateup_output: torch.Tensor,
    gemm1_alpha: float,
    gemm1_clamp_limit: float,
    gate_up_interleaved: bool,
) -> torch.Tensor:
    """oai-swiglu activation used by MiniMax-M3 and gpt-oss.

        gate = clamp(g, max=L)
        up   = clamp(u, min=-L, max=L)
        out  = gate * sigmoid(gate * alpha) * (up + 1)

    Neither the JIT silu+mul(+quant) kernels nor _legacy_silu_and_mul carries
    alpha / L, so falling through to them silently computes plain silu(g)*u and
    corrupts every MoE output. Each runner branch must route through here
    whenever config.gemm1_alpha is set.

    Computed in fp32 to match the masked Triton kernel that serves the same
    activation on the standard / DeepEP-LL paths. Plain torch ops rather than
    the @torch.compile'd triton_utils twin, because prefill token counts vary
    and would retrigger compilation.
    """
    assert gateup_output.dtype == torch.bfloat16, (
        f"expected bf16 gateup_output, got {gateup_output.dtype}; the fp32 "
        "upcast below must copy, otherwise the in-place clamps would corrupt it"
    )

    if gate_up_interleaved:
        # gpt-oss packs w13 row-interleaved: [g0, u0, g1, u1, ...]
        gate = gateup_output[..., ::2].float()
        up = gateup_output[..., 1::2].float()
    else:
        # MiniMax-M3 uses two contiguous halves: [gate; up]
        N = gateup_output.shape[-1]
        gate = gateup_output[..., : N // 2].float()
        up = gateup_output[..., N // 2 :].float()

    gate = gate.clamp_(max=gemm1_clamp_limit)
    up = up.clamp_(min=-gemm1_clamp_limit, max=gemm1_clamp_limit)
    return (gate * torch.sigmoid(gate * gemm1_alpha) * (up + 1)).to(torch.bfloat16)
