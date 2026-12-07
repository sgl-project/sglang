# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import logging
from dataclasses import replace
from typing import TYPE_CHECKING, Any

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.moe import MoeRunner, MoeRunnerBackend, MoeRunnerConfig
from sglang.srt.layers.moe.utils import get_moe_weight_sizes
from sglang.srt.layers.quantization.quark.schemes import QuarkMoEScheme
from sglang.srt.layers.quantization.utils import all_close_1d
from sglang.srt.layers.utils.common import set_weight_attrs
from sglang.srt.utils import (
    is_gfx95_supported,
    is_gfx1250_supported,
    is_hip,
    round_up,
)
from sglang.srt.utils.aiter import use_aiter

if TYPE_CHECKING:
    from sglang.srt.layers.moe.token_dispatcher import (
        CombineInput,
        StandardDispatchOutput,
    )

logger = logging.getLogger(__name__)

_is_shuffle_moe_mxfp4 = is_gfx95_supported()

__all__ = ["QuarkW4A8MXFp4MoE"]

_is_hip = is_hip()
_use_aiter = use_aiter()
# gfx1250 (RDNA / gfx12): the aiter CK/ASM fused_moe MXFP4 W4A8 path produces
# incorrect results, so route through aiter's triton ``moe_gemm_a8w4`` kernel
# instead. This uses an unpadded, contraction-major weight layout (no aiter
# shuffle) prepared in ``process_weights_after_loading``.
_use_gfx1250_w4a8 = _is_hip and is_gfx1250_supported()
# Whether to use the aiter CK/ASM shuffled weight layout (gfx950 etc.). Disabled
# on gfx1250, which uses the triton moe_gemm_a8w4 layout.
_use_aiter_shuffle_layout = _use_aiter and not _use_gfx1250_w4a8
if _use_aiter and not _use_gfx1250_w4a8:
    from aiter.ops.shuffle import (
        shuffle_scale,
        shuffle_scale_a16w4,
        shuffle_weight,
        shuffle_weight_a16w4,
    )

OCP_MX_BLOCK_SIZE = 32

_warned_mori_full_recv = False


class QuarkW4A8MXFp4MoE(QuarkMoEScheme):
    """Quark MoE scheme for MXFP4 weights with static FP8 activations."""

    # gfx1250 routes inside apply_weights from the raw router logits (aiter
    # routing for gluon/triton, torch top-k for FlyDSL), so the model may bypass TopK.
    routes_from_router_logits = _use_gfx1250_w4a8

    def __init__(self, weight_config: dict[str, Any], input_config: dict[str, Any]):
        self.weight_quant = weight_config
        self.input_quant = input_config

        weight_qscheme = self.weight_quant.get("qscheme")
        input_qscheme = self.input_quant.get("qscheme")
        weight_dtype = self.weight_quant.get("dtype")
        input_dtype = self.input_quant.get("dtype")

        if not (
            weight_dtype == "fp4"
            and weight_qscheme == "per_group"
            and self.weight_quant.get("group_size") == OCP_MX_BLOCK_SIZE
            and not self.weight_quant.get("is_dynamic")
            and self.weight_quant.get("scale_format") == "e8m0"
        ):
            raise ValueError(
                "For W4A8 MXFP4-FP8 Fused MoE layers, weights must be "
                "static per-group FP4 with group_size=32 and e8m0 scales. "
                f"Found {self.weight_quant}."
            )

        if not (
            input_dtype in ("fp8_e4m3", "fp8_e4m3fn")
            and input_qscheme == "per_tensor"
            and not self.input_quant.get("is_dynamic")
        ):
            raise ValueError(
                "For W4A8 MXFP4-FP8 Fused MoE layers, activations must be "
                "static per-tensor fp8_e4m3/fp8_e4m3fn. "
                f"Found {self.input_quant}."
            )

        self.with_bias = False

    @classmethod
    def get_min_capability(cls) -> int:
        return 70

    def create_weights(
        self,
        layer: torch.nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        from sglang.srt.layers.moe.fused_moe_triton import FusedMoeWeightScaleSupported

        self.num_experts = num_experts
        self.with_bias = extra_weight_attrs.get("with_bias", False)
        if _use_aiter_shuffle_layout:
            intermediate_size_per_partition_after_pad = round_up(
                intermediate_size_per_partition, 256
            )
            hidden_size = round_up(hidden_size, 256)
            self.hidden_pad = hidden_size - layer.hidden_size
            self.intermediate_pad = (
                intermediate_size_per_partition_after_pad
                - layer.intermediate_size_per_partition
            )
        else:
            # Non-shuffled layout (gfx1250 triton moe_gemm_a8w4 path and the
            # generic non-aiter path): keep buffers unpadded so they match the
            # HF checkpoint shape exactly.
            intermediate_size_per_partition_after_pad = intermediate_size_per_partition
            self.hidden_pad = 0
            self.intermediate_pad = 0

        w13_up_dim, w2_down_dim, weight_padded = get_moe_weight_sizes(
            intermediate_size_per_partition_after_pad,
            is_aiter_moe=_use_aiter_shuffle_layout,
            is_concat=True,
            is_packed=True,
        )
        self.intermediate_size_per_partition = intermediate_size_per_partition_after_pad
        self.hidden_size = hidden_size

        # Add the quantization method used (per tensor/grouped/channel)
        # to ensure the weight scales are loaded in properly.
        extra_weight_attrs.update(
            {
                "quant_method": FusedMoeWeightScaleSupported.BLOCK.value,
                "weight_padded": weight_padded,
            },
        )

        weight_dtype = torch.uint8

        # WEIGHTS
        # MXFP4 weights are stored as uint8, with two FP4 values packed per
        # byte. The AITER path later views these buffers as float4_e2m1fn_x2.
        # Use ``zeros`` (not ``empty``) so the alignment padding (hidden
        # 2880->3072, intermediate 2880->3072 for GPT-OSS) dequantizes to
        # 0.0 if it ever reaches the matmul. The current AITER kernel
        # skips the padded tail via ``n_pad_zeros`` / ``k_pad_zeros`` so
        # this is defensive, but it matches ``Mxfp4MoEMethod``'s
        # convention for the same kernel.
        w13_weight = torch.nn.Parameter(
            torch.zeros(
                num_experts,
                w13_up_dim,
                hidden_size // 2,
                dtype=weight_dtype,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w13_weight", w13_weight)
        set_weight_attrs(w13_weight, extra_weight_attrs)

        w2_weight = torch.nn.Parameter(
            torch.zeros(
                num_experts,
                hidden_size,
                w2_down_dim,
                dtype=weight_dtype,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w2_weight", w2_weight)
        set_weight_attrs(w2_weight, extra_weight_attrs)

        w13_weight_bias = torch.nn.Parameter(
            torch.zeros(
                num_experts,
                w13_up_dim,
                dtype=torch.float32,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w13_weight_bias", w13_weight_bias)
        set_weight_attrs(w13_weight_bias, extra_weight_attrs)

        w2_weight_bias = torch.nn.Parameter(
            torch.zeros(num_experts, hidden_size, dtype=torch.float32),
            requires_grad=False,
        )
        layer.register_parameter("w2_weight_bias", w2_weight_bias)
        set_weight_attrs(w2_weight_bias, extra_weight_attrs)

        # WEIGHT_SCALES
        # MXFP4 uses one e8m0 scale per 32-value block. These scales are
        # loaded as uint8 and shuffled after loading for the kernel layout.
        w13_weight_scale = torch.nn.Parameter(
            torch.ones(
                num_experts,
                w13_up_dim,
                hidden_size // OCP_MX_BLOCK_SIZE,
                dtype=weight_dtype,
            ),
            requires_grad=False,
        )
        # 1. w2 scale is floor division of inter_dim by blockscale.
        # 2. w2 scale needs to scale up just as w2.
        # We combine 1. and 2. to keep the integer precision.
        w2_weight_scale = torch.nn.Parameter(
            torch.ones(
                num_experts,
                hidden_size,
                (w2_down_dim * 2) // OCP_MX_BLOCK_SIZE,
                dtype=weight_dtype,
            ),
            requires_grad=False,
        )
        set_weight_attrs(w2_weight_scale, extra_weight_attrs)
        set_weight_attrs(w13_weight_scale, extra_weight_attrs)

        layer.register_parameter("w13_weight_scale", w13_weight_scale)
        layer.register_parameter("w2_weight_scale", w2_weight_scale)

        # Add the quantization method used (per tensor/grouped/channel)
        # to ensure the activation scales are loaded in properly.
        extra_weight_attrs.update(
            {"quant_method": FusedMoeWeightScaleSupported.TENSOR.value}
        )

        # INPUT_SCALES
        # W4A8 checkpoints carry static per-tensor FP8 activation scales for
        # gate_up_proj and down_proj. These are separate from the MXFP4 weight
        # block scales above.
        w13_input_scale = torch.nn.Parameter(
            torch.ones(num_experts, dtype=torch.float32),
            requires_grad=False,
        )
        w2_input_scale = torch.nn.Parameter(
            torch.ones(num_experts, dtype=torch.float32),
            requires_grad=False,
        )
        layer.register_parameter("w13_input_scale", w13_input_scale)
        layer.register_parameter("w2_input_scale", w2_input_scale)
        set_weight_attrs(w13_input_scale, extra_weight_attrs)
        set_weight_attrs(w2_input_scale, extra_weight_attrs)

    def _process_weights_gfx1250(self, layer: torch.nn.Module) -> None:
        """gfx1250: reshape MXFP4 W4A8 weights into the contraction-major,
        gate/up-interleaved layout consumed by aiter's triton ``moe_gemm_a8w4``
        (no CK/ASM shuffle)."""
        from sglang.srt.layers.moe.fused_moe_triton.aiter_mxfp4_w4a8_moe import (
            FLYDSL_ENABLED,
            build_ep_expert_map,
            prepare_w4a8_gfx1250_flydsl_weights,
            prepare_w4a8_gfx1250_weights,
        )

        self.ep_expert_map = None
        self.num_local_experts = layer.w13_weight.shape[0]
        if getattr(layer, "moe_ep_size", 1) > 1:
            if getattr(layer, "num_fused_shared_experts", 0):
                raise NotImplementedError(
                    "gfx1250 W4A8 MoE does not support fused shared experts with EP."
                )
            self.ep_expert_map = build_ep_expert_map(
                num_experts=layer.num_experts,
                num_local_experts=self.num_local_experts,
                ep_rank=layer._expert_storage_rank,
                device=layer.w13_weight.device,
            )

        # FlyDSL's grouped MoE has no expert-parallel form here: EP keeps the
        # triton path.
        self.flydsl_weights = None
        if FLYDSL_ENABLED and self.ep_expert_map is None:
            from sglang.srt.runtime_context import get_context, get_exec

            # Weight-prep tests run before server config is published.
            # A published server with CPU offload is refused: flydsl_weights
            # keeps the GPU buffers the offloader tries to free.
            if (
                get_context().is_config_namespace_published("exec")
                and get_exec().offload.cpu_offload_gb > 0
            ):
                raise ValueError(
                    "SGLANG_GFX1250_W4A8_FLYDSL=1 does not support "
                    "--cpu-offload-gb > 0: cached FlyDSL/Gluon weight views "
                    "retain GPU storage and defeat CPU offload. Set "
                    "SGLANG_GFX1250_W4A8_FLYDSL=0 or disable CPU offload."
                )
            fw = prepare_w4a8_gfx1250_flydsl_weights(
                layer.w13_weight.data,
                layer.w13_weight_scale.data,
                layer.w13_weight_bias.data,
                layer.w2_weight.data,
                layer.w2_weight_scale.data,
                layer.w2_weight_bias.data,
            )
            # One copy: the parameters are FlyDSL's buffers; the gluon views
            # in self.flydsl_weights share their storage.
            layer.w13_weight = torch.nn.Parameter(fw.w13, requires_grad=False)
            layer.w13_weight_scale = torch.nn.Parameter(
                fw.w13_scale, requires_grad=False
            )
            layer.w13_weight_bias = torch.nn.Parameter(fw.w13_bias, requires_grad=False)
            layer.w2_weight = torch.nn.Parameter(fw.w2, requires_grad=False)
            layer.w2_weight_scale = torch.nn.Parameter(fw.w2_scale, requires_grad=False)
            layer.w2_weight_bias = torch.nn.Parameter(fw.w2_bias, requires_grad=False)
            self.flydsl_weights = fw
        else:
            (
                w13_weight,
                w13_weight_scale,
                w13_weight_bias,
                w2_weight,
                w2_weight_scale,
                w2_weight_bias,
            ) = prepare_w4a8_gfx1250_weights(
                layer.w13_weight.data,
                layer.w13_weight_scale.data,
                layer.w13_weight_bias.data,
                layer.w2_weight.data,
                layer.w2_weight_scale.data,
                layer.w2_weight_bias.data,
            )

            layer.w13_weight = torch.nn.Parameter(w13_weight, requires_grad=False)
            layer.w13_weight_scale = torch.nn.Parameter(
                w13_weight_scale, requires_grad=False
            )
            layer.w13_weight_bias = torch.nn.Parameter(
                w13_weight_bias, requires_grad=False
            )
            layer.w2_weight = torch.nn.Parameter(w2_weight, requires_grad=False)
            layer.w2_weight_scale = torch.nn.Parameter(
                w2_weight_scale, requires_grad=False
            )
            layer.w2_weight_bias = torch.nn.Parameter(
                w2_weight_bias, requires_grad=False
            )

        # Static FP8 MoE kernels consume a single activation scale. Use the
        # maximum if expert-local checkpoint scales differ.
        if layer.w13_input_scale is None or layer.w2_input_scale is None:
            raise ValueError("W4A8 MXFP4-FP8 MoE requires static input scales.")
        if not all_close_1d(layer.w13_input_scale) or not all_close_1d(
            layer.w2_input_scale
        ):
            logger.warning(
                "Found input_scales that are not equal for W4A8 MXFP4-FP8 "
                "MoE layer. Using the maximum across experts for each layer."
            )
        layer.w13_input_scale = torch.nn.Parameter(
            layer.w13_input_scale.max().to(torch.float32), requires_grad=False
        )
        layer.w2_input_scale = torch.nn.Parameter(
            layer.w2_input_scale.max().to(torch.float32), requires_grad=False
        )

        from sglang.srt.layers.moe.utils import get_moe_a2a_backend

        if hasattr(layer, "dispatcher") and get_moe_a2a_backend().is_mori():
            self._check_mori_config()
            # Settle MORI's wire dtypes now: no MoE numerics reported = BF16
            # dispatch; the combine dtype is BF16 too (checked above).
            layer.dispatcher.set_quant_config({})

    def _check_mori_config(self) -> None:
        """Refuse, at load time, the MORI configurations _apply_gfx1250_mori was
        not validated for (validated: EPv1, normal mode, IntraNode, BF16 both
        ways, expert parallelism)."""
        from sglang.srt.layers.moe.utils import get_deepep_mode, get_moe_a2a_backend
        from sglang.srt.utils import get_bool_env_var

        what = "gfx1250 W4A8 MoE with MORI"
        if self.ep_expert_map is None:
            raise NotImplementedError(f"{what} needs expert parallelism (--ep-size > 1)")
        for name in ("SGLANG_MORI_DISPATCH_DTYPE", "SGLANG_MORI_COMBINE_DTYPE"):
            value = getattr(envs, name).get().strip().lower()
            if value not in ("", "auto", "bf16"):
                # Dispatch: the experts quantize the received rows with the
                # static FP8 input scale themselves. Combine: not validated.
                raise NotImplementedError(f"{what} takes BF16 only; got {name}={value}")
        from sglang.srt.runtime_context import get_parallel

        # MORI EPv1 takes its IntraNode kernels up to 8 EP ranks and the
        # inter-node kernels above that (moriep.py); only IntraNode is validated.
        if get_parallel().moe_ep_size > 8:
            raise NotImplementedError(
                f"{what} is validated with MORI's IntraNode kernels only "
                "(EP size <= 8); got EP size "
                f"{get_parallel().moe_ep_size}"
            )
        if get_moe_a2a_backend().is_mori_epv2():
            raise NotImplementedError(
                f"{what} is validated on MORI EPv1 only; unset SGLANG_MORI_EP_V2"
            )
        if get_deepep_mode().enable_low_latency() or get_bool_env_var(
            "MORI_ENABLE_SDMA", "false"
        ):
            raise NotImplementedError(
                f"{what} is validated with --deepep-mode normal and without "
                "MORI_ENABLE_SDMA only"
            )

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if _use_gfx1250_w4a8:
            self._process_weights_gfx1250(layer)
            return
        # Mirror native MXFP4 post-load shuffling. The default
        # `SGLANG_USE_AITER_MOE_GU_ITLV=1` path uses the gate-up-aware
        # a16w4 layout; the `=0` fallback keeps the separated gate/up layout.
        # The Quark loader (`_load_quark_experts_weights` in
        # `python/sglang/srt/models/gpt_oss.py`) already writes the
        # SEPARATED-layout `[g0..g_{N-1}, u0..u_{N-1}]` buffer per expert,
        # which is exactly the starting state the native path is in after
        # its post-load `.view(e, n//2, 2, k).permute(0, 2, 1, 3)` step.
        if envs.SGLANG_USE_AITER_MOE_GU_ITLV.get():
            if _is_shuffle_moe_mxfp4:
                layer.w13_weight.data = shuffle_weight_a16w4(
                    layer.w13_weight.contiguous(), 16, True
                )
                layer.w2_weight.data = shuffle_weight_a16w4(
                    layer.w2_weight.contiguous(), 16, False
                )
                layer.w13_weight.is_shuffled = True
                layer.w2_weight.is_shuffled = True
            shuffled_w13_scale = shuffle_scale_a16w4(
                layer.w13_weight_scale.view(-1, layer.w13_weight_scale.shape[-1]),
                self.num_experts,
                True,
            )
            shuffled_w2_scale = shuffle_scale_a16w4(
                layer.w2_weight_scale.view(-1, layer.w2_weight_scale.shape[-1]),
                self.num_experts,
                False,
            )
        else:
            if _is_shuffle_moe_mxfp4:
                layer.w13_weight.data = shuffle_weight(
                    layer.w13_weight.contiguous(),
                    is_guinterleave=False,
                    gate_up=True,
                )
                layer.w2_weight.data = shuffle_weight(
                    layer.w2_weight.contiguous(),
                    is_guinterleave=False,
                    gate_up=False,
                )
                layer.w13_weight.is_shuffled = True
                layer.w2_weight.is_shuffled = True
            shuffled_w13_scale = shuffle_scale(
                layer.w13_weight_scale.view(-1, layer.w13_weight_scale.shape[-1]),
                experts_cnt=self.num_experts,
                is_guinterleave=False,
                gate_up=True,
            )
            shuffled_w2_scale = shuffle_scale(
                layer.w2_weight_scale.view(-1, layer.w2_weight_scale.shape[-1]),
                experts_cnt=self.num_experts,
                is_guinterleave=False,
                gate_up=False,
            )

        layer.w13_weight_scale = torch.nn.Parameter(
            shuffled_w13_scale, requires_grad=False
        )
        layer.w2_weight_scale = torch.nn.Parameter(
            shuffled_w2_scale, requires_grad=False
        )

        # Static FP8 MoE kernels consume a single activation scale. Use the
        # maximum if expert-local checkpoint scales differ.
        if layer.w13_input_scale is None or layer.w2_input_scale is None:
            raise ValueError("W4A8 MXFP4-FP8 MoE requires static input scales.")
        if not all_close_1d(layer.w13_input_scale) or not all_close_1d(
            layer.w2_input_scale
        ):
            logger.warning(
                "Found input_scales that are not equal for W4A8 MXFP4-FP8 "
                "MoE layer. Using the maximum across experts for each layer."
            )
        layer.w13_input_scale = torch.nn.Parameter(
            layer.w13_input_scale.max().to(torch.float32), requires_grad=False
        )
        layer.w2_input_scale = torch.nn.Parameter(
            layer.w2_input_scale.max().to(torch.float32), requires_grad=False
        )

        if hasattr(layer, "dispatcher"):
            from sglang.srt.layers.moe.moe_runner.aiter import AiterQuantType
            from sglang.srt.layers.moe.token_dispatcher.base import (
                build_dispatcher_quant_config,
            )

            # Weights are stored as torch.uint8 but semantically MXFP4
            layer.dispatcher.set_quant_config(
                build_dispatcher_quant_config(
                    layer, torch.float4_e2m1fn_x2, AiterQuantType.PER_1X32
                )
            )

    def create_moe_runner(
        self, layer: torch.nn.Module, moe_runner_config: MoeRunnerConfig
    ):
        from sglang.srt.layers.moe.utils import (
            get_moe_a2a_backend,
            get_moe_runner_backend,
        )

        self.moe_runner_config = moe_runner_config
        if _use_gfx1250_w4a8:
            # gfx1250 bypasses the MoeRunner and calls aiter's triton
            # moe_gemm_a8w4 directly in ``apply_weights``.
            return
        moe_runner_backend = get_moe_runner_backend()
        if _use_aiter and get_moe_a2a_backend().supports_aiter():
            moe_runner_backend = MoeRunnerBackend.AITER

        if moe_runner_backend.is_aiter():
            # MXFP4 hard-codes Swiglu in the AITER kernel path.
            self.runner = MoeRunner(
                moe_runner_backend, replace(moe_runner_config, activation="swiglu")
            )
        else:
            raise NotImplementedError(
                "QuarkW4A8MXFp4MoE is currently only supported with AITER."
            )

    def _apply_gfx1250_mori(self, layer: torch.nn.Module, dispatch_output) -> CombineInput:
        """gfx1250 experts on rows MORI EP dispatched to this rank.

        MORI delivers each token once per destination rank with its full top-k
        routing (GLOBAL expert ids, fp32 weights); rows from the received count
        on are stale. The experts compute the router-weighted sum over this
        rank's experts per received row, and MORI's combine (no weights) adds
        the ranks' partial sums back onto the source tokens.
        """
        from sglang.srt.layers.moe.fused_moe_triton.aiter_mxfp4_w4a8_moe import (
            aiter_w4a8_gfx1250_forward,
        )
        from sglang.srt.layers.moe.token_dispatcher import DispatchOutputChecker
        from sglang.srt.layers.moe.token_dispatcher.moriep import (
            MoriEPLLCombineInput,
            MoriEPNormalCombineInput,
        )

        if dispatch_output.hidden_states_scale is not None or (
            dispatch_output.hidden_states.dtype != torch.bfloat16
        ):
            raise NotImplementedError(
                "gfx1250 W4A8 MoE takes BF16 MORI dispatch only (it quantizes with "
                "the static FP8 input scale); got "
                f"{dispatch_output.hidden_states.dtype} with "
                f"{'a' if dispatch_output.hidden_states_scale is not None else 'no'} "
                "scale. Unset SGLANG_MORI_DISPATCH_DTYPE."
            )
        cfg = self.moe_runner_config
        if cfg.apply_router_weight_on_input:
            raise NotImplementedError(
                "gfx1250 W4A8 MoE with MORI: apply_router_weight_on_input"
            )

        x = dispatch_output.hidden_states
        topk_ids = dispatch_output.topk_ids
        topk_weights = dispatch_output.topk_weights
        # The dispatcher's logical receive cap (SGLANG_MORI_RECV_BOUND or
        # SGLANG_MORI_MOE_MAX_INPUT_TOKENS): combine reads only the received
        # rows, so the rows past the cap need no output. A manual cap must cover
        # every received row (the dispatcher's contract): combine reads that many.
        recv_cap = dispatch_output.recv_cap
        global _warned_mori_full_recv
        if recv_cap == 0 and not _warned_mori_full_recv:
            _warned_mori_full_recv = True
            logger.warning(
                "gfx1250 W4A8 MoE with MORI runs on MORI's whole receive buffer "
                f"({x.shape[0]} rows): no receive cap for this batch. "
                + (
                    "SGLANG_MORI_RECV_BOUND is set but gave no cap (TBO, tp != ep, "
                    "attention CP, unknown DP rows, or the batch fills the buffer)."
                    if envs.SGLANG_MORI_RECV_BOUND.get()
                    else "Set SGLANG_MORI_RECV_BOUND=1 or "
                    "SGLANG_MORI_MOE_MAX_INPUT_TOKENS."
                )
            )
        if 0 < recv_cap < x.shape[0]:
            x = x[:recv_cap]
            topk_ids = topk_ids[:recv_cap]
            topk_weights = topk_weights[:recv_cap]
        if x.shape[-1] != self.hidden_size:
            x = x[..., : self.hidden_size]

        alpha = cfg.gemm1_alpha if cfg.gemm1_alpha is not None else 1.702
        limit = cfg.gemm1_clamp_limit or cfg.swiglu_limit or 7.0
        output = aiter_w4a8_gfx1250_forward(
            hidden_states=x,
            router_logits=None,
            topk=topk_ids.shape[-1],
            w13_weight=layer.w13_weight,
            w13_weight_scale=layer.w13_weight_scale,
            w13_weight_bias=layer.w13_weight_bias,
            a13_scale=layer.w13_input_scale,
            w2_weight=layer.w2_weight,
            w2_weight_scale=layer.w2_weight_scale,
            w2_weight_bias=layer.w2_weight_bias,
            a2_scale=layer.w2_input_scale,
            gemm1_alpha=alpha,
            gemm1_limit=limit,
            expert_map=self.ep_expert_map,
            num_local_experts=self.num_local_experts,
            dispatched=(
                topk_ids,
                topk_weights,
                dispatch_output.num_recv_tokens_per_expert,
            ),
        )
        combine_cls = (
            MoriEPLLCombineInput
            if DispatchOutputChecker.format_is_deepep_ll(dispatch_output)
            else MoriEPNormalCombineInput
        )
        return combine_cls(
            hidden_states=output,
            topk_ids=dispatch_output.origin_topk_ids,
            topk_weights=dispatch_output.origin_topk_weights,
        )

    def apply_weights(
        self,
        layer: torch.nn.Module,
        dispatch_output: StandardDispatchOutput,
    ) -> CombineInput:
        if _use_gfx1250_w4a8:
            from sglang.srt.layers.moe.fused_moe_triton.aiter_mxfp4_w4a8_moe import (
                FLYDSL_MIN_TOKENS,
                aiter_w4a8_gfx1250_flydsl_forward,
                aiter_w4a8_gfx1250_forward,
            )
            from sglang.srt.layers.moe.token_dispatcher import StandardCombineInput
            from sglang.srt.layers.moe.topk import TopKOutputChecker

            # MORI's dispatch outputs (normal and low latency) carry the source
            # routing for combine: moe_runner/aiter.py _is_mori_dispatch_output.
            if hasattr(dispatch_output, "origin_topk_ids"):
                return self._apply_gfx1250_mori(layer, dispatch_output)

            topk_output = dispatch_output.topk_output
            if TopKOutputChecker.format_is_bypassed(topk_output):
                router_logits = topk_output.router_logits
                top_k = topk_output.topk_config.top_k
            else:
                _, topk_ids, router_logits = topk_output
                top_k = topk_ids.shape[-1]
            x = dispatch_output.hidden_states
            if x.shape[-1] != self.hidden_size:
                x = x[..., : self.hidden_size]

            cfg = self.moe_runner_config
            alpha = cfg.gemm1_alpha if cfg.gemm1_alpha is not None else 1.702
            limit = cfg.gemm1_clamp_limit or cfg.swiglu_limit or 7.0

            fw = self.flydsl_weights
            if (
                fw is not None
                and x.shape[0] >= FLYDSL_MIN_TOKENS
                and not cfg.apply_router_weight_on_input
            ):
                output = aiter_w4a8_gfx1250_flydsl_forward(
                    hidden_states=x,
                    router_logits=router_logits,
                    topk=top_k,
                    weights=fw,
                    gemm1_limit=limit,
                    renormalize=True,
                )
                return StandardCombineInput(hidden_states=output)

            if fw is not None:
                # Gluon over zero-copy views of FlyDSL's weights.
                weights = dict(
                    w13_weight=fw.gluon_w13,
                    w13_weight_scale=fw.gluon_w13_scale,
                    w13_weight_bias=fw.gluon_w13_bias,
                    w2_weight=fw.gluon_w2,
                    w2_weight_scale=fw.gluon_w2_scale,
                    w2_weight_bias=fw.gluon_w2_bias,
                    backend="gluon",
                    preshuffled=True,
                    swizzle_mx_scale="GFX1250_SCALE",
                    pad_hidden_to=fw.gluon_hidden,
                )
            else:
                weights = dict(
                    w13_weight=layer.w13_weight,
                    w13_weight_scale=layer.w13_weight_scale,
                    w13_weight_bias=layer.w13_weight_bias,
                    w2_weight=layer.w2_weight,
                    w2_weight_scale=layer.w2_weight_scale,
                    w2_weight_bias=layer.w2_weight_bias,
                )
            output = aiter_w4a8_gfx1250_forward(
                hidden_states=x,
                router_logits=router_logits,
                topk=top_k,
                a13_scale=layer.w13_input_scale,
                a2_scale=layer.w2_input_scale,
                gemm1_alpha=alpha,
                gemm1_limit=limit,
                renormalize=True,
                apply_router_weight_on_input=cfg.apply_router_weight_on_input,
                expert_map=self.ep_expert_map,
                num_local_experts=self.num_local_experts,
                **weights,
            )
            return StandardCombineInput(hidden_states=output)

        from sglang.srt.layers.moe.moe_runner.aiter import (
            AiterMoeQuantInfo,
            AiterQuantType,
        )

        if hasattr(torch, "float4_e2m1fn_x2"):
            w13_weight = layer.w13_weight.view(torch.float4_e2m1fn_x2)
            w2_weight = layer.w2_weight.view(torch.float4_e2m1fn_x2)
        else:
            w13_weight = layer.w13_weight
            w2_weight = layer.w2_weight

        if hasattr(layer.w13_weight, "is_shuffled"):
            w13_weight.is_shuffled = True
            w2_weight.is_shuffled = True

        x_padded = torch.nn.functional.pad(
            dispatch_output.hidden_states,
            (0, self.hidden_pad),
            mode="constant",
            value=0.0,
        )
        quant_info = AiterMoeQuantInfo(
            w13_weight=w13_weight,
            w2_weight=w2_weight,
            quant_type=AiterQuantType.PER_1X32,
            w13_scale=layer.w13_weight_scale,
            w2_scale=layer.w2_weight_scale,
            a13_scale=layer.w13_input_scale,
            a2_scale=layer.w2_input_scale,
            b13=layer.w13_weight_bias,
            b2=layer.w2_weight_bias,
            expert_mask=layer.dispatcher.expert_mask_gpu,
            doweight_stage1=self.moe_runner_config.apply_router_weight_on_input,
            hidden_pad=self.hidden_pad,
            intermediate_pad=self.intermediate_pad,
            # gpt-oss populates `gemm1_clamp_limit` (renamed in
            # `models/gpt_oss.py` from `config.swiglu_limit`); DSv4 populates
            # `swiglu_limit` directly. Accept either so the AITER `gate_mode`
            # + `swiglu_limit` dispatch block in `moe_runner/aiter.py` (gated
            # on `quant_info.swiglu_limit > 0`) is actually entered for both
            # families. Mirrors the same fix PR #27201 applied to the native
            # `Mxfp4MoEMethod.apply` path.
            swiglu_limit=(
                self.moe_runner_config.gemm1_clamp_limit
                or self.moe_runner_config.swiglu_limit
                or 0.0
            ),
        )
        return self.runner.run(
            dispatch_output._replace(hidden_states=x_padded), quant_info
        )
