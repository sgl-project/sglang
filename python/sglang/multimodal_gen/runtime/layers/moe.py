# Adapted from LingBot-Video (https://github.com/Robbyant/lingbot-video).
#
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import logging
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from sglang.kernels.ops.diffusion import LINGBOT_VIDEO_FUSED_MOE
from sglang.kernels.ops.diffusion.common.platform import (
    cuda_device_capability,
    is_cuda,
)

logger = logging.getLogger(__name__)

# Process-wide latches so unavailable backends are probed once instead of every step.
_primsts_bf16_unavailable = False
_primsts_perm_cache: dict[
    tuple[str, int, int],
    tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
] = {}
_flashinfer_permute_cache: dict[Any, Any] = {}


def _safe_tensor_version(tensor: torch.Tensor) -> int | None:
    if tensor.is_inference():
        return None
    return int(tensor._version)


def _tensor_sig(tensor: torch.Tensor) -> tuple[int, int | None, torch.device]:
    return (int(tensor.data_ptr()), _safe_tensor_version(tensor), tensor.device)


def _get_primsts_moe_ops():
    """Return ``(prims_ts_bf16_routed_moe, WeightLayout, ActivationType, fc_core)`` or ``None``."""
    global _primsts_bf16_unavailable
    if _primsts_bf16_unavailable:
        return None
    try:
        import flashinfer.fused_moe as fm
        import flashinfer.fused_moe.core as fc
        from flashinfer.prims_ts.utils import is_prims_ts_available
        from flashinfer.tllm_enums import ActivationType, WeightLayout

        if not is_prims_ts_available():
            _primsts_bf16_unavailable = True
            return None
        return fm.prims_ts_bf16_routed_moe, WeightLayout, ActivationType, fc
    except (ImportError, AttributeError, RuntimeError):
        _primsts_bf16_unavailable = True
        return None


def _get_primsts_permute_indices(
    fc_core: Any,
    device: torch.device,
    hidden_size: int,
    intermediate_size: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return cached ``(p1_from_gate_up, inv_p1_from_gate_up, p2, inv_p2)`` on ``device``."""
    key = (str(device), hidden_size, intermediate_size)
    cached = _primsts_perm_cache.get(key)
    if cached is not None:
        return cached

    epilogue_tile_m = 128
    # Build permutation indices from lightweight dummy 2D uint8 shapes (no GPU alloc needed).
    w1_dummy = torch.empty((2 * intermediate_size, hidden_size * 2), dtype=torch.uint8)
    w2_dummy = torch.empty((hidden_size, intermediate_size * 2), dtype=torch.uint8)
    p1 = fc_core._maybe_get_cached_w3_w1_permute_indices(
        _flashinfer_permute_cache,
        w1_dummy,
        epilogue_tile_m,
        is_gated_act_gemm=True,
    ).to(device)
    p2 = fc_core.get_w2_permute_indices_with_cache(
        _flashinfer_permute_cache,
        w2_dummy,
        epilogue_tile_m,
        is_gated_act_gemm=True,
    ).to(device)

    # LingBot stores w13_weight in [gate, up] order; TRTLLM/Prims-TS expects [up, gate]
    # prior to p1, so fold the half-swap directly into p1_from_gate_up.
    p1_gu = torch.where(
        p1 < intermediate_size, p1 + intermediate_size, p1 - intermediate_size
    )
    inv_p1_gu = torch.empty_like(p1_gu)
    inv_p1_gu[p1_gu] = torch.arange(p1_gu.numel(), device=device, dtype=p1_gu.dtype)
    inv_p2 = torch.empty_like(p2)
    inv_p2[p2] = torch.arange(p2.numel(), device=device, dtype=p2.dtype)

    res = (p1_gu, inv_p1_gu, p2, inv_p2)
    _primsts_perm_cache[key] = res
    return res


_PRIMSTS_SUPPORTED_SM = frozenset({(10, 0), (10, 3)})


def _is_sm100_or_sm103(device: torch.device) -> bool:
    return cuda_device_capability(device) in _PRIMSTS_SUPPORTED_SM


try:
    from sglang.kernels.ops.diffusion import (
        can_use_group_limited_topk as _can_use_group_limited_topk,
    )
    from sglang.kernels.ops.diffusion import (
        can_use_lingbot_router_triton as _can_use_lingbot_router_triton,
    )
    from sglang.kernels.ops.diffusion import (
        can_use_silu_mul_2arg as _can_use_silu_mul_2arg,
    )
    from sglang.kernels.ops.diffusion import (
        group_limited_topk as _fused_group_limited_topk,
    )
    from sglang.kernels.ops.diffusion import (
        lingbot_router_ozaki as _lingbot_router_ozaki,
    )
    from sglang.kernels.ops.diffusion import (
        lingbot_router_ozaki_packed as _lingbot_router_ozaki_packed,
    )
    from sglang.kernels.ops.diffusion import silu_mul_2arg as _silu_mul_2arg
    from sglang.kernels.ops.diffusion import (
        split_router_weight_bf16_ozaki as _split_router_weight_bf16_ozaki,
    )
except Exception:  # pragma: no cover - triton/kernel unavailable
    _can_use_group_limited_topk = None
    _can_use_lingbot_router_triton = None
    _can_use_silu_mul_2arg = None
    _fused_group_limited_topk = None
    _lingbot_router_ozaki = None
    _lingbot_router_ozaki_packed = None
    _silu_mul_2arg = None
    _split_router_weight_bf16_ozaki = None


class LingBotVideoMLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))

    def forward_fused_add(
        self, x: torch.Tensor, residual: torch.Tensor
    ) -> torch.Tensor:
        """Compute ``residual + self(x)`` with fused SiLU*mul and ``addmm`` epilogue.

        Guards strictly on plain ``nn.Linear`` ``down_proj`` without bias so
        dynamic LoRA wrappers are never bypassed.
        """
        gate = self.gate_proj(x)
        up = self.up_proj(x)
        if (
            _can_use_silu_mul_2arg is not None
            and _silu_mul_2arg is not None
            and _can_use_silu_mul_2arg(gate, up)
        ):
            act = _silu_mul_2arg(gate, up)
        else:
            act = F.silu(gate) * up

        down = self.down_proj
        if (
            is_cuda()
            and type(down) is nn.Linear
            and down.bias is None
            and residual.is_cuda
            and act.is_cuda
            and residual.dtype == act.dtype == down.weight.dtype
            and residual.shape[:-1] == act.shape[:-1]
            and residual.shape[-1] == down.weight.shape[0]
            and act.shape[-1] == down.weight.shape[1]
        ):
            out_shape = residual.shape
            res_2d = residual.reshape(-1, out_shape[-1])
            act_2d = act.reshape(-1, act.shape[-1])
            return torch.addmm(res_2d, act_2d, down.weight.t()).reshape(out_shape)

        return residual + down(act)


class LingBotVideoRouter(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        num_experts: int,
        top_k: int,
        score_func: str,
        norm_topk_prob: bool,
        n_group: int | None,
        topk_group: int | None,
        route_scale: float,
    ) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.score_func = score_func
        self.norm_topk_prob = norm_topk_prob
        self.n_group = n_group
        self.topk_group = topk_group
        self.route_scale = route_scale
        self.weight = nn.Parameter(torch.empty(num_experts, hidden_size))
        self.register_buffer(
            "e_score_correction_bias", torch.zeros(num_experts), persistent=True
        )
        self._ozaki_cache: (
            tuple[
                tuple[int, int | None, torch.device],
                tuple[torch.Tensor, torch.Tensor, torch.Tensor],
            ]
            | None
        ) = None

    def release_workspaces(self) -> None:
        self._ozaki_cache = None

    def _get_router_gemm_weight(
        self,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.weight.dtype == torch.bfloat16:
            return self.weight
        sig = _tensor_sig(self.weight)
        if self._ozaki_cache is not None and self._ozaki_cache[0] == sig:
            return self._ozaki_cache[1]
        splits = _split_router_weight_bf16_ozaki(self.weight)
        self._ozaki_cache = (sig, splits)
        return splits

    def can_use_ozaki_triton(self, tokens: torch.Tensor) -> bool:
        return (
            _can_use_lingbot_router_triton is not None
            and _split_router_weight_bf16_ozaki is not None
            and _lingbot_router_ozaki is not None
            and _lingbot_router_ozaki_packed is not None
            and _can_use_lingbot_router_triton(
                tokens,
                self.weight,
                self.e_score_correction_bias,
                score_func=self.score_func,
                n_group=self.n_group,
                topk_group=self.topk_group,
                top_k=self.top_k,
            )
        )

    def forward_ozaki_packed(self, tokens: torch.Tensor) -> torch.Tensor:
        return _lingbot_router_ozaki_packed(
            tokens,
            self._get_router_gemm_weight(),
            self.e_score_correction_bias,
            n_group=self.n_group,
            topk_group=self.topk_group,
            top_k=self.top_k,
            norm_topk_prob=self.norm_topk_prob,
            route_scale=self.route_scale,
        )

    def forward_ozaki(self, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return _lingbot_router_ozaki(
            tokens,
            self._get_router_gemm_weight(),
            self.e_score_correction_bias,
            n_group=self.n_group,
            topk_group=self.topk_group,
            top_k=self.top_k,
            norm_topk_prob=self.norm_topk_prob,
            route_scale=self.route_scale,
        )

    def _group_limited_topk(self, scores_for_choice: torch.Tensor) -> torch.Tensor:
        if (
            _can_use_group_limited_topk is not None
            and _fused_group_limited_topk is not None
            and self.n_group is not None
            and self.topk_group is not None
            and _can_use_group_limited_topk(
                scores_for_choice, self.n_group, self.topk_group, self.top_k
            )
        ):
            return _fused_group_limited_topk(
                scores_for_choice, self.n_group, self.topk_group, self.top_k
            )
        seq_len = scores_for_choice.shape[0]
        experts_per_group = self.num_experts // self.n_group
        grouped = scores_for_choice.view(seq_len, self.n_group, experts_per_group)
        group_scores = grouped.topk(2, dim=-1)[0].sum(dim=-1)
        group_idx = torch.topk(group_scores, k=self.topk_group, dim=-1, sorted=False)[1]
        group_mask = torch.zeros_like(group_scores)
        group_mask.scatter_(1, group_idx, 1)
        score_mask = (
            group_mask.unsqueeze(-1)
            .expand(seq_len, self.n_group, experts_per_group)
            .reshape(seq_len, -1)
        )
        masked = scores_for_choice.masked_fill(~score_mask.bool(), float("-inf"))
        return torch.topk(masked, k=self.top_k, dim=-1, sorted=False)[1]

    def forward(self, tokens: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        with torch.amp.autocast(tokens.device.type, enabled=False):
            logits = F.linear(tokens.float(), self.weight.float())
        if self.score_func == "softmax":
            scores = F.softmax(logits, dim=-1)
        else:
            scores = logits.sigmoid()
        scores_for_choice = scores + self.e_score_correction_bias.unsqueeze(0)
        if self.n_group is not None and self.n_group > 1:
            top_indices = self._group_limited_topk(scores_for_choice)
        else:
            top_indices = torch.topk(
                scores_for_choice, k=self.top_k, dim=-1, sorted=False
            )[1]
        top_scores = scores.gather(1, top_indices)
        if self.top_k > 1 and self.norm_topk_prob:
            top_scores = top_scores / (top_scores.sum(dim=-1, keepdim=True) + 1e-20)
        top_scores = top_scores * self.route_scale
        return top_indices, top_scores.to(tokens.dtype)


class LingBotVideoGroupedExperts(nn.Module):
    def __init__(
        self, num_experts: int, hidden_size: int, intermediate_size: int
    ) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.w13_weight = nn.Parameter(
            torch.empty(num_experts, 2 * intermediate_size, hidden_size)
        )
        self.w2 = nn.Parameter(torch.empty(num_experts, hidden_size, intermediate_size))


class LingBotVideoSparseMoeBlock(nn.Module):
    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        num_experts: int,
        top_k: int,
        score_func: str,
        norm_topk_prob: bool,
        n_group: int | None,
        topk_group: int | None,
        routed_scaling_factor: float,
        n_shared_experts: int | None,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_experts = num_experts
        self.top_k = top_k
        self.intermediate_size = intermediate_size
        self.router = LingBotVideoRouter(
            hidden_size,
            num_experts,
            top_k,
            score_func,
            norm_topk_prob,
            n_group,
            topk_group,
            routed_scaling_factor,
        )
        self.experts = LingBotVideoGroupedExperts(
            num_experts, hidden_size, intermediate_size
        )
        self.shared_experts: LingBotVideoMLP | None = None
        if n_shared_experts is not None and n_shared_experts > 0:
            self.shared_experts = LingBotVideoMLP(
                hidden_size, intermediate_size * n_shared_experts
            )
        self._runner_config = None
        self._triton_moe_ops = None
        self._empty_router_logits: dict[torch.device, torch.Tensor] = {}
        self._primsts_weights_packed = False
        self._primsts_weight_sig: (
            tuple[
                tuple[int, int | None, torch.device],
                tuple[int, int | None, torch.device],
            ]
            | None
        ) = None
        self._primsts_failed = False
        LINGBOT_VIDEO_FUSED_MOE.mark(self)

    def release_workspaces(self) -> None:
        self.router.release_workspaces()
        self._empty_router_logits.clear()

    def _weights_are_currently_packed(self) -> bool:
        if not self._primsts_weights_packed or self._primsts_weight_sig is None:
            return False
        w13 = self.experts.w13_weight
        w2 = self.experts.w2
        return (_tensor_sig(w13), _tensor_sig(w2)) == self._primsts_weight_sig

    def _ensure_raw_weights(self) -> None:
        """Restore ``w13_weight`` and ``w2`` to exact ``[gate, up]`` raw layout if packed."""
        if not self._primsts_weights_packed:
            return
        if not self._weights_are_currently_packed():
            # Underlying tensors were replaced externally (e.g. reload/offload/load_state_dict).
            self._primsts_weights_packed = False
            self._primsts_weight_sig = None
            return

        ops = _get_primsts_moe_ops()
        if ops is None:
            self._primsts_weights_packed = False
            self._primsts_weight_sig = None
            return
        _, _, _, fc_core = ops
        w13 = self.experts.w13_weight
        w2 = self.experts.w2
        device = w13.device
        e = self.num_experts
        h = self.hidden_size
        i = self.intermediate_size
        block_k = 128
        _, inv_p1_gu, _, inv_p2 = _get_primsts_permute_indices(fc_core, device, h, i)

        with torch.inference_mode(False), torch.no_grad():
            g1_u8 = (
                w13.data.contiguous()
                .view(torch.uint8)
                .view(e, (h * 2) // block_k, 2 * i, block_k)
            )
            w13_raw = (
                g1_u8.permute(0, 2, 1, 3)
                .reshape(e, 2 * i, h * 2)[:, inv_p1_gu, :]
                .contiguous()
                .view(torch.bfloat16)
            )
            g2_u8 = (
                w2.data.contiguous()
                .view(torch.uint8)
                .view(e, (i * 2) // block_k, h, block_k)
            )
            w2_raw = (
                g2_u8.permute(0, 2, 1, 3)
                .reshape(e, h, i * 2)[:, inv_p2, :]
                .contiguous()
                .view(torch.bfloat16)
            )
            w13.data = w13_raw
            w2.data = w2_raw

        self._primsts_weights_packed = False
        self._primsts_weight_sig = None

    def _ensure_primsts_weights(
        self, fc_core: Any
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return zero-copy ``BlockMajorK`` views of ``(w13_weight, w2)``, packing once in-place."""
        w13 = self.experts.w13_weight
        w2 = self.experts.w2
        e = self.num_experts
        h = self.hidden_size
        i = self.intermediate_size
        block_k = 128
        k1_blocks = (h * 2) // block_k
        k2_blocks = (i * 2) // block_k

        if not self._weights_are_currently_packed():
            device = w13.device
            p1_gu, _, p2, _ = _get_primsts_permute_indices(fc_core, device, h, i)
            with torch.inference_mode(False), torch.no_grad():
                w1_u8 = w13.data.contiguous().view(torch.uint8)
                g1 = (
                    w1_u8[:, p1_gu, :]
                    .view(e, 2 * i, k1_blocks, block_k)
                    .permute(0, 2, 1, 3)
                    .contiguous()
                    .view(torch.bfloat16)
                )
                w2_u8 = w2.data.contiguous().view(torch.uint8)
                g2 = (
                    w2_u8[:, p2, :]
                    .view(e, h, k2_blocks, block_k)
                    .permute(0, 2, 1, 3)
                    .contiguous()
                    .view(torch.bfloat16)
                )
                # Keep original parameter shapes intact while replacing storage (+0 MB persistent VRAM).
                w13.data = g1.view(e, 2 * i, h)
                w2.data = g2.view(e, h, i)

            self._primsts_weights_packed = True
            self._primsts_weight_sig = (_tensor_sig(w13), _tensor_sig(w2))

        g1_view = w13.data.view(e, k1_blocks, 2 * i, block_k // 2)
        g2_view = w2.data.view(e, k2_blocks, h, block_k // 2)
        return g1_view, g2_view

    def _apply(self, fn, recurse=True):
        # Ensure raw weight layout before any device/dtype transform (.to/.cpu/.cuda).
        self._ensure_raw_weights()
        self.router.release_workspaces()
        return super()._apply(fn, recurse=recurse)

    def _can_use_primsts_bf16_moe(self, tokens: torch.Tensor) -> bool:
        if self._primsts_failed:
            return False
        w13 = self.experts.w13_weight
        w2 = self.experts.w2
        return (
            tokens.is_cuda
            and w13.is_cuda
            and w2.is_cuda
            and tokens.device == w13.device == w2.device
            and tokens.dtype == torch.bfloat16
            and w13.dtype == torch.bfloat16
            and w2.dtype == torch.bfloat16
            and _is_sm100_or_sm103(tokens.device)
            and self.hidden_size >= 64
            and self.hidden_size % 64 == 0
            and self.intermediate_size >= 128
            and self.intermediate_size % 128 == 0
            and self.num_experts >= self.top_k >= 1
            and tokens.shape[0] > 0
            and _get_primsts_moe_ops() is not None
        )

    def _run_primsts_bf16_experts(
        self,
        tokens: torch.Tensor,
        packed_topk_ids: torch.Tensor,
    ) -> torch.Tensor:
        ops = _get_primsts_moe_ops()
        assert ops is not None
        prims_ts_bf16_routed_moe, WeightLayout, ActivationType, fc_core = ops
        g1, g2 = self._ensure_primsts_weights(fc_core)
        tokens_bf16 = tokens if tokens.is_contiguous() else tokens.contiguous()
        num_tokens = tokens_bf16.shape[0]
        # Fixed >=65536 power-of-2 bucket prevents re-tuning across slightly different
        # cond/uncond prompt lengths while scaling up cleanly for 720p/refiner shapes.
        tune_max_tokens = max(65536, 1 << (num_tokens - 1).bit_length())
        return prims_ts_bf16_routed_moe(
            topk_ids=packed_topk_ids,
            hidden_states=tokens_bf16,
            gemm1_weights=g1,
            gemm2_weights=g2,
            num_experts=self.num_experts,
            top_k=self.top_k,
            n_group=None,
            topk_group=None,
            intermediate_size=self.intermediate_size,
            local_expert_offset=0,
            local_num_experts=self.num_experts,
            routed_scaling_factor=None,
            routing_method_type=0,
            use_shuffled_weight=True,
            weight_layout=WeightLayout.BlockMajorK,
            do_finalize=True,
            enable_pdl=True,
            tune_max_num_tokens=tune_max_tokens,
            activation_type=ActivationType.Swiglu.value,
        )

    def _get_triton_moe_runner(self):
        if self._runner_config is None:
            from sglang.srt.layers.moe.moe_runner import MoeRunnerConfig
            from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe import (
                fused_experts,
            )
            from sglang.srt.layers.moe.topk import StandardTopKOutput

            # Router pre-scales the topk scores; fused_experts must not apply routed_scaling_factor.
            self._runner_config = MoeRunnerConfig(
                num_experts=self.num_experts,
                num_local_experts=self.num_experts,
                hidden_size=self.hidden_size,
                intermediate_size_per_partition=self.intermediate_size,
                top_k=self.top_k,
                activation="silu",
                is_gated=True,
                inplace=False,
                apply_router_weight_on_input=False,
                routed_scaling_factor=None,
                gate_up_interleaved=False,
            )
            self._triton_moe_ops = (fused_experts, StandardTopKOutput)
        return self._runner_config, self._triton_moe_ops

    def _run_sglang_triton_experts(
        self,
        tokens: torch.Tensor,
        top_scores: torch.Tensor,
        top_indices: torch.Tensor,
    ) -> torch.Tensor:
        self._ensure_raw_weights()
        runner_config, (fused_experts, StandardTopKOutput) = (
            self._get_triton_moe_runner()
        )
        router_logits = self._empty_router_logits.get(tokens.device)
        if router_logits is None:
            router_logits = torch.empty(0, device=tokens.device)
            self._empty_router_logits[tokens.device] = router_logits

        topk_output = StandardTopKOutput(
            topk_weights=top_scores.float(),
            topk_ids=top_indices.to(torch.int32),
            router_logits=router_logits,
        )
        tokens_bf16 = (
            tokens
            if tokens.dtype == torch.bfloat16 and tokens.is_contiguous()
            else tokens.contiguous().bfloat16()
        )
        w13 = self.experts.w13_weight
        w13_bf16 = w13 if w13.dtype == torch.bfloat16 else w13.bfloat16()
        w2 = self.experts.w2
        w2_bf16 = w2 if w2.dtype == torch.bfloat16 else w2.bfloat16()
        out = fused_experts(
            tokens_bf16,
            w13_bf16,
            w2_bf16,
            topk_output,
            runner_config,
        )
        return out if out.dtype == tokens.dtype else out.type_as(tokens)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        b = hidden_states.shape[0]
        tokens = hidden_states.reshape(-1, self.hidden_size)
        fused_enabled = LINGBOT_VIDEO_FUSED_MOE.is_enabled(self)

        if fused_enabled and self._can_use_primsts_bf16_moe(tokens):
            tokens_c = tokens if tokens.is_contiguous() else tokens.contiguous()
            use_ozaki = self.router.can_use_ozaki_triton(tokens_c)
            if use_ozaki:
                packed_topk_ids = self.router.forward_ozaki_packed(tokens_c)
            else:
                top_indices, top_scores = self.router(tokens_c)
                packed_topk_ids = (
                    (top_indices.to(torch.int32) << 16)
                    | top_scores.bfloat16().view(torch.uint16).to(torch.int32)
                ).contiguous()
            try:
                out = self._run_primsts_bf16_experts(tokens_c, packed_topk_ids)
                out = out.reshape(b, -1, self.hidden_size)
                if self.shared_experts is not None:
                    out = self.shared_experts.forward_fused_add(hidden_states, out)
                return out
            except Exception as exc:
                self._primsts_failed = True
                self._ensure_raw_weights()
                logger.warning(
                    "Disabling LingBot Video Prims-TS BF16 MoE fast path: %s", exc
                )

        if fused_enabled:
            tokens_c = tokens if tokens.is_contiguous() else tokens.contiguous()
            if self.router.can_use_ozaki_triton(tokens_c):
                top_indices, top_scores = self.router.forward_ozaki(tokens_c)
            else:
                top_indices, top_scores = self.router(tokens)
            out = self._run_sglang_triton_experts(tokens, top_scores, top_indices)
            out = out.reshape(b, -1, self.hidden_size)
            if self.shared_experts is not None:
                out = self.shared_experts.forward_fused_add(hidden_states, out)
            return out

        top_indices, top_scores = self.router(tokens)
        out = self._run_sglang_triton_experts(tokens, top_scores, top_indices)
        out = out.reshape(b, -1, self.hidden_size)
        if self.shared_experts is not None:
            out = out + self.shared_experts(hidden_states)
        return out
