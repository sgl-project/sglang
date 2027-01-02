# SPDX-License-Identifier: Apache-2.0
"""Adapters that reuse SGLang's SRT NPU quantization methods for MAGI-2.

MAGI-2 predates the diffusion ``LinearBase`` and SRT ``FusedMoE`` wrappers, so
its modality-packed dense layers and rank-local experts cannot consume a normal
quantization config directly.  These small shims expose the exact layer surface
expected by the existing NPU methods while keeping MAGI-2's loading and modality
dispatch unchanged.
"""

from __future__ import annotations

import re
import time
from collections.abc import Callable
from types import SimpleNamespace

import torch
from torch import nn

from sglang.kernels.ops.diffusion import npu_combine_routes
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)


_MXFP8 = "mxfp8"
_MXFP4 = "mxfp4_npu"


def _npu_device() -> torch.device:
    return torch.device(f"npu:{torch.npu.current_device()}")


def _quant_ops():
    from sgl_kernel_npu.operators import quant

    return quant


def _pair(scale: torch.Tensor) -> torch.Tensor:
    """``[.., K//32]`` -> ``[.., K//64, 2]``. A free view."""
    shape = scale.shape
    return scale.view(*shape[:-1], shape[-1] // 2, 2)


def _quantize(weight: torch.Tensor, scheme: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Dense MX tables for a BF16 ``weight``: ``(payload, flat E8M0 scales)``.

    Same quantization op as SRT's online paths, minus its device-only layout
    step. Current builds return paired scales ``[.., K//64, 2]``; flatten them
    so the registered table is the checkpoint layout.
    """
    weight = weight.detach().to(_npu_device(), torch.bfloat16)
    if scheme == _MXFP8:
        payload, scale = _quant_ops().dynamic_mx_quant(
            weight, dst_type=torch.float8_e4m3fn
        )
    elif scheme == _MXFP4:
        from sglang.srt.hardware_backend.npu.quantization.dtype_utils import (
            _get_float4_e2m1fn_x2_dtype,
        )

        fp4 = _get_float4_e2m1fn_x2_dtype()
        if fp4 is None:
            raise RuntimeError(f"MAGI-2 {scheme} requires NPU FP4 support.")
        payload, scale = _quant_ops().dynamic_mx_quant(
            weight,
            dst_type=fp4,
            round_mode="rint",
            scale_alg=2,
            dst_type_max=7.25,
        )
        payload = payload.view(torch.uint8)
    else:
        raise ValueError(f"Unsupported MAGI-2 NPU scheme {scheme!r}")
    if scale.dim() == weight.dim() + 1:
        scale = scale.flatten(-2)
    return payload.contiguous(), scale.contiguous()


class Magi2NpuQuantLinear(nn.Module):
    """One modality slice prepared and executed by an existing SRT linear method."""

    def __init__(self, weight: torch.Tensor, scheme: str, *, tables=None) -> None:
        super().__init__()
        self.out_features = weight.shape[0]
        self.scheme = scheme
        self.dense_tables = tables is not None
        if self.dense_tables:
            payload, scale = tables
            self.weight = nn.Parameter(payload, requires_grad=False)
            self.weight_scale = nn.Parameter(scale, requires_grad=False)
            self.quant_method = _linear_method(scheme)
            return
        self.weight = nn.Parameter(weight.detach().contiguous(), requires_grad=False)
        if scheme == "mxfp8":
            from sglang.srt.hardware_backend.npu.quantization.linear_method_npu import (
                NPUMXFP8LinearMethod,
            )

            self.quant_method = NPUMXFP8LinearMethod()
        elif scheme == "mxfp4_npu":
            from sglang.srt.hardware_backend.npu.quantization.linear_method_npu import (
                NPUSingleLevelMXFP4LinearMethod,
            )

            self.quant_method = NPUSingleLevelMXFP4LinearMethod()
        else:
            raise ValueError(f"Unsupported MAGI-2 NPU linear scheme {scheme!r}")
        self.quant_method.process_weights_after_loading(self)
        if scheme == "mxfp8":
            # Keep dense row-major parameters for the offloader. Recreate
            # the paired transpose views expected by SRT only at execution.
            for name in ("weight", "weight_scale_inv"):
                table = getattr(self, name).transpose(0, 1).contiguous()
                setattr(self, name, nn.Parameter(table, requires_grad=False))

    def _kernel_layer(self, device: torch.device) -> SimpleNamespace:
        weight, scale = self.weight.to(device), self.weight_scale.to(device)
        if self.scheme == _MXFP4:
            # [in//2, out] and [in//64, out, 2].
            return SimpleNamespace(
                weight=weight.transpose(0, 1),
                weight_scale=_pair(scale).transpose(-3, -2),
            )
        # MXFP8: SRT pairs the scales (padding an odd final block) and
        # transposes both, then reads `weight_scale_inv`.
        if scale.shape[-1] % 2:
            scale = torch.nn.functional.pad(scale, (0, 1))
        return SimpleNamespace(
            weight=weight.transpose(0, 1),
            weight_scale_inv=_pair(scale).transpose(0, 1),
        )

    def forward(
        self, x: torch.Tensor | tuple[torch.Tensor, torch.Tensor]
    ) -> torch.Tensor:
        if isinstance(x, tuple):
            qx, xs = x
            if qx.numel() == 0:
                return qx.new_empty(
                    (*qx.shape[:-1], self.out_features), dtype=torch.bfloat16
                )
            layer = self
            if self.dense_tables:
                layer = self._kernel_layer(qx.device)
            elif self.scheme == "mxfp8":
                layer = SimpleNamespace(
                    weight=self.weight.transpose(0, 1),
                    weight_scale_inv=self.weight_scale_inv.transpose(0, 1),
                )
            return self.quant_method.apply(layer, (qx, xs), None)
        if x.numel() == 0:
            return x.new_empty((*x.shape[:-1], self.out_features))
        layer = self
        if self.dense_tables:
            layer = self._kernel_layer(x.device)
        elif self.scheme == "mxfp8":
            layer = SimpleNamespace(
                weight=self.weight.transpose(0, 1),
                weight_scale_inv=self.weight_scale_inv.transpose(0, 1),
            )
        out = self.quant_method.apply(layer, x.contiguous(), None)
        logger.info_once(
            "[magi2] %s projection executed via %s",
            self.scheme,
            type(self.quant_method).__name__,
        )
        return out


def _linear_method(scheme: str):
    from sglang.srt.hardware_backend.npu.quantization.linear_method_npu import (
        NPUMXFP8LinearMethod,
        NPUSingleLevelMXFP4LinearMethod,
    )

    if scheme == _MXFP8:
        return NPUMXFP8LinearMethod()
    if scheme == _MXFP4:
        return NPUSingleLevelMXFP4LinearMethod()
    raise ValueError(f"Unsupported MAGI-2 NPU linear scheme {scheme!r}")


class Magi2NpuSrtMoE(nn.Module):
    """Rank-local MAGI-2 experts prepared by the standard NPU SRT MoE methods."""

    def __init__(
        self,
        w13: torch.Tensor,
        w2: torch.Tensor,
        scheme: str,
        *,
        activate: Callable[[torch.Tensor], torch.Tensor],
        offload: bool = False,
        tables=None,
        projection_schemes=None,
    ) -> None:
        super().__init__()
        if w13.shape[-1] % 64 or w2.shape[-1] % 64:
            raise ValueError("MAGI-2 MX experts require paired 32-element scales")
        if projection_schemes is not None and (tables is not None or scheme != _MXFP8):
            raise ValueError(
                "Projection-specific MXFP4 requires online MXFP8 quantization"
            )
        from sglang.multimodal_gen.runtime.models.dits.magi2_npu import (
            _mh_ops,
            pack_w13,
        )

        self.activate = activate
        self.scheme = scheme
        self.projection_schemes = projection_schemes or (scheme, scheme)
        self.w13_kernel = _moe_kernel("w13", self.projection_schemes[0])
        self.w2_kernel = _moe_kernel("w2", self.projection_schemes[1])
        self.mh_w4a4 = (
            self.projection_schemes == (_MXFP4, _MXFP4)
            and tuple(w13.shape) == (256, 4096, 512)
            and tuple(w2.shape) == (256, 512, 2048)
            and _mh_ops("w4a4") is not None
        )
        self.dense_tables = (
            tables is not None or projection_schemes is not None or self.mh_w4a4
        )
        self.chunk_rows = 4096
        self.offload = offload
        self._mh_w8a8_prepacked = False
        self._mh_w13_scales: tuple[torch.Tensor, torch.Tensor] | None = None
        self.mx_activation = self.projection_schemes[1] == _MXFP8
        self.hidden_size = w13.shape[-1]
        self.intermediate_size = w2.shape[-1]
        if self.dense_tables:
            self.mh_packed = self.host_layout = False
            for prefix, weight, weight_scheme in zip(
                ("w13", "w2"), (w13, w2), self.projection_schemes
            ):
                payload, scale = (
                    _quantize(weight, weight_scheme)
                    if tables is None
                    else tables[prefix]
                )
                if self.mh_w4a4:
                    # MindIE consumes K-packed bytes and flat E8M0 rows, not NZ.
                    payload, scale = payload.view(torch.uint8), scale.view(torch.uint8)
                    if prefix == "w13":
                        payload, scale = (
                            t.unflatten(1, (-1, 2)).movedim(2, 0).contiguous()
                            for t in (payload, scale)
                        )
                setattr(
                    self, f"{prefix}_weight", nn.Parameter(payload, requires_grad=False)
                )
                setattr(
                    self,
                    f"{prefix}_weight_scale",
                    nn.Parameter(scale, requires_grad=False),
                )
            # Keep packed bytes on the host. A permanently resident head can
            # prepare the SRT layout once, including the FP4 format cast.
            if not self.mh_w4a4 and projection_schemes is not None and not offload:
                self._prepare_tables(self, self.w13_weight.device)
                self.dense_tables = False
            return
        self.w13_weight = nn.Parameter(w13.detach(), requires_grad=False)
        self.w2_weight = nn.Parameter(w2.detach(), requires_grad=False)

        # CPU offload cannot transfer a transposed FRACTAL_NZ view.
        self.mh_packed = (
            scheme == "mxfp8"
            and tuple(w13.shape) == (256, 4096, 512)
            and _mh_ops("w8a8") is not None
        )
        layout = {"use_nz": False} if scheme == "mxfp8" else {}
        self.w13_kernel.process_weights_after_loading(self, "w13", **layout)
        self.w2_kernel.process_weights_after_loading(self, "w2", **layout)
        self.host_layout = offload and scheme == "mxfp8" and not self.mh_packed
        if self.host_layout:
            # Let the layerwise manager pack both tables into its contiguous
            # transfer buffers. Restore SRT's transpose flags after prefetch.
            for prefix in ("w13", "w2"):
                for suffix in ("weight", "weight_scale"):
                    name = f"{prefix}_{suffix}"
                    table = getattr(self, name).transpose(1, 2).contiguous()
                    setattr(self, name, nn.Parameter(table, requires_grad=False))
        if self.mh_packed:
            # Replace the interleaved buffers, keeping a single offloadable copy.
            self.scale_dtype = self.w13_weight_scale.dtype
            self.w13_weight = nn.Parameter(
                pack_w13(self.w13_weight), requires_grad=False
            )
            self.w13_weight_scale = nn.Parameter(
                pack_w13(self.w13_weight_scale), requires_grad=False
            )

    def _prepare_tables(self, layer: nn.Module, device: torch.device) -> None:
        """Prepare each projection independently, preserving its payload and scale layouts."""
        for prefix, scheme, kernel in zip(
            ("w13", "w2"), self.projection_schemes, (self.w13_kernel, self.w2_kernel)
        ):
            weight = getattr(self, f"{prefix}_weight").to(device)
            scale = getattr(self, f"{prefix}_weight_scale").to(device)
            if self.mh_w4a4 and prefix == "w13":
                # Restore the interleaved gate/up rows only on grouped fallback.
                weight, scale = (
                    t.movedim(0, 2).contiguous().flatten(1, 2) for t in (weight, scale)
                )
            if scheme == _MXFP8:
                weight = weight.transpose(1, 2)
                scale = _pair(scale).transpose(1, 2)
            layer.register_parameter(
                f"{prefix}_weight", nn.Parameter(weight, requires_grad=False)
            )
            layer.register_parameter(
                f"{prefix}_weight_scale", nn.Parameter(scale, requires_grad=False)
            )
            if scheme != _MXFP8:
                # Keep the device-only layout out of host-backed checkpoints.
                kernel.process_weights_after_loading(layer, prefix)

    def _kernel_layer(self, device: torch.device) -> nn.Module:
        layer = nn.Module()
        self._prepare_tables(layer, device)
        return layer

    def forward(
        self, tokens: torch.Tensor, ids: torch.Tensor, topk_weights: torch.Tensor
    ) -> torch.Tensor:
        if self.mh_w4a4 or self.mh_packed:
            from sglang.multimodal_gen.runtime.models.dits.magi2_npu import try_mhmoe

            if not self.mh_w4a4 and self._mh_w8a8_prepacked:
                result = try_mhmoe(
                    tokens,
                    ids,
                    topk_weights,
                    self.w13_weight,
                    self.w2_weight,
                    (self._mh_w13_scales, self.w2_weight_scale),
                    kind="w8a8",
                    prepacked=True,
                )
            else:
                result = try_mhmoe(
                    tokens,
                    ids,
                    topk_weights,
                    self.w13_weight,
                    self.w2_weight,
                    (self.w13_weight_scale, self.w2_weight_scale),
                    kind="w4a4" if self.mh_w4a4 else "w8a8",
                )
                if (
                    result is not None
                    and not self.mh_w4a4
                    and self.mh_packed
                    and not self.offload
                    and not self.host_layout
                    and not self.dense_tables
                    and self.w2_weight.device.type == "npu"
                ):
                    self.w2_weight.data = (
                        self.w2_weight.data.transpose(1, 2)
                        .contiguous()
                        .view(torch.uint8)
                    )
                    self.w2_weight_scale.data = (
                        self.w2_weight_scale.data.transpose(1, 2)
                        .flatten(-2)
                        .contiguous()
                        .view(torch.uint8)
                    )
                    self._mh_w13_scales = self.w13_weight_scale.flatten(-2).unbind(0)
                    self._mh_w8a8_prepacked = True
            if result is not None:
                return result

        from sglang.srt.hardware_backend.npu.moe.routing import npu_moe_init_routing

        kernel_layer = self
        if self.host_layout:
            kernel_layer = SimpleNamespace(
                **{
                    name: getattr(self, name).transpose(1, 2)
                    for name in (
                        "w13_weight",
                        "w13_weight_scale",
                        "w2_weight",
                        "w2_weight_scale",
                    )
                }
            )
        elif self.dense_tables:
            kernel_layer = self._kernel_layer(tokens.device)
        first = kernel_layer
        if self.mh_packed:
            from sglang.multimodal_gen.runtime.models.dits.magi2_npu import (
                unpack_w13,
            )

            # A build may expose the wrappers but lack the device kernel.
            # Restore SRT transpose views only for this native invocation.
            first = SimpleNamespace(
                w13_weight=unpack_w13(self.w13_weight, torch.float8_e4m3fn),
                w13_weight_scale=unpack_w13(self.w13_weight_scale, self.scale_dtype),
            )
        logger.info_once(
            "[magi2] native grouped matmul w13=%s w2=%s chunk_rows=%d",
            *self.projection_schemes,
            self.chunk_rows,
        )
        result = torch.empty_like(tokens)
        # Match the BF16 path's bounded routing expansion and avoid retaining a
        # full video-grid top-k permutation at once.
        for start in range(0, tokens.shape[0], self.chunk_rows):
            rows = slice(start, start + self.chunk_rows)
            local_ids = ids[rows].to(torch.int32).contiguous()
            routed = npu_moe_init_routing(
                tokens[rows].bfloat16().contiguous(),
                local_ids,
                first.w13_weight.shape[0],
                quant_mode=-1,
                active_num=local_ids.numel(),
            )
            gate_up = self.w13_kernel.apply(
                first,
                routed.hidden_states,
                routed.expert_tokens,
                pertoken_scale=routed.scale,
                output_dtype=tokens.dtype,
                weight_prefix="w13",
                group_list_type=1,
            )
            scale = None
            activated = self.activate(gate_up)
            del gate_up
            if self.mx_activation:
                from sgl_kernel_npu.operators.quant import dynamic_mx_quant

                activated, scale = dynamic_mx_quant(
                    activated.contiguous(), dst_type=torch.float8_e4m3fn
                )
                scale = scale.reshape(activated.shape[0], activated.shape[1] // 64, 2)
            down = self.w2_kernel.apply(
                kernel_layer,
                activated,
                routed.expert_tokens,
                pertoken_scale=scale,
                output_dtype=tokens.dtype,
                weight_prefix="w2",
                group_list_type=1,
            )
            result[rows] = npu_combine_routes(
                down, routed.expanded_row_idx, topk_weights[rows]
            )
            del routed, activated, down, scale
        return result


def _moe_kernel(prefix: str, scheme: str):
    from sglang.srt.hardware_backend.npu.quantization.moe_methods import (
        NPUMXFP8MoEMethod,
        NPUW4A4MXFP4MoEMethod,
    )

    if scheme == _MXFP8:
        return NPUMXFP8MoEMethod(prefix)
    if scheme == _MXFP4:
        return NPUW4A4MXFP4MoEMethod(prefix, use_fused_gmm1=False)
    raise ValueError(f"Unsupported MAGI-2 NPU MoE scheme {scheme!r}")


class Magi2NpuHeadExperts(nn.Module):
    """Bound weight conversion and routing to one Base head (256 experts)."""

    def __init__(
        self,
        experts,
        scheme,
        device,
        destination,
        *,
        activate,
        stage_block=False,
        tables=None,
        projection_schemes=None,
    ):
        super().__init__()
        if tables is not None and projection_schemes is not None:
            raise ValueError("Projection-specific MXFP4 requires online quantization")
        self.scheme = scheme
        self.per_head = experts.num_experts_per_head
        self.heads = nn.ModuleList()
        for index in range(experts.num_heads):
            gate_up, down = experts.head_weights(index)
            if tables is None:
                head = Magi2NpuSrtMoE(
                    gate_up.to(device),
                    down.to(device),
                    scheme,
                    activate=activate,
                    offload=destination.type == "cpu",
                    projection_schemes=projection_schemes,
                )
            else:
                rows = slice(index * self.per_head, (index + 1) * self.per_head)
                local = {
                    key: (weight[rows], scale[rows])
                    for key, (weight, scale) in tables.items()
                }
                head = Magi2NpuSrtMoE(
                    gate_up, down, scheme, activate=activate, tables=local
                )
            self.heads.append(head if stage_block else head.to(destination))

    def forward(self, tokens, ids, weights):
        if len(self.heads) == 1:
            return self.heads[0](tokens, ids, weights)
        result = torch.empty_like(tokens)
        for index, head in enumerate(self.heads):
            rows = slice(index, None, len(self.heads))
            result[rows] = head(
                tokens[rows], ids[rows] - index * self.per_head, weights[rows]
            )
        return result


# FP32-by-design layers: routing, hyper-connections, adapters, sinks, norms.
_FP32_NAME_MARKS = ("router", "mhc", "adapter", "sinks", "norm", "expert_bias")


def _select_expert_blocks(spec: str, moe_layers: list[int]) -> frozenset[int]:
    """Select all blocks, a count in MAGI-2 order, or explicit MoE block IDs."""
    if not spec:
        return frozenset(moe_layers)
    if spec.isdecimal():
        count = int(spec)
        if not 0 < count <= len(moe_layers):
            raise ValueError(
                f"SGLANG_MAGI2_EXPERT_MXFP4 expects 1..{len(moe_layers)} MoE blocks, got {count}"
            )
        # Preserve the block order used for partial MAGI-2 quantization.
        middle = len(moe_layers) / 2
        ranked = sorted(moe_layers, key=lambda i: abs(i + 0.5 - middle))
        return frozenset(ranked[:count])

    blocks = set()
    for part in re.split(r"[,;]", spec):
        match = re.fullmatch(r"([0-9]+)(?:-([0-9]+))?", part)
        if not match:
            raise ValueError(f"Invalid SGLANG_MAGI2_EXPERT_MXFP4 block range {part!r}")
        first = int(match[1])
        last = int(match[2] or match[1])
        selected = {i for i in moe_layers if first <= i <= last}
        if not selected or len(selected) != last - first + 1:
            raise ValueError(
                f"Invalid SGLANG_MAGI2_EXPERT_MXFP4 MoE block range {part!r}"
            )
        blocks.update(selected)
    return frozenset(blocks)


def expert_projection_schemes(policy: str) -> tuple[str, str] | None:
    """W4A4 expert projections and MXFP8 modality linears."""
    if policy == "off":
        return None
    if policy == "gate_up":
        return "mxfp4_npu", "mxfp8"
    if policy == "gate_up_down":
        return "mxfp4_npu", "mxfp4_npu"
    raise ValueError("SGLANG_MAGI2_EXPERT_MXFP4 expects off, gate_up or gate_up_down")


class Magi2NpuQuantizer:
    """Convert one block at a time, independently of its final residency."""

    def __init__(
        self,
        scheme: str,
        model_name: str,
        destination: torch.device,
        *,
        policy: str = "off",
    ):
        from sglang.multimodal_gen.runtime.distributed import get_local_torch_device
        from sglang.multimodal_gen.runtime.platforms import current_platform
        from sglang.srt.hardware_backend.npu.utils import is_ascend_950

        if scheme not in ("mxfp8", "mxfp4_npu"):
            raise ValueError(f"Unknown MAGI-2 NPU quantization {scheme!r}")
        if not current_platform.is_npu() or not is_ascend_950():
            raise ValueError(f"MAGI-2 --quantization {scheme} requires Ascend 950")
        self.compute_device = get_local_torch_device()
        self.scheme = scheme
        self.expert_policy, sep, self.block_spec = policy.partition(":")
        if sep and (not self.block_spec or self.expert_policy == "off"):
            raise ValueError(f"Invalid SGLANG_MAGI2_EXPERT_MXFP4 policy {policy!r}")
        self.expert_schemes = expert_projection_schemes(self.expert_policy)
        if self.expert_schemes is not None and self.scheme != "mxfp8":
            raise ValueError(
                "Projection-specific MXFP4 requires --quantization mxfp8 "
                "and MXFP8 shared/modality linears"
            )
        self.w4a4_blocks: frozenset[int] = frozenset()
        self.model_name = model_name
        self.destination = destination
        self.experts = self.linears = 0
        self.w4a4_experts = 0
        self.before = self.after = 0
        self.stage_in = self.stage_out = 0.0
        logger.info(
            "[magi2] %s online quantization requested=%s, destination=%s",
            model_name,
            scheme,
            destination,
        )

    def configure_w4a4_blocks(self, moe_layers: list[int]) -> None:
        """Resolve the online expert policy before loading any block."""
        if self.expert_schemes is None:
            return
        self.w4a4_blocks = _select_expert_blocks(self.block_spec, moe_layers)
        logger.info(
            "[magi2] %s routed experts in %d/%d MoE blocks: %s",
            "W4A4"
            if self.expert_policy == "gate_up_down"
            else "W4A4 gate/up, W8A8 down",
            len(self.w4a4_blocks),
            len(moe_layers),
            sorted(self.w4a4_blocks),
        )

    @torch.no_grad()
    def convert(
        self,
        block: nn.Module,
        *,
        stage_block: bool = False,
        keep_on_device: bool = False,
        already_staged: bool = False,
    ) -> None:
        from sglang.multimodal_gen.runtime.models.dits.magi2_layers import (
            Magi2ModalityLinear,
            swiglu7_interleaved,
        )
        from sglang.multimodal_gen.runtime.models.dits.magi2_moe import (
            Magi2MultiHeadExperts,
        )

        destination = self.compute_device if keep_on_device else self.destination
        block_staged = (
            stage_block and self.scheme == "mxfp8" and self.destination.type == "cpu"
        )
        if block_staged and not already_staged:
            started = time.perf_counter()
            block.to(self.compute_device)
            self.stage_in += time.perf_counter() - started
        for name, module in list(block.named_modules()):
            if isinstance(module, Magi2MultiHeadExperts):
                if module._npu_srt_moe is not None:
                    continue
            elif isinstance(module, Magi2ModalityLinear):
                if (
                    module._npu_quant_scheme is not None
                    or any(mark in name for mark in _FP32_NAME_MARKS)
                    or module.weight.dtype == torch.float32
                ):
                    continue
            else:
                continue

            self.before += sum(p.nbytes for p in module.parameters())
            if isinstance(module, Magi2MultiHeadExperts):
                expert_schemes = (
                    self.expert_schemes if block.layer_idx in self.w4a4_blocks else None
                )
                module._prepare_to_quantize()
                module._npu_srt_moe = Magi2NpuHeadExperts(
                    module,
                    self.scheme,
                    self.compute_device,
                    destination,
                    activate=swiglu7_interleaved,
                    stage_block=block_staged,
                    projection_schemes=expert_schemes,
                )
                module._maybe_release_bf16_weights(True)
                self.experts += 1
                self.w4a4_experts += expert_schemes is not None
            else:
                module.to(self.compute_device)
                module.quantize_npu(self.scheme, release_bf16=True)
                self.linears += 1
            if not block_staged:
                module.to(destination)
            self.after += sum(p.nbytes for p in module.parameters())
        if block_staged and not keep_on_device:
            started = time.perf_counter()
            block.to(destination)
            self.stage_out += time.perf_counter() - started

    def finish(self) -> dict[str, object]:
        if self.stage_in or self.stage_out:
            logger.info(
                "[magi2] staged transfer calls in convert (wall seconds): "
                "stage_in=%.3f stage_out=%.3f",
                self.stage_in,
                self.stage_out,
            )
        if not self.experts and not self.linears:
            raise RuntimeError(
                f"MAGI-2 {self.model_name} requested {self.scheme} but converted no weights"
            )
        if self.expert_schemes is not None:
            logger.info(
                "[magi2] expert-only MXFP4 applied to %d/%d expert modules "
                "(w13=%s w2=%s)",
                self.w4a4_experts,
                self.experts,
                *self.expert_schemes,
            )
        logger.info(
            "[magi2] %s online quantization applied=%s, expert modules=%d, "
            "modality linears=%d, converted weights %.2f -> %.2f GiB/rank, destination=%s",
            self.model_name,
            self.scheme,
            self.experts,
            self.linears,
            self.before / (1 << 30),
            self.after / (1 << 30),
            self.destination,
        )
        return {
            "applied": True,
            "experts": self.experts,
            "modality_linears": self.linears,
            "expert_projection_schemes": self.expert_schemes,
            "w4a4_expert_modules": self.w4a4_experts,
            "gib_saved": (self.before - self.after) / (1 << 30),
        }
