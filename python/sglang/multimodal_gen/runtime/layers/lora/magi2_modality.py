# SPDX-License-Identifier: Apache-2.0
"""LoRA adapter wrapper for MAGI-2's non-expert ``Magi2ModalityLinear`` layers."""

from __future__ import annotations

import torch
from torch import nn
from torch.distributed.tensor import DTensor

from sglang.multimodal_gen.runtime.layers.lora.linear import (
    BaseLayerWithLoRA,
    _add_lora_delta_in_gemm,
    _can_add_lora_delta_in_gemm,
    _compute_lora_delta,
    _lora_compute_dtype,
)
from sglang.multimodal_gen.runtime.models.dits.magi2_layers import (
    Magi2ModalityLinear,
    _single_modality_id,
    modality_runs,
)


def has_active_lora_delta(module: nn.Module) -> bool:
    """True when ``module`` adds an unmerged LoRA delta or output offset in forward."""
    return isinstance(module, BaseLayerWithLoRA) and module.lora_active


def validate_magi2_non_expert_lora_layers(layer_names: list[str]) -> None:
    """Reject LoRA targets inside MAGI-2 MoE expert/router submodules."""
    unsupported = [name for name in layer_names if ".moe_mlp." in name]
    if unsupported:
        examples = ", ".join(unsupported[:4])
        raise ValueError(
            "MAGI-2 LoRA supports non-expert layers only; unsupported expert/router "
            f"target(s): {examples}"
        )


def prepare_magi2_lora_adapter(
    model: nn.Module, adapter: dict[str, torch.Tensor]
) -> dict[str, torch.Tensor]:
    """Validate normalized LoRA targets before loading into a MAGI-2 DiT."""
    layer_names = sorted(
        {
            key.rsplit(".", 1)[0]
            for key in adapter
            if key.endswith((".lora_A", ".lora_B", ".lora_output_offset"))
        }
    )
    model.validate_lora_layers(layer_names)
    return adapter


def _resolve_modality_runs(
    modality_ids: torch.Tensor | None, rows: int
) -> list[tuple[int, int, int]]:
    if modality_ids is None:
        raise ValueError("modality_ids is required when num_modality > 1")
    if modality_ids.numel() == 1:
        return [(0, rows, _single_modality_id(modality_ids))]
    return modality_runs(modality_ids)


class Magi2ModalityLinearWithLoRA(BaseLayerWithLoRA):
    """LoRA wrapper for ``Magi2ModalityLinear`` (both shared and per-modality).

    Supports:
    - Merged and dynamic (unmerged) execution, including multi-LoRA and
      ``runtime_lora_scale``.
    - Standard 2-D PEFT LoRAs (``A: [r, in]``, ``B: [num_modality * out, r]``)
      and per-modality 3-D LoRAs (``A: [num_modality, r, in]``,
      ``B: [num_modality, out, r]``).
    - Dynamic-only execution when the underlying ``Magi2ModalityLinear`` is
      FP8/NPU-quantized or has released its BF16 weights.
    - Exact tensor-parallel slicing matching ``Magi2BaseDiTLoader``'s
      ``_tp_projections`` layout (row-parallel and multi-section column-parallel).
    - Safe coordination with ``_Attention``'s in-place QKV subgroup permutation
      and ROCm's lazy ``_w_bf16x3`` split cache on weight mutation.
    """

    base_layer: Magi2ModalityLinear

    @property
    def in_features(self) -> int:
        return self.base_layer.in_features

    @property
    def out_features(self) -> int:
        return self.base_layer.out_features

    @property
    def num_modality(self) -> int:
        return self.base_layer.num_modality

    @property
    def _w_fp8(self):
        return self.base_layer._w_fp8

    @property
    def _w_bf16_modalities(self):
        return self.base_layer._w_bf16_modalities

    @property
    def _w8a16_bypass_modalities(self):
        return self.base_layer._w8a16_bypass_modalities

    @property
    def _w_bf16x3(self):
        return self.base_layer._w_bf16x3

    def _can_run_fp8(self, x: torch.Tensor) -> bool:
        return self.base_layer._can_run_fp8(x)

    def _can_run_bf16x3(self, x: torch.Tensor) -> bool:
        return self.base_layer._can_run_bf16x3(x)

    def _scaled_mm_block(self, *args, **kwargs) -> torch.Tensor:
        return self.base_layer._scaled_mm_block(*args, **kwargs)

    def _w8a16_block(self, *args, **kwargs) -> torch.Tensor:
        return self.base_layer._w8a16_block(*args, **kwargs)

    def clear_quant_cache(self) -> None:
        self.base_layer.clear_quant_cache()

    def refresh_bf16x3_cache(self) -> None:
        self.base_layer.refresh_bf16x3_cache()

    def quantize_fp8(self, *args, **kwargs) -> None:
        self.base_layer.quantize_fp8(*args, **kwargs)

    def offload_derived_weights_to_pinned_cpu(self) -> None:
        self.base_layer.offload_derived_weights_to_pinned_cpu()

    def release_workspaces(self) -> None:
        self.base_layer.release_workspaces()

    @property
    def can_merge_base_weight(self) -> bool:
        base = self.base_layer
        if base._w_fp8 is not None or base._npu_quant_scheme is not None:
            return False
        if base.weight.numel() == 0:
            return False
        if base.weight.numel() == 1:
            packed = getattr(base, "_packed_weight_cpu", None)
            if packed is None or packed.numel() <= 1:
                return False
        return super().can_merge_base_weight

    def _prepare_for_base_weight_mutation(self) -> None:
        callback = self.base_layer._pre_weight_mutate
        if callback is not None:
            callback()

    def _on_base_weight_mutated(self) -> None:
        self.base_layer.refresh_bf16x3_cache()

    def set_lora_weights(
        self,
        A: torch.Tensor,
        B: torch.Tensor,
        lora_path: str | None = None,
        strength: float = 1.0,
        clear_existing: bool = False,
        merge_weights: bool = True,
        output_offset: torch.Tensor | None = None,
    ) -> None:
        if merge_weights and not self.can_merge_base_weight:
            raise ValueError(
                "Quantized Magi2ModalityLinear LoRA only supports dynamic mode; "
                "please use --lora-merge-mode dynamic."
            )
        self._prepare_for_base_weight_mutation()
        super().set_lora_weights(
            A,
            B,
            lora_path=lora_path,
            strength=strength,
            clear_existing=clear_existing,
            merge_weights=merge_weights,
            output_offset=output_offset,
        )

    def set_lora_state(self, state: tuple) -> None:
        super().set_lora_state(state)
        if self.lora_active:
            self._prepare_for_base_weight_mutation()

    @torch.no_grad()
    def merge_lora_weights(self, strength: float | None = None) -> None:
        self._prepare_for_base_weight_mutation()
        super().merge_lora_weights(strength=strength)
        self._on_base_weight_mutated()

    @torch.no_grad()
    def unmerge_lora_weights(self) -> None:
        self._prepare_for_base_weight_mutation()
        super().unmerge_lora_weights()
        self._on_base_weight_mutated()

    def _restore_base_weight(self) -> None:
        self._prepare_for_base_weight_mutation()
        super()._restore_base_weight()
        self._on_base_weight_mutated()

    @torch.no_grad()
    def compute_merged_weight(self) -> torch.Tensor:
        self._prepare_for_base_weight_mutation()
        return super().compute_merged_weight()

    def install_merged_weight(
        self, merged: torch.Tensor, base_view: torch.Tensor
    ) -> None:
        self._prepare_for_base_weight_mutation()
        super().install_merged_weight(merged, base_view)
        self._on_base_weight_mutated()

    @torch.no_grad()
    def merge_rounding_norms(self, max_rows: int = 1024) -> tuple[float, float] | None:
        if not self.can_merge_base_weight:
            return None
        return super().merge_rounding_norms(max_rows=max_rows)

    def slice_lora_a_weights(self, A: torch.Tensor) -> torch.Tensor:
        spec = self.base_layer._tp_shard_spec
        if spec is None:
            return A
        tp_size, tp_rank, parts = spec
        if parts:
            return A
        full_in = A.shape[-1]
        if full_in == self.in_features:
            return A
        if full_in != self.in_features * tp_size:
            raise ValueError(
                f"Expected LoRA A input width {self.in_features * tp_size} "
                f"(or local {self.in_features}), got {full_in}"
            )
        start = tp_rank * self.in_features
        return A[..., start : start + self.in_features].contiguous()

    def slice_lora_b_weights(self, B: torch.Tensor) -> torch.Tensor:
        spec = self.base_layer._tp_shard_spec
        if spec is None:
            return B
        tp_size, tp_rank, parts = spec
        if not parts:
            return B
        local_out = sum(parts)
        num_mod = self.num_modality
        if B.dim() == 2:
            if B.shape[0] == num_mod * local_out:
                return B
            expected = num_mod * tp_size * local_out
            if B.shape[0] != expected:
                raise ValueError(
                    f"Expected LoRA B output rows {expected} "
                    f"(or local {num_mod * local_out}), got {B.shape[0]}"
                )
            b_3d = B.view(num_mod, tp_size * local_out, B.shape[-1])
            shards = b_3d.split([tp_size * p for p in parts], dim=1)
            local = torch.cat(
                [shard.chunk(tp_size, dim=1)[tp_rank] for shard in shards], dim=1
            )
            return local.reshape(num_mod * local_out, B.shape[-1]).contiguous()
        if B.dim() == 3:
            if B.shape[0] != num_mod:
                raise ValueError(
                    f"Expected 3-D LoRA B modality axis {num_mod}, got {B.shape[0]}"
                )
            if B.shape[1] == local_out:
                return B
            expected = tp_size * local_out
            if B.shape[1] != expected:
                raise ValueError(
                    f"Expected 3-D LoRA B output rows {expected} "
                    f"(or local {local_out}), got {B.shape[1]}"
                )
            shards = B.split([tp_size * p for p in parts], dim=1)
            return torch.cat(
                [shard.chunk(tp_size, dim=1)[tp_rank] for shard in shards], dim=1
            ).contiguous()
        raise ValueError(
            f"Magi2ModalityLinear LoRA B must be 2-D or 3-D, got {tuple(B.shape)}"
        )

    def _add_modality_output_offset(
        self,
        out: torch.Tensor,
        modality_ids: torch.Tensor | None,
        *,
        col_start: int = 0,
        col_width: int | None = None,
    ) -> torch.Tensor:
        offset = self._active_lora_output_offset()
        if offset is None:
            return out
        spec = self.base_layer._tp_shard_spec
        if spec is not None and not spec[2] and spec[1] != 0:
            # Row-parallel callers all-reduce the output across TP ranks; add the
            # constant offset once on rank 0 so the sum is not scaled by tp_size.
            return out
        if not self.merged:
            offset = offset * self._runtime_lora_scale()
        width = self.out_features if col_width is None else col_width
        offset = offset.to(device=out.device, dtype=out.dtype)
        if self.num_modality == 1:
            if col_start != 0 or width != self.out_features:
                offset = offset.narrow(0, col_start, width)
            return out + offset
        offset_2d = offset.view(self.num_modality, self.out_features)
        out_2d = out.reshape(-1, width)
        rows = out_2d.shape[0]
        runs = _resolve_modality_runs(modality_ids, rows)
        if len(runs) == 1:
            mod_off = offset_2d[runs[0][2]].narrow(0, col_start, width)
            return (out_2d + mod_off).view(*out.shape)
        result = out_2d.clone()
        for start, count, mod in runs:
            result[start : start + count].add_(
                offset_2d[mod].narrow(0, col_start, width)
            )
        return result.view(*out.shape)

    def _add_single_modality_lora_delta(
        self,
        out: torch.Tensor,
        x: torch.Tensor,
        modality_ids: torch.Tensor | None,
        runtime_lora_scale: float,
        lora_A: torch.Tensor,
        lora_B: torch.Tensor,
        rank: int | None,
        alpha: float | int | None,
        strength: float,
        *,
        col_start: int = 0,
        col_width: int | None = None,
    ) -> torch.Tensor:
        if x.numel() == 0:
            return out
        if isinstance(lora_B, DTensor):
            lora_B = lora_B.to_local()
            lora_A = lora_A.to_local()

        width = self.out_features if col_width is None else col_width
        is_sliced = col_start != 0 or width != self.out_features
        dtype = _lora_compute_dtype(x, lora_A.dtype)
        a_local = self.slice_lora_a_weights(
            lora_A.to(device=x.device, dtype=dtype, non_blocking=True)
        )
        b_local = self.slice_lora_b_weights(
            lora_B.to(device=x.device, dtype=dtype, non_blocking=True)
        )

        if self.num_modality == 1:
            if a_local.dim() == 3 and b_local.dim() == 3 and a_local.shape[0] == 1:
                a_local = a_local.squeeze(0)
                b_local = b_local.squeeze(0)
            if is_sliced:
                if b_local.dim() != 2:
                    raise ValueError(
                        "Column-sliced Magi2ModalityLinear LoRA requires 2-D B, "
                        f"got {tuple(b_local.shape)}"
                    )
                b_local = b_local.narrow(0, col_start, width)
            x_lora = x.to(dtype=dtype)
            if _can_add_lora_delta_in_gemm(out, a_local, b_local):
                scale = strength * runtime_lora_scale
                if alpha is not None and rank is not None and alpha != rank:
                    scale *= alpha / rank
                return _add_lora_delta_in_gemm(out, x_lora, a_local, b_local, scale)
            delta = _compute_lora_delta(x_lora, a_local, b_local)
            delta = self._scale_lora_delta(
                delta, runtime_lora_scale, rank, alpha, strength
            )
            return out + delta.to(dtype=out.dtype)

        out_2d = out.reshape(-1, width)
        x_2d = x.reshape(-1, self.in_features).to(dtype=dtype)
        rows = x_2d.shape[0]
        if rows == 0:
            return out
        runs = _resolve_modality_runs(modality_ids, rows)

        if a_local.dim() == 2 and b_local.dim() == 2:
            if b_local.shape[0] != self.num_modality * self.out_features:
                raise ValueError(
                    f"Expected LoRA B with {self.num_modality * self.out_features} "
                    f"rows for num_modality={self.num_modality}, got {tuple(b_local.shape)}"
                )
            b_3d = b_local.view(self.num_modality, self.out_features, -1)
            hidden = x_2d @ a_local.T
            if len(runs) == 1:
                b_mod = b_3d[runs[0][2]]
                if is_sliced:
                    b_mod = b_mod.narrow(0, col_start, width)
                delta = self._scale_lora_delta(
                    hidden @ b_mod.T, runtime_lora_scale, rank, alpha, strength
                )
                return (out_2d + delta.to(dtype=out_2d.dtype)).view(*out.shape)
            result = out_2d.clone()
            for start, count, mod in runs:
                b_mod = b_3d[mod]
                if is_sliced:
                    b_mod = b_mod.narrow(0, col_start, width)
                delta = self._scale_lora_delta(
                    hidden.narrow(0, start, count) @ b_mod.T,
                    runtime_lora_scale,
                    rank,
                    alpha,
                    strength,
                )
                result[start : start + count].add_(delta.to(dtype=out_2d.dtype))
            return result.view(*out.shape)

        if a_local.dim() == 3 and b_local.dim() == 3:
            if (
                a_local.shape[0] != self.num_modality
                or b_local.shape[0] != self.num_modality
            ):
                raise ValueError(
                    f"Expected 3-D LoRA A/B modality axis {self.num_modality}, got "
                    f"{tuple(a_local.shape)} and {tuple(b_local.shape)}"
                )
            if len(runs) == 1:
                mod = runs[0][2]
                b_mod = b_local[mod]
                if is_sliced:
                    b_mod = b_mod.narrow(0, col_start, width)
                delta = self._scale_lora_delta(
                    (x_2d @ a_local[mod].T) @ b_mod.T,
                    runtime_lora_scale,
                    rank,
                    alpha,
                    strength,
                )
                return (out_2d + delta.to(dtype=out_2d.dtype)).view(*out.shape)
            result = out_2d.clone()
            for start, count, mod in runs:
                b_mod = b_local[mod]
                if is_sliced:
                    b_mod = b_mod.narrow(0, col_start, width)
                delta = self._scale_lora_delta(
                    (x_2d.narrow(0, start, count) @ a_local[mod].T) @ b_mod.T,
                    runtime_lora_scale,
                    rank,
                    alpha,
                    strength,
                )
                result[start : start + count].add_(delta.to(dtype=out_2d.dtype))
            return result.view(*out.shape)

        raise ValueError(
            "Magi2ModalityLinear LoRA A/B must both be 2-D or both be 3-D, got "
            f"{tuple(a_local.shape)} and {tuple(b_local.shape)}"
        )

    def _add_modality_lora_delta(
        self,
        out: torch.Tensor,
        x: torch.Tensor,
        modality_ids: torch.Tensor | None,
        runtime_lora_scale: float,
        *,
        col_start: int = 0,
        col_width: int | None = None,
    ) -> torch.Tensor:
        if len(self.lora_weights_list) <= 1:
            return self._add_single_modality_lora_delta(
                out,
                x,
                modality_ids,
                runtime_lora_scale,
                self.lora_A,
                self.lora_B,
                self.lora_rank,
                self.lora_alpha,
                self.strength,
                col_start=col_start,
                col_width=col_width,
            )
        for lora_A, lora_B, _, strength, rank, alpha, _ in self.lora_weights_list:
            out = self._add_single_modality_lora_delta(
                out,
                x,
                modality_ids,
                runtime_lora_scale,
                lora_A,
                lora_B,
                rank,
                alpha,
                strength,
                col_start=col_start,
                col_width=col_width,
            )
        return out

    def forward(
        self, x: torch.Tensor, modality_ids: torch.Tensor | None = None
    ) -> torch.Tensor:
        if not self.lora_active:
            return self.base_layer(x, modality_ids)
        if self.merged:
            out = self.base_layer(x, modality_ids)
            return self._add_modality_output_offset(out, modality_ids)
        runtime_lora_scale = self._runtime_lora_scale()
        out = self.base_layer(x, modality_ids)
        if runtime_lora_scale == 0.0:
            return out
        out = self._add_modality_lora_delta(out, x, modality_ids, runtime_lora_scale)
        return self._add_modality_output_offset(out, modality_ids)

    def forward_bf16x3(
        self,
        x: torch.Tensor,
        modality_ids: torch.Tensor | None = None,
        *,
        apply_sigmoid: bool = False,
    ) -> torch.Tensor:
        if not self.lora_active:
            return self.base_layer.forward_bf16x3(
                x, modality_ids, apply_sigmoid=apply_sigmoid
            )
        logits = self.base_layer.forward_bf16x3(x, modality_ids, apply_sigmoid=False)
        if not self.merged:
            runtime_lora_scale = self._runtime_lora_scale()
            if runtime_lora_scale != 0.0:
                logits = self._add_modality_lora_delta(
                    logits, x, modality_ids, runtime_lora_scale
                )
        logits = self._add_modality_output_offset(logits, modality_ids)
        return logits.sigmoid() if apply_sigmoid else logits

    def forward_prequant_fp8(
        self,
        x_q: torch.Tensor,
        x_s: torch.Tensor,
        modality_ids: torch.Tensor | None = None,
        *,
        out_dtype: torch.dtype = torch.bfloat16,
        x_bf16: torch.Tensor | None = None,
    ) -> torch.Tensor:
        out = self.base_layer.forward_prequant_fp8(
            x_q, x_s, modality_ids, out_dtype=out_dtype, x_bf16=x_bf16
        )
        if not self.lora_active:
            return out
        if not self.merged:
            runtime_lora_scale = self._runtime_lora_scale()
            if runtime_lora_scale == 0.0:
                return out
            x_for_lora = (
                x_bf16
                if x_bf16 is not None
                else (
                    x_q.reshape(-1, self.in_features).to(torch.float32)
                    * x_s.reshape(-1, 1)
                )
                .view(*x_q.shape)
                .to(out_dtype)
            )
            out = self._add_modality_lora_delta(
                out, x_for_lora, modality_ids, runtime_lora_scale
            )
        return self._add_modality_output_offset(out, modality_ids)

    def forward_prequant_fp8_col_slice(
        self,
        x_q: torch.Tensor,
        x_s: torch.Tensor,
        start: int,
        width: int,
        modality_ids: torch.Tensor | None = None,
        *,
        out_dtype: torch.dtype = torch.bfloat16,
        x_bf16: torch.Tensor | None = None,
    ) -> torch.Tensor:
        out = self.base_layer.forward_prequant_fp8_col_slice(
            x_q, x_s, start, width, modality_ids, out_dtype=out_dtype, x_bf16=x_bf16
        )
        if not self.lora_active:
            return out
        if not self.merged:
            runtime_lora_scale = self._runtime_lora_scale()
            if runtime_lora_scale == 0.0:
                return out
            x_for_lora = (
                x_bf16
                if x_bf16 is not None
                else (
                    x_q.reshape(-1, self.in_features).to(torch.float32)
                    * x_s.reshape(-1, 1)
                )
                .view(*x_q.shape)
                .to(out_dtype)
            )
            out = self._add_modality_lora_delta(
                out,
                x_for_lora,
                modality_ids,
                runtime_lora_scale,
                col_start=start,
                col_width=width,
            )
        return self._add_modality_output_offset(
            out, modality_ids, col_start=start, col_width=width
        )
