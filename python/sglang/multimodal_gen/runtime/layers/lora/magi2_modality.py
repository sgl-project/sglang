# SPDX-License-Identifier: Apache-2.0
"""LoRA adapter wrapper for MAGI-2's non-expert ``Magi2ModalityLinear`` layers."""

from __future__ import annotations

import torch
from torch import nn
from torch.distributed.tensor import DTensor

from sglang.multimodal_gen.runtime.layers.lora.linear import (
    BaseLayerWithLoRA,
    LinearWithLoRA,
    _lora_compute_dtype,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise.writeback import (
    has_offload_cpu_view,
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


def _expected_lora_dims(
    layer: BaseLayerWithLoRA,
) -> tuple[int, set[int], set[int], bool] | None:
    if isinstance(layer, Magi2ModalityLinearWithLoRA):
        valid_in = {layer.in_features}
        valid_out = {layer.out_features}
        spec = layer.base_layer._tp_shard_spec
        if spec is not None:
            tp_size, _, parts = spec
            if parts:
                valid_out.add(tp_size * sum(parts))
            else:
                valid_in.add(tp_size * layer.in_features)
        return layer.num_modality, valid_in, valid_out, True
    if isinstance(layer, LinearWithLoRA):
        return 1, {layer.in_features}, {layer.out_features}, False
    return None


def _layer_lora_shape_mismatch(
    layer: BaseLayerWithLoRA,
    lora_a: torch.Tensor,
    lora_b: torch.Tensor,
    output_offset: torch.Tensor | None = None,
) -> str | None:
    expected = _expected_lora_dims(layer)
    if expected is None:
        return None
    num_mod, valid_in, valid_out, allow_3d = expected
    valid_flat_out = {num_mod * out_f for out_f in valid_out}
    if lora_a.dim() == 2 and lora_b.dim() == 2:
        if lora_a.shape[0] != lora_b.shape[1]:
            return f"rank mismatch A={tuple(lora_a.shape)} vs B={tuple(lora_b.shape)}"
        if lora_a.shape[1] not in valid_in:
            return f"A width {lora_a.shape[1]} not in {sorted(valid_in)}"
        if lora_b.shape[0] not in valid_flat_out:
            return f"B rows {lora_b.shape[0]} not in {sorted(valid_flat_out)}"
    elif allow_3d and lora_a.dim() == 3 and lora_b.dim() == 3:
        if lora_a.shape[0] != num_mod or lora_b.shape[0] != num_mod:
            return (
                f"modality axis A={lora_a.shape[0]}, B={lora_b.shape[0]} != {num_mod}"
            )
        if lora_a.shape[1] != lora_b.shape[2]:
            return f"rank mismatch A={tuple(lora_a.shape)} vs B={tuple(lora_b.shape)}"
        if lora_a.shape[2] not in valid_in:
            return f"A width {lora_a.shape[2]} not in {sorted(valid_in)}"
        if lora_b.shape[1] not in valid_out:
            return f"B rows {lora_b.shape[1]} not in {sorted(valid_out)}"
    else:
        dims_desc = "matching 2-D or 3-D" if allow_3d else "2-D"
        return (
            f"expected {dims_desc} A/B, got "
            f"{tuple(lora_a.shape)} and {tuple(lora_b.shape)}"
        )
    if output_offset is not None and (
        output_offset.dim() != 1 or output_offset.shape[0] not in valid_flat_out
    ):
        return (
            f"output_offset shape {tuple(output_offset.shape)} not in "
            f"{sorted(valid_flat_out)}"
        )
    return None


def _score_adapter_for_stage(
    adapter: dict[str, torch.Tensor],
    lora_layers: dict[str, BaseLayerWithLoRA],
) -> tuple[set[str], list[str]]:
    matched: set[str] = set()
    mismatches: list[str] = []
    for name, layer in lora_layers.items():
        a_key = name + ".lora_A"
        b_key = name + ".lora_B"
        if a_key not in adapter or b_key not in adapter:
            continue
        err = _layer_lora_shape_mismatch(
            layer,
            adapter[a_key],
            adapter[b_key],
            adapter.get(name + ".lora_output_offset"),
        )
        if err is None:
            matched.add(name)
        else:
            mismatches.append(f"{name} ({err})")
    return matched, mismatches


def resolve_magi2_lora_target_modules(
    adapter: dict[str, torch.Tensor],
    nickname: str,
    target: str,
    candidate_modules: list[tuple[str, dict[str, BaseLayerWithLoRA]]],
) -> list[tuple[str, dict[str, BaseLayerWithLoRA]]]:
    """Validate shapes and resolve compatible MAGI-2 stage(s) before installing LoRA."""
    scored = [
        (module_name, layers, *_score_adapter_for_stage(adapter, layers))
        for module_name, layers in candidate_modules
    ]
    if len(scored) == 1:
        module_name, layers, _, mismatches = scored[0]
        if mismatches:
            examples = "; ".join(mismatches[:4])
            raise ValueError(
                f"LoRA adapter {nickname!r} is incompatible with MAGI-2 target "
                f"{module_name!r}: {examples}"
            )
        return [(module_name, layers)]

    all_matched: set[str] = set().union(*(matched for _, _, matched, _ in scored))
    compatible = [
        (module_name, layers, matched)
        for module_name, layers, matched, mismatches in scored
        if matched and not mismatches
    ]
    if not compatible:
        reasons = [
            f"{module_name}: {'; '.join(mismatches[:2])}"
            for module_name, _, _, mismatches in scored
            if mismatches
        ]
        if reasons:
            raise ValueError(
                f"LoRA adapter {nickname!r} is incompatible with all MAGI-2 stages "
                f"for target {target!r} ({' | '.join(reasons)})"
            )
        return candidate_modules

    covered: set[str] = set().union(*(matched for _, _, matched in compatible))
    uncovered = sorted(all_matched - covered)
    if uncovered:
        examples = ", ".join(uncovered[:4])
        raise ValueError(
            f"LoRA adapter {nickname!r} mixes pairs targeting different MAGI-2 stages "
            f"with conflicting shapes (uncovered pair(s): {examples}); split per stage "
            "or specify target='transformer' or target='transformer_2'."
        )

    if len(compatible) == 1:
        module_name, layers, _ = compatible[0]
        return [(module_name, layers)]

    overlap = sorted(
        pair
        for pair in all_matched
        if sum(pair in matched for _, _, matched in compatible) > 1
    )
    if not overlap:
        return [(module_name, layers) for module_name, layers, _ in compatible]

    stage_names = ", ".join(name for name, _, _ in compatible)
    examples = ", ".join(overlap[:4])
    raise ValueError(
        f"LoRA adapter {nickname!r} matches multiple MAGI-2 stages ({stage_names}) "
        f"on overlapping layer(s) ({examples}) for target {target!r}; specify "
        "target='transformer' or target='transformer_2'."
    )


def _slice_tp_column_sections(
    tensor_3d: torch.Tensor,
    tp_size: int,
    tp_rank: int,
    parts: tuple[int, ...],
) -> torch.Tensor:
    shards = tensor_3d.split([tp_size * p for p in parts], dim=1)
    return torch.cat(
        [shard.chunk(tp_size, dim=1)[tp_rank] for shard in shards], dim=1
    ).contiguous()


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
      and ROCm's lazy BF16x3 split cache on weight mutation.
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
    def _npu_quant_scheme(self):
        return self.base_layer._npu_quant_scheme

    def _can_run_fp8(self, x: torch.Tensor) -> bool:
        return self.base_layer._can_run_fp8(x)

    def _can_run_npu_mxfp8(self, x: torch.Tensor) -> bool:
        return self.base_layer._can_run_npu_mxfp8(x)

    def _can_run_bf16x3(self, x: torch.Tensor) -> bool:
        return self.base_layer._can_run_bf16x3(x)

    def _scaled_mm_block(self, *args, **kwargs) -> torch.Tensor:
        return self.base_layer._scaled_mm_block(*args, **kwargs)

    def _w8a16_block(self, *args, **kwargs) -> torch.Tensor:
        return self.base_layer._w8a16_block(*args, **kwargs)

    def clear_quant_cache(self) -> None:
        self.base_layer.clear_quant_cache()

    def quantize_fp8(self, *args, **kwargs) -> None:
        self.base_layer.quantize_fp8(*args, **kwargs)

    @property
    def can_merge_base_weight(self) -> bool:
        base = self.base_layer
        if base._w_fp8 is not None or base._npu_quant_scheme is not None:
            return False
        if base.weight.numel() == 0:
            return False
        if base.weight.numel() == 1 and not has_offload_cpu_view(base):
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
        if self.num_modality == 1 and A.dim() == 3:
            if A.shape[0] != 1:
                raise ValueError(
                    f"Expected 3-D LoRA A modality axis 1, got {A.shape[0]}"
                )
            A = A.squeeze(0)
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
        num_mod = self.num_modality
        if num_mod == 1 and B.dim() == 3:
            if B.shape[0] != 1:
                raise ValueError(
                    f"Expected 3-D LoRA B modality axis 1, got {B.shape[0]}"
                )
            B = B.squeeze(0)
        spec = self.base_layer._tp_shard_spec
        if spec is None:
            return B
        tp_size, tp_rank, parts = spec
        if not parts:
            return B
        local_out = sum(parts)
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
            local = _slice_tp_column_sections(b_3d, tp_size, tp_rank, parts)
            return local.reshape(num_mod * local_out, B.shape[-1])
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
            return _slice_tp_column_sections(B, tp_size, tp_rank, parts)
        raise ValueError(
            f"Magi2ModalityLinear LoRA B must be 2-D or 3-D, got {tuple(B.shape)}"
        )

    def _add_modality_output_offset(
        self,
        out: torch.Tensor,
        modality_ids: torch.Tensor | None,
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
        offset = offset.to(device=out.device, dtype=out.dtype)
        if self.num_modality == 1:
            return out + offset
        offset_2d = offset.view(self.num_modality, self.out_features)
        out_2d = out.reshape(-1, self.out_features)
        runs = _resolve_modality_runs(modality_ids, out_2d.shape[0])
        if len(runs) == 1:
            return (out_2d + offset_2d[runs[0][2]]).view(*out.shape)
        result = out_2d.clone()
        for start, count, mod in runs:
            result[start : start + count].add_(offset_2d[mod])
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
    ) -> torch.Tensor:
        if isinstance(lora_B, DTensor):
            lora_B = lora_B.to_local()
            lora_A = lora_A.to_local()

        dtype = _lora_compute_dtype(x, lora_A.dtype)
        a_local = self.slice_lora_a_weights(
            lora_A.to(device=x.device, dtype=dtype, non_blocking=True)
        )
        b_local = self.slice_lora_b_weights(
            lora_B.to(device=x.device, dtype=dtype, non_blocking=True)
        )

        out_2d = out.reshape(-1, self.out_features)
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

            def _run_delta(start: int, count: int, mod: int) -> torch.Tensor:
                return hidden.narrow(0, start, count) @ b_3d[mod].T

        elif a_local.dim() == 3 and b_local.dim() == 3:
            if (
                a_local.shape[0] != self.num_modality
                or b_local.shape[0] != self.num_modality
            ):
                raise ValueError(
                    f"Expected 3-D LoRA A/B modality axis {self.num_modality}, got "
                    f"{tuple(a_local.shape)} and {tuple(b_local.shape)}"
                )

            def _run_delta(start: int, count: int, mod: int) -> torch.Tensor:
                return (x_2d.narrow(0, start, count) @ a_local[mod].T) @ b_local[mod].T

        else:
            raise ValueError(
                "Magi2ModalityLinear LoRA A/B must both be 2-D or both be 3-D, got "
                f"{tuple(a_local.shape)} and {tuple(b_local.shape)}"
            )

        if len(runs) == 1:
            start, count, mod = runs[0]
            delta = self._scale_lora_delta(
                _run_delta(start, count, mod),
                runtime_lora_scale,
                rank,
                alpha,
                strength,
            )
            return (out_2d + delta.to(dtype=out_2d.dtype)).view(*out.shape)
        result = out_2d.clone()
        for start, count, mod in runs:
            delta = self._scale_lora_delta(
                _run_delta(start, count, mod),
                runtime_lora_scale,
                rank,
                alpha,
                strength,
            )
            result[start : start + count].add_(delta.to(dtype=out_2d.dtype))
        return result.view(*out.shape)

    def _add_modality_lora_delta(
        self,
        out: torch.Tensor,
        x: torch.Tensor,
        modality_ids: torch.Tensor | None,
        runtime_lora_scale: float,
    ) -> torch.Tensor:
        if x.numel() == 0:
            return out
        if self.num_modality == 1:
            return super()._add_lora_delta(out, x, runtime_lora_scale)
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

    def forward_prequant_npu_mxfp8(
        self,
        qx: torch.Tensor,
        xs: torch.Tensor,
        modality_ids: torch.Tensor | None = None,
        *,
        x_bf16: torch.Tensor | None = None,
    ) -> torch.Tensor:
        out = self.base_layer.forward_prequant_npu_mxfp8(
            qx, xs, modality_ids, x_bf16=x_bf16
        )
        if not self.lora_active:
            return out
        if not self.merged:
            runtime_lora_scale = self._runtime_lora_scale()
            if runtime_lora_scale == 0.0:
                return out
            if x_bf16 is None:
                raise RuntimeError(
                    "forward_prequant_npu_mxfp8 requires x_bf16 when dynamic "
                    "LoRA is active."
                )
            out = self._add_modality_lora_delta(
                out, x_bf16, modality_ids, runtime_lora_scale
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
        if self.lora_active:
            raise RuntimeError(
                "forward_prequant_fp8_col_slice does not support active dynamic "
                "LoRA; callers must guard with has_active_lora_delta()."
            )
        return self.base_layer.forward_prequant_fp8_col_slice(
            x_q,
            x_s,
            start,
            width,
            modality_ids,
            out_dtype=out_dtype,
            x_bf16=x_bf16,
        )
