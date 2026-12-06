# Copyright 2023-2025 SGLang Team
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

import itertools
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from functools import lru_cache
from typing import TYPE_CHECKING, Any, Optional, Tuple

import numpy as np
import torch

from sglang.kernels.ops.attention.rope import FusedSetKVBufferArg
from sglang.srt.environ import envs
from sglang.srt.layers.cp.utils import is_cp_active
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind
from sglang.srt.mem_cache.layout.paged_view import paged_kv_view
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_context import (
    get_kv_layers,
    get_token_to_kv_pool,
)
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.runtime_context import get_forward, get_parallel, get_spec
from sglang.srt.utils import (
    is_cuda,
    is_hip,
    is_npu,
    print_info_once,
)

if TYPE_CHECKING:
    pass

_is_cuda = is_cuda()
_is_hip = is_hip()

WeightsMapping = Mapping[str, Optional[str]]
"""If a key maps to a value of `None`, the corresponding weight is ignored."""


def keeps_no_quant_config(hf_config, quant_config) -> None:
    """``own_quant_config`` of a model class that keeps no ``quant_config``:
    its layers may still take the loader's config, but its runner reads none
    off the model, so an ``auto`` KV cache dtype resolves to the model dtype."""
    return None


def npu_draft_quant_config(hf_config, quant_config):
    """``own_quant_config`` of a draft that runs unquantized on NPU unless a
    draft quantization is named."""
    if is_npu() and get_spec().speculative_draft_model_quantization is None:
        return None
    return quant_config


@dataclass
class WeightsMapper:
    """Maps the name of each weight if they match the following patterns."""

    orig_to_new_substr: WeightsMapping = field(default_factory=dict)
    orig_to_new_prefix: WeightsMapping = field(default_factory=dict)
    orig_to_new_suffix: WeightsMapping = field(default_factory=dict)

    def __or__(self, other: WeightsMapper) -> WeightsMapper:
        return WeightsMapper(
            orig_to_new_substr={**self.orig_to_new_substr, **other.orig_to_new_substr},
            orig_to_new_prefix={**self.orig_to_new_prefix, **other.orig_to_new_prefix},
            orig_to_new_suffix={**self.orig_to_new_suffix, **other.orig_to_new_suffix},
        )

    def _map_name(self, key: str) -> Optional[str]:
        for substr, new_key in sorted(
            self.orig_to_new_substr.items(), key=lambda i: len(i[0]), reverse=True
        ):
            if substr in key:
                if new_key is None:
                    return None

                key = key.replace(substr, new_key, 1)
                break

        for prefix, new_key in sorted(
            self.orig_to_new_prefix.items(), key=lambda i: len(i[0]), reverse=True
        ):
            if key.startswith(prefix):
                if new_key is None:
                    return None

                key = key.replace(prefix, new_key, 1)
                break

        for suffix, new_key in sorted(
            self.orig_to_new_suffix.items(), key=lambda i: len(i[0]), reverse=True
        ):
            if key.endswith(suffix):
                if new_key is None:
                    return None

                key = new_key.join(key.rsplit(suffix, 1))
                break

        return key

    def apply(
        self, weights: Iterable[tuple[str, torch.Tensor]]
    ) -> Iterable[tuple[str, torch.Tensor]]:
        return (
            (out_name, data)
            for name, data in weights
            if (out_name := self._map_name(name)) is not None
        )

    def apply_list(self, values: list[str]) -> list[str]:
        return [
            out_name
            for name in values
            if (out_name := self._map_name(name)) is not None
        ]

    def apply_dict(self, values: dict[str, Any]) -> dict[str, Any]:
        return {
            out_name: value
            for name, value in values.items()
            if (out_name := self._map_name(name)) is not None
        }


class AutoWeightsLoader:
    ROTARY_EMBEDS_UNUSED_WEIGHTS = [
        "rotary_pos_emb.inv_freq",
        "rotary_emb.inv_freq",
        "rotary_emb.cos_cached",
        "rotary_emb.sin_cached",
    ]

    def __init__(
        self,
        module: torch.nn.Module,
        *,
        skip_prefixes: list[str] | None = None,
        skip_substrs: list[str] | None = None,
        ignore_unexpected_prefixes: list[str] | None = None,
        ignore_unexpected_suffixes: list[str] | None = None,
    ) -> None:
        self.module = module
        self.skip_prefixes = list(skip_prefixes or [])
        self.skip_substrs = [
            *(skip_substrs or []),
            *self.ROTARY_EMBEDS_UNUSED_WEIGHTS,
        ]
        self.ignore_unexpected_prefixes = list(ignore_unexpected_prefixes or [])
        self.ignore_unexpected_suffixes = list(ignore_unexpected_suffixes or [])

    def _groupby_prefix(
        self,
        weights: Iterable[tuple[str, torch.Tensor]],
    ) -> Iterable[tuple[str, Iterable[tuple[str, torch.Tensor]]]]:
        weights_by_parts = (
            (weight_name.split(".", 1), weight_data)
            for weight_name, weight_data in weights
        )
        for prefix, group in itertools.groupby(weights_by_parts, key=lambda x: x[0][0]):
            yield (
                prefix,
                (
                    ("" if len(parts) == 1 else parts[1], weight_data)
                    for parts, weight_data in group
                ),
            )

    @staticmethod
    def _get_qualname(prefix: str, rest: str) -> str:
        if prefix == "":
            return rest
        if rest == "":
            return prefix
        return f"{prefix}.{rest}"

    def _can_skip(self, qualname: str) -> bool:
        return any(qualname.startswith(p) for p in self.skip_prefixes) or any(
            sub in qualname for sub in self.skip_substrs
        )

    def _can_ignore_unexpected(self, qualname: str) -> bool:
        return any(
            qualname.startswith(p) for p in self.ignore_unexpected_prefixes
        ) or any(qualname.endswith(s) for s in self.ignore_unexpected_suffixes)

    def _load_param(
        self,
        base_prefix: str,
        param: torch.nn.Parameter,
        weights: Iterable[tuple[str, torch.Tensor]],
    ) -> Iterable[str]:
        for weight_name, weight_data in weights:
            weight_qualname = self._get_qualname(base_prefix, weight_name)
            if self._can_skip(weight_qualname):
                continue
            if weight_name != "":
                if self._can_ignore_unexpected(weight_qualname):
                    continue
                raise ValueError(
                    f"Attempted to load nested weight {weight_qualname!r} "
                    f"into parameter {base_prefix!r}"
                )

            weight_loader = getattr(param, "weight_loader", default_weight_loader)
            weight_loader(param, weight_data)
            yield weight_qualname

    def _load_module(
        self,
        base_prefix: str,
        module: torch.nn.Module,
        weights: Iterable[tuple[str, torch.Tensor]],
    ) -> Iterable[str]:
        if module.__class__.__name__ == "PPMissingLayer":
            return

        if module is not self.module:
            module_load_weights = getattr(module, "load_weights", None)
            if callable(module_load_weights):
                loaded = module_load_weights(weights)
                if loaded is not None:
                    yield from (
                        self._get_qualname(base_prefix, loaded_name)
                        for loaded_name in loaded
                    )
                return

        child_modules = dict(module.named_children())
        child_params = dict(module.named_parameters(recurse=False))
        child_buffers = dict(module.named_buffers(recurse=False))
        for child_prefix, child_weights in self._groupby_prefix(weights):
            prefix = self._get_qualname(base_prefix, child_prefix)
            if child_prefix in child_modules:
                if self._can_skip(prefix + "."):
                    continue
                yield from self._load_module(
                    prefix,
                    child_modules[child_prefix],
                    child_weights,
                )
                continue

            if child_prefix in child_params:
                if self._can_skip(prefix):
                    continue
                yield from self._load_param(
                    prefix, child_params[child_prefix], child_weights
                )
                continue

            if child_prefix in child_buffers:
                if self._can_skip(prefix):
                    continue
                yield from self._load_param(
                    prefix, child_buffers[child_prefix], child_weights
                )
                continue

            if self._can_skip(prefix) or self._can_skip(prefix + "."):
                continue
            if self._can_ignore_unexpected(prefix) or self._can_ignore_unexpected(
                prefix + "."
            ):
                continue
            raise ValueError(
                f"No module or parameter named {prefix!r} in {self.module._get_name()}."
            )

    def load_weights(
        self,
        weights: Iterable[tuple[str, torch.Tensor]],
        *,
        mapper: WeightsMapper | None = None,
    ) -> set[str]:
        if mapper is not None:
            weights = mapper.apply(weights)
        weights = (
            (name, weight) for name, weight in weights if not self._can_skip(name)
        )
        return set(self._load_module("", self.module, weights))


def enable_fused_set_kv_buffer(forward_batch: ForwardBatch):
    """Enable fused set_kv_buffer on CUDA with bfloat16 KV cache and HIP with bf16/fp16/fp8 KV cache.

    SHUFFLE 5D pools on HIP also work — the underlying triton kernel
    (`fused_qk_rope_reshape_and_cache`) natively supports the 5D
    SHUFFLE layout (key_cache.ndim==5, value_cache.ndim==5). We just need
    the per-layer arg builder to pass the raw 5D buffers without the
    `.view(-> 4D NHD)` reshape, and let the rotary forward pass
    `flash_layout=False`. See `create_fused_set_kv_buffer_arg` below.
    """
    # The fused RoPE writer cannot localize DCP slots or filter token owners.
    if get_parallel().dcp_enabled:
        return False
    pool = get_token_to_kv_pool()
    return (
        _is_cuda
        and pool.dtype == torch.bfloat16
        and pool.layer_router.sub_pool(IdSpaceKind.SLIDING_WINDOW) is None
        and not is_cp_active(forward_batch)
        and getattr(forward_batch, "dcp_kv_mask", None) is None
    ) or (
        _is_hip
        and getattr(forward_batch, "dcp_kv_mask", None) is None
        and not _window_writes_translated(pool)
    )


def _window_writes_translated(pool) -> bool:
    """Whether the pool's window layers write at ids of their own that only the
    pool's write door derives (a unified pool's window view). The fused store
    maps window slots through `full_to_swa_index_mapping`, which such a pool
    does not have, so it would write window layers at the owner's ids."""
    router = pool.layer_router
    window = router.sub_pool(IdSpaceKind.SLIDING_WINDOW)
    return window is not None and router.view(window.name).requires_physical_write_loc


def create_fused_set_kv_buffer_arg(
    value: torch.Tensor,
    layer: RadixAttention,
    forward_batch: ForwardBatch,
):
    layer_id = layer.layer_id
    token_to_kv_pool = get_token_to_kv_pool()
    kv = get_kv_layers().read(layer_id)
    k_buffer, v_buffer = kv.key(), kv.value()

    if not _is_hip:
        # CUDA path.
        assert layer.k_scale is None and layer.v_scale is None, "scale not supported"
        return FusedSetKVBufferArg(
            value=value,
            k_buffer=k_buffer.view(k_buffer.shape[0], -1),
            v_buffer=v_buffer.view(v_buffer.shape[0], -1),
            cache_loc=forward_batch.out_cache_loc,
        )
    else:
        # ROCm path.
        page_size = token_to_kv_pool.page_size
        # A non-hybrid pool has no full->SWA remap: SWA and full layers
        # share one slot space indexed directly by out_cache_loc (as --disable-hybrid-swa-memory
        # gives). Leaving swa_slot_mapping=None makes the fused store write at
        # out_cache_loc, matching the CUDA path (which never fuses the hybrid pool).
        full_to_swa = (
            token_to_kv_pool.full_to_swa_index_mapping
            if token_to_kv_pool.layer_router.sub_pool(IdSpaceKind.SLIDING_WINDOW)
            is not None
            else None
        )
        slot_mapping_swa = (
            full_to_swa.long()
            if layer.sliding_window_size > 0 and full_to_swa is not None
            else None
        )
        # SHUFFLE 5D pools (k_buffer.ndim == 5) consumed natively by
        # fused_qk_rope_reshape_and_cache via flash_layout=False. For the
        # legacy NHD 3D pool we reshape to the (num_blocks, page_size, H, D)
        # paged view the kernel expects under flash_layout=True.
        if k_buffer.ndim == 5:
            key_cache = k_buffer
            value_cache = v_buffer
        else:
            key_cache = paged_kv_view(
                k_buffer, page_size, layer.tp_k_head_num, layer.qk_head_dim
            )
            value_cache = paged_kv_view(
                v_buffer, page_size, layer.tp_v_head_num, layer.v_head_dim
            )
        return {
            "v": value.view(-1, layer.tp_v_head_num, layer.v_head_dim),
            "k_scale": layer.k_scale,
            "v_scale": layer.v_scale,
            "key_cache": key_cache,
            "value_cache": value_cache,
            "slot_mapping": forward_batch.out_cache_loc,
            "swa_slot_mapping": slot_mapping_swa,
        }


def maybe_enable_silu_fp4_quant_fusion(mlp: torch.nn.Module) -> None:
    """Fuse SiLU+mul with the down_proj NVFP4 input quantization.

    Replaces the separate act_and_mul and per-token FP4 quantize kernels with
    one FlashInfer kernel and feeds down_proj a prequantized (fp4, scale)
    tuple. For ModelOpt and compressed-tensors W4A4 NVFP4 projections.
    Kill switch: SGLANG_DISABLE_SILU_FP4_QUANT_FUSION=1.
    """
    if envs.SGLANG_DISABLE_SILU_FP4_QUANT_FUSION.get():
        return
    from sglang.srt.layers.quantization.compressed_tensors.schemes import (
        CompressedTensorsW4A4Fp4,
    )
    from sglang.srt.layers.quantization.fp4_utils import get_fp4_gemm_runner_backend
    from sglang.srt.layers.quantization.modelopt_quant import ModelOptFp4LinearMethod

    gate_up, down = mlp.gate_up_proj, mlp.down_proj
    if (
        isinstance(gate_up.quant_method, ModelOptFp4LinearMethod)
        and gate_up.quant_method.quant_mode == "w4a4"
        and isinstance(down.quant_method, ModelOptFp4LinearMethod)
    ):
        # The fused producer does not apply AWQ's per-input-channel scale.
        if down.quant_method.quant_config.is_awq:
            return
    elif not (
        isinstance(gate_up.scheme, CompressedTensorsW4A4Fp4)
        and isinstance(down.scheme, CompressedTensorsW4A4Fp4)
    ):
        return
    # Marlin, the SM80-SM90 default, takes a floating-point input, not the tuple.
    if get_fp4_gemm_runner_backend().is_marlin():
        return
    # The fused kernel never writes the scale padding, which exists when K % 64 != 0.
    if mlp.down_proj.input_size_per_partition % 64 != 0:
        return
    try:
        from flashinfer import silu_and_mul_scaled_nvfp4_experts_quantize  # noqa: F401
    except ImportError:
        return
    mlp._enable_silu_fp4_quant_fusion = True
    mlp.down_proj._accepts_prequantized_fp4 = True
    print_info_once("Enabled fused SiLU+mul+FP4-quant for dense MLP down_proj input.")


def can_run_silu_fp4_quant_fusion(
    mlp: torch.nn.Module, gate_up: torch.Tensor | tuple
) -> bool:
    """Whether this forward can hand down_proj the fused (fp4, scale) tuple."""
    return (
        mlp._enable_silu_fp4_quant_fusion
        and not isinstance(gate_up, tuple)
        and gate_up.dim() == 2
        and not get_forward().sp_active  # the SP g-bar matmul needs a tensor
        and not hasattr(mlp.down_proj, "base_layer")  # LoRA reads the activation
        # down_proj outputs its params_dtype for the tuple, and gate_up's dtype
        # for an activation; fuse only where the two agree. After the LoRA check:
        # the LoRA wrapper has no params_dtype.
        and gate_up.dtype == mlp.down_proj.params_dtype
    )


def silu_and_mul_fp4_quant(
    mlp: torch.nn.Module, gate_up: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """SiLU(gate) * up of a dense MLP, quantized to NVFP4 for its down_proj."""
    from flashinfer import silu_and_mul_scaled_nvfp4_experts_quantize

    from sglang.srt.layers.quantization.compressed_tensors.schemes import (
        CompressedTensorsW4A4Fp4,
    )

    # The global scale is final only after weight loading, so derive it lazily;
    # the fused kernel requires a 1-D global scale.
    if mlp._down_input_scale_inv_1d is None:
        down = mlp.down_proj
        # The scale each format's own input quant multiplies by.
        if isinstance(down.scheme, CompressedTensorsW4A4Fp4):
            scale = down.input_global_scale
        else:
            scale = down.input_scale_inv
        mlp._down_input_scale_inv_1d = scale.reshape(1)
    num_tokens = gate_up.shape[0]
    masked_m = mlp._masked_m_cache.get(num_tokens)
    if masked_m is None:
        masked_m = torch.tensor([num_tokens], dtype=torch.int32, device=gate_up.device)
        mlp._masked_m_cache[num_tokens] = masked_m
    y_fp4, y_sf = silu_and_mul_scaled_nvfp4_experts_quantize(
        gate_up.unsqueeze(0),
        masked_m,
        mlp._down_input_scale_inv_1d,
    )
    # [M, K/2, 1] -> [M, K/2]; scale: expert-grouped 6-D swizzle
    # (32, 4, m_blocks, 4, K/64, 1) -> the dense swizzled layout
    # fp4_gemm expects (verified bit-exact vs fp4_quantize up to FP4
    # rounding ties for M in 64..8192).
    y_fp4 = y_fp4.squeeze(-1).view(torch.uint8)
    m_padded = y_sf.shape[2] * y_sf.shape[0] * y_sf.shape[3]  # m_blocks*32*4
    y_sf = y_sf.view(torch.uint8).permute(2, 4, 0, 1, 3, 5).reshape(m_padded, -1)
    return y_fp4, y_sf


def permute_inv(perm: torch.Tensor) -> torch.Tensor:
    inv_perm = torch.empty_like(perm)
    inv_perm[perm] = torch.arange(perm.numel(), device=perm.device, dtype=perm.dtype)
    return inv_perm


def compute_cu_seqlens_from_grid_numpy(grid_thw: torch.Tensor) -> torch.Tensor:
    """
    Compute cu_seqlens from grid_thw using NumPy.

    grid_thw: [T, 3] int tensor on CPU.
              columns: [repeat_count, H, W]
    Returns:
        cu_seqlens: 1D int32 tensor on CPU, shape [N + 1]
    """
    assert grid_thw.device.type == "cpu", (
        "compute_cu_seqlens_from_grid_numpy expects a CPU tensor"
    )
    arr = grid_thw.numpy()

    cu_seqlens = np.repeat(arr[:, 1] * arr[:, 2], arr[:, 0]).cumsum(
        axis=0, dtype=np.int32
    )
    cu_seqlens = np.concatenate([np.zeros(1, dtype=np.int32), cu_seqlens])
    cu_seqlens = torch.from_numpy(cu_seqlens)
    return cu_seqlens


class RotaryPosMixin:
    @staticmethod
    @lru_cache(maxsize=1024)
    def rot_pos_ids(h: int, w: int, spatial_merge_size: int) -> torch.Tensor:
        if isinstance(h, torch.Tensor):
            h = int(h.item())
        if isinstance(w, torch.Tensor):
            w = int(w.item())
        if isinstance(spatial_merge_size, torch.Tensor):
            spatial_merge_size = int(spatial_merge_size.item())
        hpos_ids = np.broadcast_to(np.arange(h).reshape(h, 1), (h, w))
        h_div = h // spatial_merge_size
        w_div = w // spatial_merge_size
        hpos_ids = hpos_ids.reshape(
            h_div,
            spatial_merge_size,
            w_div,
            spatial_merge_size,
        )
        hpos_ids = hpos_ids.transpose(0, 2, 1, 3)
        hpos_ids = hpos_ids.flatten()

        wpos_ids = np.broadcast_to(np.arange(w).reshape(1, w), (h, w))
        wpos_ids = wpos_ids.reshape(
            h_div,
            spatial_merge_size,
            w_div,
            spatial_merge_size,
        )
        wpos_ids = wpos_ids.transpose(0, 2, 1, 3)
        wpos_ids = wpos_ids.flatten()

        return torch.from_numpy(np.stack([hpos_ids, wpos_ids], axis=-1))


def is_non_idle_and_non_empty(forward_mode, hidden_states):
    return (
        (forward_mode is not None)
        and not forward_mode.is_idle()
        and hidden_states.shape[0] > 0
    )
