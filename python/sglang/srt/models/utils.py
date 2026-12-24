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

from functools import lru_cache

import numpy as np
import torch

from sglang.srt.runtime_context import get_spec
from sglang.srt.utils import is_npu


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


def configure_eagle3_capture(model, layer_ids: list[int] | None) -> None:
    model.capture_aux_hidden_states = True
    if layer_ids is None:
        num_layers = model.config.num_hidden_layers
        model.model.layers_to_capture = [2, num_layers // 2, num_layers - 3]
    else:
        # SGLang captures before layer i. A checkpoint asking for the output
        # of layer k therefore needs the input of layer k + 1.
        model.model.layers_to_capture = [val + 1 for val in layer_ids]


def configure_dflash_capture(model, layer_ids: list[int]) -> None:
    if layer_ids is None:
        raise ValueError("DFLASH requires explicit layer_ids for aux hidden capture.")

    model.capture_aux_hidden_states = True
    model.model.layers_to_capture = [val + 1 for val in layer_ids]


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


@lru_cache(maxsize=1024)
def merge_block_positions(h: int, w: int, spatial_merge_size: int) -> torch.Tensor:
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


def vision_position_ids(
    grid_thw: torch.Tensor | list[list[int]], spatial_merge_size: int
) -> torch.Tensor:
    """(h, w) rotary position of every patch, on the CPU.

    Patches are ordered as the vision towers pack them: merge blocks
    contiguous, and each frame of a video repeats its image's positions.
    """
    if isinstance(grid_thw, torch.Tensor):
        grid_thw = grid_thw.tolist()
    pos_ids = []
    for t, h, w in grid_thw:
        base = merge_block_positions(h, w, spatial_merge_size)
        pos_ids.append(base if t == 1 else base.repeat(t, 1))
    return torch.cat(pos_ids, dim=0)


def vision_window_index(
    grid_thw: torch.Tensor | list[list[int]],
    spatial_merge_size: int,
    window_size: int,
    patch_size: int,
) -> tuple[torch.Tensor, list[int]]:
    """Window attention order of the patches, on the CPU.

    Returns the permutation of merge blocks that makes each window's blocks
    contiguous, and the window boundaries in patches (``cu_seqlens``) without
    empty windows.
    """
    if isinstance(grid_thw, torch.Tensor):
        grid_thw = grid_thw.tolist()
    merger_window = window_size // spatial_merge_size // patch_size
    merge_unit = spatial_merge_size**2
    window_index, cu_window_seqlens, offset = [], [0], 0
    for t, h, w in grid_thw:
        h, w = h // spatial_merge_size, w // spatial_merge_size
        pad_h = merger_window - h % merger_window
        pad_w = merger_window - w % merger_window
        index = torch.arange(t * h * w).reshape(t, h, w)
        index = torch.nn.functional.pad(index, (0, pad_w, 0, pad_h), value=-100)
        index = index.reshape(
            t,
            (h + pad_h) // merger_window,
            merger_window,
            (w + pad_w) // merger_window,
            merger_window,
        )
        index = index.permute(0, 1, 3, 2, 4).reshape(
            t, -1, merger_window, merger_window
        )
        seqlens = (index != -100).sum([2, 3]).reshape(-1)
        index = index.reshape(-1)
        window_index.append(index[index != -100] + offset)
        start = cu_window_seqlens[-1]
        for stop in (seqlens.cumsum(0) * merge_unit + start).tolist():
            if stop != cu_window_seqlens[-1]:
                cu_window_seqlens.append(stop)
        offset += t * h * w
    return torch.cat(window_index), cu_window_seqlens


def is_non_idle_and_non_empty(forward_mode, hidden_states):
    return (
        (forward_mode is not None)
        and not forward_mode.is_idle()
        and hidden_states.shape[0] > 0
    )


# Formats whose config says, per layer, whether a MoE router is stored quantized.
ROUTER_QUANT_FORMATS = ("modelslim", "compressed_tensors", "fp8")


def router_quant_config(quant_config):
    """The quantization config a MoE router (``gate`` / ``router``) is built with.

    For ModelSlim, compressed-tensors and FP8 checkpoints, the router is built as the config describes it, so a
    router the checkpoint stores quantized (FP8 codes with a ``weight_scale``, or W4A16 ``weight_packed``) is loaded
    and dequantized with its scales instead of being read as plain numbers or skipped. Other formats, and fp8
    quantization of a 16-bit checkpoint at load, keep the router unquantized. A checkpoint may still store the router
    unquantized although its config would quantize it, so every ``load_weights`` of a model that builds its router
    with this config calls ``unquantize_router_if_stored_so``.
    """
    if quant_config is None or quant_config.get_name() not in ROUTER_QUANT_FORMATS:
        return None
    if (
        quant_config.get_name() == "fp8"
        and not quant_config.is_checkpoint_fp8_serialized
    ):
        return None
    return quant_config


def unquantize_router_if_stored_so(
    model: torch.nn.Module,
    name: str,
    loaded_weight: torch.Tensor,
    params_dict: dict,
    router_suffixes: tuple[str, ...],
) -> None:
    """Called by ``load_weights`` before it loads ``name``. If ``name`` is the ``weight`` of a router built
    quantized and the checkpoint stores it as a 16- or 32-bit float tensor, rebuild the router unquantized, so
    the weight is loaded as stored, and update ``params_dict``."""
    if not name.endswith(".weight") or loaded_weight.dtype not in (
        torch.float16,
        torch.bfloat16,
        torch.float32,
    ):
        return
    prefix = name[: -len(".weight")]
    if not prefix.endswith(router_suffixes):
        return
    from sglang.srt.layers.linear import ReplicatedLinear
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

    try:
        router = model.get_submodule(prefix)
    except AttributeError:
        return
    if not isinstance(router, ReplicatedLinear) or isinstance(
        router.quant_method, UnquantizedLinearMethod
    ):
        return
    parent_name, _, child = prefix.rpartition(".")
    with torch.device(next(router.parameters()).device):
        unquantized = ReplicatedLinear(
            router.input_size,
            router.output_size,
            bias=router.bias is not None,
            params_dtype=router.params_dtype,
            quant_config=None,
            prefix=prefix,
        )
    unquantized.is_moe_router = getattr(router, "is_moe_router", False)
    setattr(model.get_submodule(parent_name), child, unquantized)
    for key in [k for k in params_dict if k.startswith(prefix + ".")]:
        del params_dict[key]
    params_dict.update(
        {f"{prefix}.{k}": v for k, v in unquantized.named_parameters(recurse=False)}
    )
