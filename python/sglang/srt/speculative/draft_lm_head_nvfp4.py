"""Draft-private NVFP4 lm_head for MTP.

The draft reads the full lm_head once per draft step. The target keeps its own
BF16 head for verification, so only the acceptance length can change.
"""

from __future__ import annotations

import contextlib
import copy
import logging
from typing import TYPE_CHECKING, ContextManager, Optional

import torch
from torch import nn

from sglang.srt.constants import GPU_MEMORY_TYPE_WEIGHTS
from sglang.srt.environ import envs
from sglang.srt.layers.quantization.base_config import QuantizeMethodBase
from sglang.srt.layers.quantization.marlin_utils_fp4 import (
    apply_fp4_marlin_linear,
    prepare_nvfp4_layer_for_marlin,
)

if TYPE_CHECKING:
    from sglang.srt.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter

logger = logging.getLogger(__name__)

_FP4_MAX = 6.0
_E4M3_MAX = 448.0
_BLOCK = 16
# Midpoints between the E2M1 magnitudes 0, 0.5, 1, 1.5, 2, 3, 4, 6.
_E2M1_MIDPOINTS = (0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0)
_MARLIN_PARAMS = ("weight", "weight_scale", "weight_global_scale")
# Set on parameters a draft derives from the target (read by direct weight updates).
DERIVED_WEIGHT_COPY = "derived_weight_copy"


def derived_weights_region(
    memory_saver_adapter: Optional[TorchMemorySaverAdapter],
) -> ContextManager:
    """Allocate a draft's copies of target weights in the memory saver's weights
    region, so releasing the weights releases them too."""
    if memory_saver_adapter is None:
        return contextlib.nullcontext()
    from sglang.srt.runtime_context import get_exec

    features = get_exec().features
    return memory_saver_adapter.region(
        GPU_MEMORY_TYPE_WEIGHTS,
        enable_cpu_backup=features.enable_weights_cpu_backup
        or features.enable_draft_weights_cpu_backup,
    )


def nvfp4_draft_lm_head_applies(head: nn.Module, *, draft_arch: str) -> bool:
    from sglang.srt.layers.quantization.unquant import (
        get_bf16_gemm_backend,
        sm120_qwen_request_rows,
    )
    from sglang.srt.layers.vocab_parallel_embedding import ParallelLMHead
    from sglang.srt.runtime_context import get_exec, get_parallel, get_schedule

    is_qwen = sm120_qwen_request_rows() > 0
    if not is_qwen and draft_arch not in ("Mistral5ForCausalLMMTP", "MistralLarge5MTP"):
        return False
    if envs.SGLANG_DISABLE_SM120_DRAFT_LM_HEAD_NVFP4.get() or not isinstance(
        head, ParallelLMHead
    ):
        return False
    weight = getattr(head, "weight", None)
    if weight is None or weight.dtype != torch.bfloat16 or not weight.is_cuda:
        return False

    capability = torch.cuda.get_device_capability(weight.device)
    if is_qwen:
        return capability == (12, 0)

    return (
        capability in ((12, 0), (12, 1))
        and weight.shape == (262144, 3072)
        and get_parallel().tp_size == 1
        and 0 < (get_schedule().max_running_requests or 0) <= 128
        and get_bf16_gemm_backend().is_auto()
        and not get_exec().deterministic.enable_deterministic_inference
    )


@torch.no_grad()
def quantize_nvfp4(
    weight: torch.Tensor, *, chunk_rows: int = 4096
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """[N, K] float weight -> ModelOpt NVFP4 (packed [N, K/2] uint8, e4m3 [N, K/16], fp32 decode scale)."""
    rows, cols = weight.shape
    if cols % _BLOCK:
        raise ValueError(f"NVFP4 needs K % {_BLOCK} == 0, got K={cols}.")
    chunks = weight.split(chunk_rows)
    amax = torch.stack([chunk.abs().amax() for chunk in chunks]).amax().float()
    global_scale = torch.where(
        amax > 0, amax / (_E4M3_MAX * _FP4_MAX), torch.ones_like(amax)
    )
    midpoints = torch.tensor(_E2M1_MIDPOINTS, device=weight.device)
    packed = torch.empty(rows, cols // 2, dtype=torch.uint8, device=weight.device)
    block_scales = torch.empty(
        rows, cols // _BLOCK, dtype=torch.float8_e4m3fn, device=weight.device
    )
    for i, chunk in enumerate(chunks):
        start = i * chunk_rows
        w = chunk.float().view(-1, cols // _BLOCK, _BLOCK)
        scale = (w.abs().amax(-1) / _FP4_MAX / global_scale).to(torch.float8_e4m3fn)
        block_scales[start : start + chunk_rows] = scale
        step = (scale.float() * global_scale).unsqueeze(-1)
        q = torch.where(step > 0, w / step, torch.zeros_like(w))
        code = torch.bucketize(q.abs().clamp_max(_FP4_MAX), midpoints).to(torch.uint8)
        code |= ((q < 0) & (code > 0)).to(torch.uint8) << 3
        code = code.view(code.shape[0], cols)
        # ModelOpt packing: the even element sits in the low nibble.
        packed[start : start + chunk_rows] = code[:, 0::2] | (code[:, 1::2] << 4)
    return packed, block_scales, global_scale


class Nvfp4DraftLmHeadMethod(QuantizeMethodBase):
    """Runs the packed draft copy; the inherited load hooks are no-ops, since a
    weight reload's post-processing must not re-pack it."""

    def apply(
        self,
        layer: nn.Module,
        x: torch.Tensor,
        bias: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return apply_fp4_marlin_linear(
            input=x,
            weight=layer.weight,
            weight_scale=layer.weight_scale,
            weight_global_scale=layer.weight_global_scale,
            workspace=layer.workspace,
            size_n=layer.output_size_per_partition,
            size_k=layer.input_size_per_partition,
            bias=bias,
        )


def _marlin_nvfp4(weight: torch.Tensor) -> nn.Module:
    """Quantize `weight` and repack it into the NVFP4 Marlin layout."""
    packed, block_scales, global_scale = quantize_nvfp4(weight)
    layer = nn.Module()
    layer.weight = nn.Parameter(packed, requires_grad=False)
    layer.weight_scale = nn.Parameter(block_scales, requires_grad=False)
    layer.weight_global_scale = nn.Parameter(global_scale, requires_grad=False)
    layer.params_dtype = weight.dtype
    layer.output_size_per_partition, layer.input_size_per_partition = weight.shape
    prepare_nvfp4_layer_for_marlin(layer)
    for name in _MARLIN_PARAMS:
        setattr(getattr(layer, name), DERIVED_WEIGHT_COPY, True)
    return layer


def make_nvfp4_draft_lm_head(
    source: nn.Module,
    *,
    memory_saver_adapter: Optional[TorchMemorySaverAdapter] = None,
) -> nn.Module:
    """A copy of `source` (a BF16 ParallelLMHead) whose GEMM runs NVFP4 Marlin."""
    weight = source.weight.data
    head = copy.copy(source)
    # Fresh registries so the copy never writes into the (possibly shared) source.
    head._parameters = {}
    head._buffers = dict(source._buffers)
    head._modules = {}
    # The target's quant config (e.g. FP8) does not describe this NVFP4 copy.
    head.quant_config = None
    with derived_weights_region(memory_saver_adapter):
        marlin = _marlin_nvfp4(weight)
    for name in _MARLIN_PARAMS:
        setattr(head, name, getattr(marlin, name))
    head.workspace = marlin.workspace
    head.params_dtype = weight.dtype
    head.output_size_per_partition, head.input_size_per_partition = weight.shape
    head.quant_method = Nvfp4DraftLmHeadMethod()
    logger.info(
        "Draft lm_head quantized to NVFP4 for the draft: %s rows, %.2f GB -> %.2f GB.",
        weight.shape[0],
        weight.numel() * weight.element_size() / 1e9,
        (head.weight.numel() * 4 + head.weight_scale.numel()) / 1e9,
    )
    return head


@torch.no_grad()
def refresh_nvfp4_draft_lm_head(head: nn.Module, weight: torch.Tensor) -> None:
    """Re-quantize `weight` into `head`'s buffers in place; captured graphs keep their pointers."""
    if tuple(weight.shape) != (
        head.output_size_per_partition,
        head.input_size_per_partition,
    ):
        raise ValueError(
            f"Draft lm_head refresh got shape {tuple(weight.shape)}, expected "
            f"{(head.output_size_per_partition, head.input_size_per_partition)}."
        )
    marlin = _marlin_nvfp4(weight)
    for name in _MARLIN_PARAMS:
        getattr(head, name).data.copy_(getattr(marlin, name).data)


def refresh_draft_lm_head_from_target(
    *,
    head: nn.Module,
    target_model: nn.Module,
    hot_token_id: torch.Tensor | None,
) -> None:
    """Re-quantize the draft copy from the target's current head, hot rows only if mapped."""
    from sglang.srt.speculative.pp_draft_embedding import (
        resolve_target_embed_and_head,
    )

    # The target getter only: the draft resolver may reload the draft's
    # embedding from the checkpoint on a PP stage without one.
    _, weight = resolve_target_embed_and_head(target_model)
    if hot_token_id is not None:
        weight = weight[hot_token_id]
    refresh_nvfp4_draft_lm_head(head, weight)
