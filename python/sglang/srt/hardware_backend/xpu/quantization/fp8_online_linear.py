# SPDX-License-Identifier: Apache-2.0
"""Online FP8 linear layers on Intel XPU: quantize each weight while it loads.

``--quantization fp8`` on an unquantized (BF16) checkpoint allocates every linear
weight in the checkpoint dtype and quantizes it after loading, so loading peaks
at the full BF16 model size; a model whose FP8 weights fit can still run out of
memory while it is built or loaded. Here each weight starts on the meta device
and is materialized, filled by the layer's own weight loader and quantized as
soon as this rank's copy is complete, as ``XPUOnlineFp8MoEMethod`` does for the
experts. The quantization is the per-output-channel
``per_token_group_quant_fp8`` of ``Fp8LinearMethod.process_weights_after_loading``,
so the weights and scales are the same.

``Fp8Config.get_quant_method`` selects ``XPUOnlineFp8LinearMethod`` on XPU when
the checkpoint is not FP8 and the weights are not block-quantized. The weights
stay on the meta device until they load, so the method falls back to
``Fp8LinearMethod``'s allocation and after-loading quantization wherever
something touches them before that: load formats that do not call the weight
loaders (``--load-format dummy`` among them), CPU offloading (the offloaders move
parameters as layers are built) and layers built off the XPU.
"""

from __future__ import annotations

import threading
from typing import Callable

import torch
from torch.nn import Parameter

from sglang.kernels.ops.quantization.fp8_kernel import (
    fp8_dtype,
    per_token_group_quant_fp8,
)
from sglang.srt.hardware_backend.xpu.quantization.fp8_online_moe import (
    _WEIGHT_LOADER_FORMATS,
    _load_format,
)
from sglang.srt.hardware_backend.xpu.quantization.fp8_w8a16 import (
    prepare_xpu_fp8_w8a16_layer,
)
from sglang.srt.layers.parameter import ModelWeightParameter
from sglang.srt.layers.quantization.fp8 import Fp8LinearMethod
from sglang.srt.layers.quantization.online_quantization import CopyNumelCounter
from sglang.srt.runtime_context import get_exec


class XPUOnlineFp8LinearMethod(Fp8LinearMethod):
    """``Fp8LinearMethod`` for an unquantized checkpoint on XPU: each weight is
    quantized while it loads instead of after loading."""

    def create_weights(self, layer: torch.nn.Module, *args, **kwargs):
        super().create_weights(layer, *args, **kwargs)
        _install_online_loader(layer)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if not getattr(layer, "xpu_online_fp8_linear", False):
            super().process_weights_after_loading(layer)
            return
        weight = layer.weight
        if not getattr(weight, "xpu_online_fp8_quantized", False):
            if weight.dtype == fp8_dtype:
                return  # Already processed.
            # Not (completely) loaded while loading: quantize what is there.
            _quantize(layer)
        # The layout Fp8LinearMethod.process_weights_after_loading leaves.
        qweight = Parameter(layer.weight.data.t(), requires_grad=False)
        # Keep the wrapped loader, so a weight reload quantizes again.
        qweight.weight_loader = layer.xpu_online_fp8_loader
        layer.weight = qweight
        layer.weight_scale = Parameter(
            layer.weight_scale.data.t().contiguous(), requires_grad=False
        )
        layer.input_scale = None
        self._prepare_xpu_weight_scale(layer)
        # As Fp8LinearMethod.process_weights_after_loading ends on XPU: apply()
        # reads layer.xpu_fp8_w8a16 whenever W8A16 is enabled.
        if self.use_xpu_w8a16:
            prepare_xpu_fp8_w8a16_layer(layer, self.block_quant)


def _install_online_loader(layer: torch.nn.Module) -> None:
    """Move ``layer.weight`` to the meta device and wrap its weight loader.

    Layers not on the XPU, CPU offloading and load formats that do not call the
    weight loaders keep quantizing after loading. Sets
    ``layer.xpu_online_fp8_linear`` when the loader is installed.
    """
    weight = layer.weight
    if (
        weight.device.type != "xpu"
        or _offloads_parameters()
        or _load_format() not in _WEIGHT_LOADER_FORMATS
    ):
        return
    layer.xpu_online_fp8_shape = weight.shape
    layer.xpu_online_fp8_dtype = weight.dtype
    layer.xpu_online_fp8_device = weight.device
    loader = _online_weight_loader(layer, weight.weight_loader, threading.Lock())
    layer.xpu_online_fp8_loader = loader
    layer.weight = _weight_param(torch.empty_like(weight, device="meta"), loader)
    layer.xpu_online_fp8_linear = True


def _offloads_parameters() -> bool:
    """CPU offloading (OffloaderV1 ``--cpu-offload-gb``, OffloaderV2
    ``--offload-group-size``) copies or moves parameters while the layers are
    built, before any weight is loaded."""
    offload = get_exec().offload
    return offload.cpu_offload_gb > 0 or offload.offload_group_size > 0


def _weight_param(data: torch.Tensor, loader: Callable) -> ModelWeightParameter:
    # The layer's weight_loader_v2 loads through the parameter's own methods.
    return ModelWeightParameter(
        data=data, input_dim=1, output_dim=0, weight_loader=loader
    )


def _online_weight_loader(
    layer: torch.nn.Module, original_weight_loader: Callable, lock: threading.Lock
) -> Callable:
    loaded_numel = 0

    def online_fp8_linear_weight_loader(param, loaded_weight, *args, **kwargs):
        nonlocal loaded_numel
        with lock:
            weight = layer.weight
            if not getattr(weight, "xpu_online_fp8_source", False):
                # First shard, or a reload after quantization.
                weight = _weight_param(
                    torch.empty(
                        layer.xpu_online_fp8_shape,
                        dtype=layer.xpu_online_fp8_dtype,
                        device=layer.xpu_online_fp8_device,
                    ),
                    online_fp8_linear_weight_loader,
                )
                weight.xpu_online_fp8_source = True
                layer.weight = weight
                loaded_numel = 0

            # The original loader narrows for TP and places fused shards, so
            # count what it copies rather than what arrives.
            counter = CopyNumelCounter()
            with counter:
                original_weight_loader(weight, loaded_weight, *args, **kwargs)
            loaded_numel += counter.copied_numel
            if loaded_numel == weight.numel():
                _quantize(layer)

    return online_fp8_linear_weight_loader


def _quantize(layer: torch.nn.Module) -> None:
    """Quantize ``layer.weight`` per output channel, as
    ``Fp8LinearMethod.process_weights_after_loading`` does on XPU."""
    weight = layer.weight
    if weight.is_meta:
        # Never loaded (the checkpoint lacks this weight): small random values,
        # as initialize_dummy_weights gives unquantized weights.
        source = torch.empty(
            layer.xpu_online_fp8_shape,
            dtype=layer.xpu_online_fp8_dtype,
            device=layer.xpu_online_fp8_device,
        ).uniform_(-1e-3, 1e-3)
    else:
        source = weight.data
    qweight, weight_scale = per_token_group_quant_fp8(source, source.shape[-1])
    layer.weight = _weight_param(qweight, layer.xpu_online_fp8_loader)
    layer.weight.xpu_online_fp8_quantized = True
    layer.weight_scale = Parameter(weight_scale, requires_grad=False)
