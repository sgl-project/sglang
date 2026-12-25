"""Online W4A8 for Ascend, selected by ``--quantization mxfp_w4a8``."""

from __future__ import annotations

import logging
from typing import Optional

import torch

from sglang.srt.layers.quantization.base_config import (
    QuantizeMethodBase,
)
from sglang.srt.layers.quantization.npu_mxfp4_utils import (
    MXFP4_BLOCK_SIZE,
    NpuMxfp4ConfigBase,
    local_input_size,
)
from sglang.srt.layers.quantization.unquant import (
    UnquantizedFusedMoEMethod,
    UnquantizedLinearMethod,
)
from sglang.srt.layers.quantization.utils import is_layer_skipped
from sglang.srt.utils import is_npu

logger = logging.getLogger(__name__)


class Mxfp4W4A8Config(NpuMxfp4ConfigBase):
    """Online MXFP4 weights and dynamic MXFP8 activations for Linear and MoE."""

    @classmethod
    def get_name(cls) -> str:
        return "mxfp_w4a8"

    def get_quant_method(
        self, layer: torch.nn.Module, prefix: str
    ) -> Optional[QuantizeMethodBase]:
        from sglang.srt.layers.linear import LinearBase
        from sglang.srt.layers.moe.fused_moe_triton import FusedMoE

        if isinstance(layer, LinearBase):
            if is_layer_skipped(
                prefix,
                self.ignored_layers,
                fused_mapping=self.packed_modules_mapping,
            ):
                return UnquantizedLinearMethod()
            # FP4 matmul cannot handle a partial K block (e.g. visual K=4304).
            local_k = local_input_size(layer)
            if local_k % MXFP4_BLOCK_SIZE != 0:
                logger.warning(
                    "mxfp_w4a8: skipping %s (local_input_size=%d not a multiple of %d); "
                    "falling back to unquantized precision.",
                    prefix,
                    local_k,
                    MXFP4_BLOCK_SIZE,
                )
                return UnquantizedLinearMethod()
            if is_npu():
                from sglang.srt.hardware_backend.npu.quantization.linear_method_npu import (
                    NPUMXFP4W4A8LinearMethod,
                )

                return NPUMXFP4W4A8LinearMethod(self)
            raise NotImplementedError(
                "mxfp_w4a8 (MXFP4 weights + MXFP8 activations, W4A8) is currently "
                "only implemented for the Ascend NPU backend; no CUDA/other-device "
                "kernel exists yet. Add a device branch here when one lands."
            )
        elif isinstance(layer, FusedMoE):
            if is_layer_skipped(
                prefix,
                self.ignored_layers,
                fused_mapping=self.packed_modules_mapping,
            ):
                return UnquantizedFusedMoEMethod(layer.use_flashinfer_trtllm_moe)
            if is_npu():
                from sglang.srt.hardware_backend.npu.quantization.online_moe_methods import (
                    NPUW4A8MXFP4OnlineMoEMethod,
                )

                return NPUW4A8MXFP4OnlineMoEMethod(self)
            raise NotImplementedError(
                "mxfp_w4a8 (MXFP4 weights + MXFP8 activations, W4A8) FusedMoE is "
                "currently only implemented for the Ascend NPU backend; no "
                "CUDA/other-device kernel exists yet."
            )
        return None
