"""Run MiniMax M3.1 packed NVFP4 experts on the arch35 W4A8 MXFP MoE kernels."""

import torch

from sglang.srt.hardware_backend.npu.moe import standard_dispatch
from sglang.srt.hardware_backend.npu.quantization.moe_utils import (
    create_ascend_moe_runner,
)
from sglang.srt.hardware_backend.npu.utils import is_npu_arch35
from sglang.srt.layers.moe.utils import get_moe_runner_backend
from sglang.srt.layers.quantization.compressed_tensors.schemes import (
    CompressedTensorsW4A4Nvfp4MoE,
)
from sglang.srt.layers.quantization.dequantization import dequantize_nvfp4


def _decode_experts(
    packed: torch.Tensor, scales: torch.Tensor, global_scales: torch.Tensor
) -> torch.Tensor:
    """Decode one TP shard, preserving the separate gate and up encode scales."""
    experts, rows, packed_k = packed.shape
    # w13 has two global scales per expert, w2 has one.
    groups = global_scales.numel()
    weights = packed.reshape(groups, -1, packed_k)
    blocks = scales.reshape(groups, -1, scales.shape[-1])
    decode = global_scales.float().reciprocal().view(groups, 1, 1)
    out = torch.empty(
        experts, rows, 2 * packed_k, dtype=torch.bfloat16, device=packed.device
    )
    dest = out.view(groups, -1, 2 * packed_k)
    # Bound the temporary FP32 tensors and int64 lookup indices during unpack.
    for start in range(0, groups, 8):
        part = slice(start, start + 8)
        dest[part] = dequantize_nvfp4(weights[part], blocks[part], decode[part])
    return out


class NPUMiniMaxNvfp4MoE(CompressedTensorsW4A4Nvfp4MoE):
    """Keep the checkpoint's packed TP loader, then quantize each local shard once."""

    requires_blackwell = False

    def __init__(self):
        if not is_npu_arch35():
            raise ValueError("MiniMax M3.1 NVFP4 experts require arch35 on NPU")
        backend = get_moe_runner_backend()
        if not (backend.is_auto() or backend.is_ascend()):
            raise ValueError("MiniMax M3.1 on NPU requires the Ascend MoE runner")
        super().__init__()

    @property
    def load_up_proj_weight_first(self) -> bool:
        return False

    def create_moe_runner(self, layer, moe_runner_config):
        from sglang.srt.hardware_backend.npu.quantization.moe_methods import (
            NPUW4A8MXFP4MoEMethod,
        )

        self.runner = create_ascend_moe_runner(
            layer,
            moe_runner_config,
            w13_kernel=NPUW4A8MXFP4MoEMethod(weight_prefix="w13"),
            w2_kernel=NPUW4A8MXFP4MoEMethod(weight_prefix="w2"),
        )

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        for prefix in ("w13", "w2"):
            weight = _decode_experts(
                getattr(layer, f"{prefix}_weight_packed"),
                getattr(layer, f"{prefix}_weight_scale"),
                getattr(layer, f"{prefix}_weight_global_scale"),
            )
            setattr(
                layer,
                f"{prefix}_weight",
                torch.nn.Parameter(weight, requires_grad=False),
            )
            delattr(layer, f"{prefix}_weight_packed")
            # Both activation and weight scales now come from the MX kernels.
            delattr(layer, f"{prefix}_input_global_scale")
            delattr(layer, f"{prefix}_weight_global_scale")
            getattr(layer, f"{prefix}_kernel").process_weights_after_loading(
                layer, prefix
            )
            del weight  # Release the BF16 buffer before decoding the next projection.
        # Keep the no-A2A routing quantization identical to W8A8.
        standard_dispatch.set_dispatch_dtype(layer, "mxfp8")

    def apply_weights(self, layer, dispatch_output):
        return self.runner.run(dispatch_output, layer)
