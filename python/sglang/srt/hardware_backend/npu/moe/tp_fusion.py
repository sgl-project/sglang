from functools import cache, lru_cache
from types import SimpleNamespace

import torch

from sglang.srt.hardware_backend.npu.moe.shared_expert_utils import (
    has_aclnn_kernel,
    projection_kernel,
)


def shared_gmm1_weight_views(weight, weight_scale):
    # CANN checks full batch strides even for the singleton expert dimension.
    return (
        weight.transpose(0, 1).unsqueeze(0).transpose(1, 2),
        weight_scale.transpose(0, 1).unsqueeze(0).transpose(1, 2),
    )


@cache
def _gmm1_kernel(packed: bool):
    from sglang.srt.hardware_backend.npu.quantization.moe_methods import (
        NPUMXFP8MoEMethod,
        NPUW4A8MXFP4MoEMethod,
    )

    return NPUW4A8MXFP4MoEMethod() if packed else NPUMXFP8MoEMethod("w13")


@lru_cache(maxsize=8)
def _group_end(rows, device, stream):
    # A stream-local entry is ready for reuse without a cross-stream wait.
    return torch.full((1,), rows, dtype=torch.int64, device=device)


def try_shared_gmm1(mlp, x: torch.Tensor):
    from sglang.srt.hardware_backend.npu.quantization.dtype_utils import (
        _get_float4_e2m1fn_x2_dtype,
        _get_float8_e8m0fnu_dtype,
    )
    from sglang.srt.hardware_backend.npu.quantization.linear_method_npu import (
        NPUMXFP4W4A8OfflineLinearMethod,
        NPUMXFP8LinearMethod,
    )
    from sglang.srt.hardware_backend.npu.utils import is_npu_arch35
    from sglang.srt.model_executor.runner_utils.capture_mode import get_is_capture_mode
    from sglang.srt.model_executor.runner_utils.prefill_graph import (
        is_in_prefill_graph_scope,
    )

    if (
        x.device.type != "npu"
        or x.ndim != 2
        or x.dtype != torch.bfloat16
        or not x.is_contiguous()
        or not is_npu_arch35()
        or get_is_capture_mode()
        or is_in_prefill_graph_scope()
        or torch.npu.is_current_stream_capturing()
        or mlp.swiglu_limit is not None
        or not hasattr(torch.ops.npu, "npu_grouped_matmul_swiglu_quant_v2")
        or _get_float8_e8m0fnu_dtype() is None
    ):
        return None

    gate, down = mlp.gate_up_proj, mlp.down_proj
    kernel = projection_kernel(gate)
    packed = isinstance(kernel, NPUMXFP4W4A8OfflineLinearMethod)
    if (
        not isinstance(kernel, (NPUMXFP8LinearMethod, NPUMXFP4W4A8OfflineLinearMethod))
        or not isinstance(projection_kernel(down), NPUMXFP8LinearMethod)
        or gate.bias is not None
        or getattr(gate, "mxfp8_tp_padding", None)
        or getattr(down, "mxfp8_tp_padding", None)
        or (packed and _get_float4_e2m1fn_x2_dtype() is None)
    ):
        return None

    scale = gate.weight_scale if packed else gate.weight_scale_inv
    weight, scale = shared_gmm1_weight_views(gate.weight, scale)
    _, stored_k, n = weight.shape
    k = x.shape[1]
    if (
        k != stored_k * (2 if packed else 1)
        or k % 64
        or n % 128
        or weight.dtype
        not in (
            (torch.float8_e4m3fn, torch.uint8) if packed else (torch.float8_e4m3fn,)
        )
        or weight.device != x.device
        or scale.device != x.device
        or scale.dtype not in (torch.uint8, _get_float8_e8m0fnu_dtype())
        or scale.shape != (1, k // 64, n, 2)
        or weight.stride() != (stored_k * n, 1, stored_k)
        or scale.stride() != (n * (k // 32), 2, k // 32, 1)
    ):
        return None

    import torch_npu

    nz = torch_npu.get_npu_format(weight) in (29, 50)
    symbol = (
        "aclnnGroupedMatmulSwigluQuantWeightNzV2"
        if nz
        else "aclnnGroupedMatmulSwigluQuantV2"
    )
    if not has_aclnn_kernel(symbol):
        return None

    info = SimpleNamespace(w13_weight=weight, w13_weight_scale=scale)
    # A singleton count is already cumulative. Avoid launching cumsum.
    ends = _group_end(x.shape[0], x.device, torch.npu.current_stream(x.device))
    operand = _gmm1_kernel(packed).apply_fused_gmm1_swiglu(
        info, x, ends, None, group_list_type=0
    )
    return down(operand)[0]
