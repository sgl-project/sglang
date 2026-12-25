import math
from functools import lru_cache
from typing import Optional

import torch

from sglang.srt.hardware_backend.npu.moe.shared_expert_utils import (
    has_aclnn_kernel,
    projection_kernel,
)
from sglang.srt.hardware_backend.npu.quantization.dtype_utils import (
    _get_float8_e8m0fnu_dtype,
)


def is_mxfp8_shared_expert(mlp) -> bool:
    from sglang.srt.hardware_backend.npu.quantization.linear_method_npu import (
        NPUMXFP8LinearMethod,
    )

    for projection in (mlp.gate_up_proj, mlp.down_proj):
        if not isinstance(projection_kernel(projection), NPUMXFP8LinearMethod):
            return False
        if getattr(projection, "mxfp8_tp_padding", None):
            return False
    return True


@lru_cache(maxsize=1)
def _swiglu_mx_quant_op():
    op = getattr(torch.ops.npu, "npu_swiglu_mx_quant", None)
    if op is None or _get_float8_e8m0fnu_dtype() is None:
        return None

    schema = op.default._schema
    arguments = {arg.name: str(arg.type) for arg in schema.arguments}
    required = {
        "activate_left",
        "swiglu_mode",
        "clamp_limit",
        "glu_alpha",
        "glu_bias",
        "round_mode",
        "scale_alg",
    }
    if (
        len(schema.returns) != 2
        or arguments.get("dst_type") != "int"
        or not required.issubset(arguments)
    ):
        return None

    return op if has_aclnn_kernel("aclnnSwigluMxQuant") else None


def try_swiglu_mxfp8(gate_up: torch.Tensor, limit: Optional[float]):
    if (
        gate_up.ndim != 2
        or gate_up.dtype != torch.bfloat16
        or not gate_up.is_contiguous()
        or gate_up.shape[0] == 0
        or gate_up.shape[1] == 0
        or gate_up.shape[1] % 128
        or (limit is not None and (not math.isfinite(limit) or limit <= 0))
    ):
        return None

    op = _swiglu_mx_quant_op()
    if op is None:
        return None
    # 292 is the torch_npu E4M3FN enum for the integer dst_type ABI.
    return op(
        gate_up,
        activate_left=True,
        swiglu_mode=0 if limit is None else 2,
        clamp_limit=7.0 if limit is None else float(limit),
        glu_alpha=1.0,
        glu_bias=0.0,
        dst_type=292,
        round_mode="rint",
        scale_alg=0,
    )


def tiled_shared_expert(mlp, hidden_states: torch.Tensor, tile_rows: int):
    """Run the replicated shared MLP, optionally bounding its row workspace.

    Zero disables tiling while retaining the fused SwiGLU quantization path.
    The output must survive routed MoE (which may mutate its input), but
    intermediate tensors need not.
    """
    if tile_rows < 0:
        raise ValueError("shared expert tile_rows must be non-negative")
    rows = hidden_states.shape[0]
    if tile_rows == 0 or rows <= tile_rows:
        return mlp(hidden_states, fuse_npu_swiglu_quant=True)

    output = None
    for start in range(0, rows, tile_rows):
        end = min(start + tile_rows, rows)
        tile = mlp(hidden_states[start:end], fuse_npu_swiglu_quant=True)
        if output is None:
            output = tile.new_empty((rows, *tile.shape[1:]))
        output[start:end].copy_(tile)
        del tile
    return output


def launch_tiled_shared_expert(
    mlp, hidden_states: torch.Tensor, tile_rows: int, *, overlap_stream=None
):
    """Optionally enqueue shared-expert computation on a side stream.

    The caller must wait for the returned stream after routing and before
    routed experts can mutate the input. Keep both cross-stream tensors alive.
    """
    if overlap_stream is None:
        return tiled_shared_expert(mlp, hidden_states, tile_rows), None

    compute_stream = torch.npu.current_stream()
    overlap_stream.wait_stream(compute_stream)
    with torch.npu.stream(overlap_stream):
        hidden_states.record_stream(overlap_stream)
        output = tiled_shared_expert(mlp, hidden_states, tile_rows)
    output.record_stream(compute_stream)
    return output, overlap_stream
