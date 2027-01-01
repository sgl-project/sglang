# SPDX-License-Identifier: Apache-2.0

import threading
from functools import cache

import torch
from torch.nn import functional as F

from sglang.kernels.jit.utils import load_jit
from sglang.kernels.jit.utils.compile.toolchain import cuda_lib_dir
from sglang.multimodal_gen.runtime.managers.forward_context import (
    get_forward_context_or_none,
)
from sglang.multimodal_gen.runtime.server_args import get_global_server_args
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)

_SUPPORTED_ROWS = (32760, 75600)
_WORKSPACE_BYTES = 1 << 20
_WEIGHT_SHAPES = {(5120, 5120), (13824, 5120), (5120, 13824)}
_STATE = threading.local()


@cache
def _jit_module():
    try:
        return load_jit(
            "wan_sm120_fixed_tile",
            cuda_files=["gemm/wan_sm120_fixed_tile.cuh"],
            cuda_wrappers=[
                ("fixed_tile_linear", "sglang::wan_sm120::fixed_tile_linear")
            ],
            extra_ldflags=[f"-L{cuda_lib_dir()}", "-lcublasLt"],
        )
    except (RuntimeError, OSError) as exc:
        logger.warning("Wan SM120 fixed-tile JIT unavailable: %s", exc)
        return None


@cache
def _is_rtx_5090(device: torch.device) -> bool:
    return (
        torch.cuda.get_device_capability(device) == (12, 0)
        and torch.cuda.get_device_name(device) == "NVIDIA GeForce RTX 5090"
    )


def _supported_service(args) -> bool:
    # Match the resolved pipeline rather than --model-id, which is optional.
    from sglang.multimodal_gen.configs.pipeline_configs.wan import (
        Wan2_2_T2V_A14B_Config,
    )

    return (
        type(args.pipeline_config) is Wan2_2_T2V_A14B_Config
        and args.num_gpus == 1
        and args.lora_path is None
        and not args.lora_paths
        and not args.allow_request_lora_paths
        and not args.enable_torch_compile
        and not args.enable_breakable_cuda_graph
    )


def prepare_wan_sm120_linear(args, device: torch.device) -> None:
    """Build the optional kernel before checkpoint weights occupy host memory."""
    if _supported_service(args) and _is_rtx_5090(device):
        _jit_module()


def try_wan_sm120_linear(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None
) -> torch.Tensor | None:
    if x.ndim not in (2, 3) or (x.ndim == 3 and x.shape[0] != 1):
        return None
    rows = x.shape[-2]
    if (
        bias is None
        or not x.is_cuda
        or rows not in _SUPPORTED_ROWS
        or tuple(weight.shape) not in _WEIGHT_SHAPES
        or x.shape[-1] != weight.shape[1]
        or bias.shape != weight.shape[:1]
        or torch.is_grad_enabled()
        or torch.compiler.is_compiling()
    ):
        return None
    if not all(
        tensor.dtype == torch.bfloat16
        and tensor.device == x.device
        and tensor.is_contiguous()
        and tensor.data_ptr() % 16 == 0
        for tensor in (x, weight, bias)
    ):
        return None
    if (
        not _is_rtx_5090(x.device)
        or not torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
        or torch.backends.cuda.cublaslt_workspace_size() != _WORKSPACE_BYTES
    ):
        return None

    context = get_forward_context_or_none()
    if context is None or context.forward_batch is None or context.quality != "exact":
        return None
    if not _supported_service(get_global_server_args()):
        return None

    with torch.cuda.device(x.device):
        if torch.cuda.is_current_stream_capturing():
            return None
        module = _jit_module()
        if module is None:
            return None
        stream = torch.cuda.current_stream()
        key = x.device, stream.cuda_stream, rows, tuple(weight.shape)
        workspaces = _STATE.__dict__.setdefault("workspaces", {})
        first_use = key not in workspaces
        workspace = workspaces.get(key)
        if not first_use and workspace is None:
            return None

        reference = None
        if first_use:
            # Retain the ordinary result if the extra parity buffer does not fit.
            reference = F.linear(x, weight, bias)
        try:
            if first_use:
                workspace = torch.empty(
                    _WORKSPACE_BYTES, dtype=torch.uint8, device=x.device
                )
            out = x.new_empty((*x.shape[:-1], weight.shape[0]))
        except torch.OutOfMemoryError:
            if not first_use:
                raise
            logger.warning(
                "Wan SM120 fixed-tile linear parity buffer unavailable for %s, rows=%s",
                key[-1],
                rows,
            )
            workspaces[key] = None
            return reference

        status = module.fixed_tile_linear(
            out.view(rows, -1), x.view(rows, -1), weight, bias, workspace
        )
        if status:
            logger.warning(
                "Wan SM120 fixed-tile linear unavailable for %s, status %s, rows=%s",
                key[-1],
                status,
                rows,
            )
            workspaces[key] = None
            return reference
        if reference is not None:
            if not torch.equal(out.view(torch.int16), reference.view(torch.int16)):
                logger.warning(
                    "Wan SM120 fixed-tile linear failed Torch parity for %s, rows=%s",
                    key[-1],
                    rows,
                )
                workspaces[key] = None
                return reference
            logger.info(
                "Wan SM120 fixed-tile linear verified Torch parity for %s, rows=%s",
                key[-1],
                rows,
            )
            workspaces[key] = workspace
        return out
