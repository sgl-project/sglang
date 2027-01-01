# SPDX-License-Identifier: Apache-2.0

import threading
from functools import cache

import torch
from torch.nn import functional as F

from sglang.kernels.jit.utils import load_jit
from sglang.kernels.jit.utils.compile.toolchain import cuda_lib_dir
from sglang.kernels.ops.diffusion import BitExactFusionGate
from sglang.multimodal_gen.configs.pipeline_configs.wan import Wan2_2_T2V_A14B_Config
from sglang.multimodal_gen.runtime.breakable_cuda_graph.replay_token import (
    get_request_lora_graph_key,
)
from sglang.multimodal_gen.runtime.cache.conditioning import conditioning_weights_epoch
from sglang.multimodal_gen.runtime.managers.forward_context import (
    get_forward_context_or_none,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.component_manager import (
    peek_global_component_residency_manager,
)
from sglang.multimodal_gen.runtime.pipelines_core.composed_pipeline_base import (
    ComposedPipelineBase,
)
from sglang.multimodal_gen.runtime.pipelines_core.lora.pipeline import LoRAPipeline
from sglang.multimodal_gen.runtime.server_args import get_global_server_args
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger
from sglang.srt.environ import envs

logger = init_logger(__name__)

_SUPPORTED_ROWS = (32760, 75600)
_WORKSPACE_BYTES = 1 << 20
_WEIGHT_SHAPES = {(5120, 5120), (13824, 5120), (5120, 13824)}


class _ThreadState(threading.local):
    def __init__(self) -> None:
        self.weights_epoch: int | None = None
        self.gates: dict[tuple, BitExactFusionGate] = {}
        self.workspaces: dict[tuple, torch.Tensor] = {}

    def clear(self) -> None:
        if self.gates or self.workspaces:
            self.gates.clear()
            self.workspaces.clear()
        self.weights_epoch = None


_STATE = _ThreadState()


def _bit_exact_bf16(a: torch.Tensor, b: torch.Tensor) -> bool:
    # Include signed zero and NaN payloads in the first-use check.
    return torch.equal(a.view(torch.int16), b.view(torch.int16))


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
        if envs.SGLANG_CRASH_ON_JIT_COMPILE.get():
            raise
        logger.warning("Wan SM120 fixed-tile JIT unavailable: %s", exc)
        return None


@cache
def _is_rtx_5090(device: torch.device) -> bool:
    return (
        torch.cuda.get_device_capability(device) == (12, 0)
        and torch.cuda.get_device_name(device) == "NVIDIA GeForce RTX 5090"
    )


def _current_pipeline():
    manager = peek_global_component_residency_manager()
    return None if manager is None else manager.pipeline


def _has_live_lora(pipeline) -> bool:
    if get_request_lora_graph_key() is not None:
        return True
    if pipeline is None:
        return False
    if isinstance(pipeline, LoRAPipeline):
        return (
            pipeline.lora_initialized
            or bool(pipeline.cur_adapter_name)
            or bool(pipeline.cur_adapter_config)
            or any(pipeline.is_lora_merged.values())
            or pipeline._request_lora is not None
        )
    if isinstance(pipeline, ComposedPipelineBase):
        return pipeline.is_lora_set()
    return False


def _supported_service(args, *, pipeline=None) -> bool:
    # Match the resolved pipeline rather than --model-id, which is optional.
    return (
        type(args.pipeline_config) is Wan2_2_T2V_A14B_Config
        and args.num_gpus == 1
        and args.lora_path is None
        and not args.lora_paths
        and not args.allow_request_lora_paths
        and not _has_live_lora(pipeline)
        and not args.enable_torch_compile
        and not args.enable_breakable_cuda_graph
    )


def _gate_for_key(key: tuple) -> BitExactFusionGate:
    epoch = conditioning_weights_epoch()
    if _STATE.weights_epoch != epoch:
        _STATE.clear()
        _STATE.weights_epoch = epoch
    gate = _STATE.gates.get(key)
    if gate is None:
        _, _, rows, weight_shape = key
        gate = BitExactFusionGate(
            f"Wan SM120 fixed-tile linear ({weight_shape}, rows={rows})"
        )
        _STATE.gates[key] = gate
    return gate


def _run_fixed_tile(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor,
    *,
    rows: int,
    weight_shape: tuple[int, ...],
    module,
    stream_id: int,
) -> torch.Tensor | None:
    key = (x.device, stream_id, rows, weight_shape)
    gate = _gate_for_key(key)
    if not gate.can_attempt_once():
        return None

    needs_verify = not gate.verified
    # Retain the ordinary result if the extra parity buffer does not fit.
    reference = F.linear(x, weight, bias) if needs_verify else None
    try:
        workspace = (
            torch.empty(_WORKSPACE_BYTES, dtype=torch.uint8, device=x.device)
            if needs_verify
            else _STATE.workspaces[key]
        )
        out = x.new_empty((*x.shape[:-1], weight.shape[0]))
    except torch.OutOfMemoryError:
        if not needs_verify:
            raise
        logger.warning(
            "Wan SM120 fixed-tile linear parity buffer unavailable for %s, rows=%s",
            weight_shape,
            rows,
        )
        gate.disable()
        return reference

    status = module.fixed_tile_linear(
        out.view(rows, -1), x.view(rows, -1), weight, bias, workspace
    )
    if status:
        logger.warning(
            "Wan SM120 fixed-tile linear unavailable for %s, status %s, rows=%s",
            weight_shape,
            status,
            rows,
        )
        gate.disable()
        _STATE.workspaces.pop(key, None)
        return reference
    if needs_verify:
        result = gate.accept_or_fallback(
            out,
            reference,
            equal=_bit_exact_bf16,
            logger=logger,
        )
        if gate.verified:
            logger.info(
                "Wan SM120 fixed-tile linear verified Torch parity for %s, rows=%s",
                weight_shape,
                rows,
            )
            _STATE.workspaces[key] = workspace
        return result
    return out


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
    weight_shape = tuple(weight.shape)
    if (
        rows not in _SUPPORTED_ROWS
        or weight_shape not in _WEIGHT_SHAPES
        or bias is None
        or not x.is_cuda
        or x.dtype is not torch.bfloat16
        or weight.dtype is not torch.bfloat16
        or bias.dtype is not torch.bfloat16
        or not x.is_contiguous()
        or torch.is_grad_enabled()
        or torch.compiler.is_compiling()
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
    if not _supported_service(get_global_server_args(), pipeline=_current_pipeline()):
        _STATE.clear()
        return None

    with torch.cuda.device(x.device):
        if torch.cuda.is_current_stream_capturing():
            return None
        module = _jit_module()
        if module is None:
            return None
        return _run_fixed_tile(
            x,
            weight,
            bias,
            rows=rows,
            weight_shape=weight_shape,
            module=module,
            stream_id=torch.cuda.current_stream().cuda_stream,
        )
