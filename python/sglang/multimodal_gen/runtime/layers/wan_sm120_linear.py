# SPDX-License-Identifier: Apache-2.0

import ctypes
import os
import threading
import weakref
from functools import cache

import torch
from torch.nn import functional as F

from sglang.kernels.jit.utils import load_jit
from sglang.kernels.jit.utils.compile.toolchain import cuda_lib_dir
from sglang.kernels.ops.diffusion import BitExactFusionGate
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
from sglang.multimodal_gen.runtime.pipelines_core.lora.pipeline import LoRAPipeline
from sglang.multimodal_gen.runtime.server_args import get_global_server_args
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger
from sglang.srt.distributed.device_communicators.cuda_wrapper import (
    find_loaded_library,
)
from sglang.srt.environ import envs

logger = init_logger(__name__)

_SUPPORTED_ROWS = (32760, 75600)
_WORKSPACE_BYTES = 1 << 20
_WEIGHT_SHAPES = {(5120, 5120), (13824, 5120), (5120, 13824)}
_SUPPORTED_CUBLASLT_VERSION = 130101


class _ThreadState(threading.local):
    def __init__(self) -> None:
        self.weights_epoch: int | None = None
        self.gates: dict[tuple, BitExactFusionGate] = {}
        self.workspaces: dict[tuple, torch.Tensor] = {}
        self.layer_lora_ref: weakref.ReferenceType | None = None
        self.layer_lora_epoch: int | None = None
        self.layer_lora_counts: tuple[int, int, int] | None = None
        self.layer_lora_active: bool = False

    def clear_gates(self) -> None:
        if self.gates or self.workspaces:
            self.gates.clear()
            self.workspaces.clear()
        self.weights_epoch = None

    def clear(self) -> None:
        self.clear_gates()
        self.layer_lora_ref = None
        self.layer_lora_epoch = None
        self.layer_lora_counts = None
        self.layer_lora_active = False


_STATE = _ThreadState()


def _bit_exact_bf16(a: torch.Tensor, b: torch.Tensor) -> bool:
    # Include signed zero and NaN payloads in the first-use check.
    return torch.equal(a.view(torch.int16), b.view(torch.int16))


@cache
def _cublaslt_version() -> int | None:
    # Probe the libcublasLt already mapped by torch before falling back to
    # the toolkit library directory used by load_jit.
    try:
        loaded = find_loaded_library("libcublasLt")
    except OSError:
        loaded = None
    if loaded is not None:
        candidates = (loaded,)
    else:
        lib_dir = cuda_lib_dir()
        soname = (
            f"libcublasLt.so.{torch.version.cuda.split('.')[0]}"
            if torch.version.cuda
            else "libcublasLt.so"
        )
        candidates = (
            os.path.join(lib_dir, soname),
            os.path.join(lib_dir, "libcublasLt.so"),
            soname,
        )
    for path in candidates:
        try:
            lib = ctypes.CDLL(path)
            get_version = lib.cublasLtGetVersion
        except (OSError, AttributeError):
            continue
        get_version.argtypes = []
        get_version.restype = ctypes.c_size_t
        return int(get_version())
    return None


@cache
def is_wan_sm120_hardware(device: torch.device) -> bool:
    return (
        torch.cuda.get_device_capability(device) == (12, 0)
        and torch.cuda.get_device_name(device) == "NVIDIA GeForce RTX 5090"
        and _cublaslt_version() == _SUPPORTED_CUBLASLT_VERSION
    )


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


def _current_pipeline():
    manager = peek_global_component_residency_manager()
    return None if manager is None else manager.pipeline


def _has_installed_lora(pipeline) -> bool:
    if get_request_lora_graph_key() is not None:
        return True
    if not isinstance(pipeline, LoRAPipeline):
        return False
    if (
        bool(pipeline.cur_adapter_name)
        or bool(pipeline.cur_adapter_config)
        or any(pipeline.is_lora_merged.values())
        or pipeline._request_lora is not None
    ):
        return True
    if not pipeline.lora_initialized:
        return False

    # Distinguish failed /v1/set_lora wrapper creation from installed dynamic or
    # weight-update adapters by reusing LoRAPipeline's module-state check.
    epoch = conditioning_weights_epoch()
    counts = (
        len(pipeline.lora_layers),
        len(pipeline.lora_layers_transformer_2),
        len(pipeline.lora_layers_critic),
    )
    if (
        _STATE.layer_lora_ref is not None
        and _STATE.layer_lora_ref() is pipeline
        and _STATE.layer_lora_epoch == epoch
        and _STATE.layer_lora_counts == counts
    ):
        return _STATE.layer_lora_active

    target_modules, _ = pipeline._get_target_lora_layers("all")
    has_state = any(
        pipeline._module_has_lora_state(module_name, lora_layers)
        for module_name, lora_layers in target_modules
    )
    _STATE.layer_lora_ref = weakref.ref(pipeline)
    _STATE.layer_lora_epoch = epoch
    _STATE.layer_lora_counts = counts
    _STATE.layer_lora_active = has_state
    return has_state


def _supported_service(args, *, pipeline=None) -> bool:
    from sglang.multimodal_gen.configs.pipeline_configs.wan import (
        Wan2_2_T2V_A14B_Config,
    )

    # Match the resolved pipeline rather than --model-id, which is optional.
    if not (
        type(args.pipeline_config) is Wan2_2_T2V_A14B_Config
        and args.num_gpus == 1
        and not args.quantization
        and args.lora_path is None
        and not args.lora_paths
        and not args.allow_request_lora_paths
        and not args.enable_torch_compile
        and not args.enable_breakable_cuda_graph
    ):
        return False
    if _has_installed_lora(pipeline):
        logger.warning_once(
            "Wan SM120 fixed-tile linear disabled because a LoRA adapter is installed"
        )
        return False
    return True


def _gate_for_key(key: tuple) -> BitExactFusionGate:
    epoch = conditioning_weights_epoch()
    if _STATE.weights_epoch != epoch:
        _STATE.clear_gates()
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
    # Retain the ordinary result if first-use parity allocation or check OOMs.
    reference = F.linear(x, weight, bias) if needs_verify else None
    try:
        workspace = (
            torch.empty(_WORKSPACE_BYTES, dtype=torch.uint8, device=x.device)
            if needs_verify
            else _STATE.workspaces[key]
        )
        out = x.new_empty((*x.shape[:-1], weight.shape[0]))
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
    except torch.OutOfMemoryError:
        if not needs_verify:
            raise
        logger.warning(
            "Wan SM120 fixed-tile linear parity check unavailable for %s, rows=%s",
            weight_shape,
            rows,
        )
        gate.disable()
        _STATE.workspaces.pop(key, None)
        return reference


def prepare_wan_sm120_linear(args, device: torch.device) -> None:
    """Build the kernel before checkpoint weights occupy host memory."""
    if is_wan_sm120_hardware(device) and _supported_service(args):
        _jit_module()


def try_wan_sm120_linear(
    x: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor | None
) -> torch.Tensor | None:
    if x.ndim not in (2, 3) or (x.ndim == 3 and x.shape[0] != 1):
        return None
    rows = x.shape[-2]
    if (
        rows not in _SUPPORTED_ROWS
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
    weight_shape = tuple(weight.shape)
    if (
        weight_shape not in _WEIGHT_SHAPES
        or not is_wan_sm120_hardware(x.device)
        or not torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction
        or torch.backends.cuda.cublaslt_workspace_size() != _WORKSPACE_BYTES
    ):
        return None

    context = get_forward_context_or_none()
    if context is None or context.forward_batch is None or context.quality != "exact":
        return None
    if not _supported_service(get_global_server_args(), pipeline=_current_pipeline()):
        _STATE.clear_gates()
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
