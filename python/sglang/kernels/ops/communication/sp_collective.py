"""K3 SP-MoE bf16 reduce-scatter and all-gather over MNNVL push memory."""

from __future__ import annotations

import json
import os
from typing import TYPE_CHECKING, Callable, NamedTuple, Optional

import torch

from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)
from sglang.kernels.ops.communication.comm_registry import CommRegistry
from sglang.srt.utils.custom_op import register_custom_op

if TYPE_CHECKING:
    from tvm_ffi.module import Module

    from sglang.kernels.ops.communication.all_reduce import Communicator


class Tuning(NamedTuple):
    num_blocks: int
    block_size: int


class Dispatch(NamedTuple):
    strategy: str
    tuning: Tuning


class FusionDispatch(NamedTuple):
    strategy: str
    max_blocks: int


# Safe seed values. GB300 production values are loaded by the layer glue from
# the checked-in JSON after the sweep settles.
DEFAULT_TUNING = Tuning(num_blocks=16, block_size=256)
_CONFIG_DIR = os.path.join(os.path.dirname(__file__), "configs", "sp_collective")
_TABLES: dict[str, Optional[dict]] = {}


def _device_name(device: torch.device) -> str:
    return torch.cuda.get_device_name(device).replace(" ", "_").replace("/", "_")


def _table(world_size: int, hidden_size: int, device: torch.device) -> Optional[dict]:
    path = os.path.join(
        _CONFIG_DIR,
        (f"world={world_size},H={hidden_size},device_name={_device_name(device)}.json"),
    )
    if path not in _TABLES:
        if os.path.exists(path):
            with open(path) as f:
                _TABLES[path] = json.load(f)
        else:
            _TABLES[path] = None
    return _TABLES[path]


def get_dispatch(
    kind: str,
    world_size: int,
    hidden_size: int,
    num_tokens: int,
    device: torch.device,
    *,
    element_size: int = 2,
    max_push_size: Optional[int] = None,
) -> Optional[Dispatch]:
    """Return a tuned strategy that fits, or None when NCCL should run."""
    table = _table(world_size, hidden_size, device)
    if table is None:
        return None
    raw_configs = table["configs"].get(kind)
    if raw_configs is None:
        return None
    configs = {int(k): v for k, v in raw_configs.items()}
    buckets = sorted(configs)
    bucket_index = 0
    for index, candidate in enumerate(buckets):
        if candidate <= num_tokens:
            bucket_index = index
        else:
            break
    config = configs[buckets[bucket_index]]
    if (
        max_push_size is not None
        and config["strategy"] == "push"
        and num_tokens * hidden_size * element_size // world_size > max_push_size
    ):
        # The selected push bucket does not fit. Advance to the next measured
        # operation-specific fallback rather than immediately using NCCL.
        fallback_strategy = {
            "reduce_scatter": "pull",
            "all_gather": "direct",
        }.get(kind)
        if fallback_strategy is None:
            return None
        for candidate in buckets[bucket_index + 1 :]:
            config = configs[candidate]
            if config["strategy"] == "nccl":
                return None
            if config["strategy"] == fallback_strategy:
                break
        else:
            return None
    if config["strategy"] == "nccl":
        return None
    return Dispatch(
        config["strategy"],
        Tuning(config["num_blocks"], config["block_size"]),
    )


def get_fusion_dispatch(
    kind: str,
    world_size: int,
    hidden_size: int,
    num_tokens: int,
    device: torch.device,
) -> Optional[FusionDispatch]:
    """Return a measured fused strategy, or None for the separate path."""
    table = _table(world_size, hidden_size, device)
    if table is None:
        return None
    raw_configs = table["configs"].get(kind)
    if raw_configs is None:
        return None
    configs = {int(k): v for k, v in raw_configs.items()}
    bucket = min(configs)
    for candidate in sorted(configs):
        if candidate <= num_tokens:
            bucket = candidate
        else:
            break
    config = configs[bucket]
    if config["strategy"] == "separate":
        return None
    return FusionDispatch(config["strategy"], config["max_blocks"])


@cache_once
def _jit_module(world_size: int, wait_timeout_ns: int = 0) -> Module:
    """``wait_timeout_ns`` > 0 builds a module whose reduce_scatter_res, all_gather and
    all_gather_push trap once a wait for a peer exceeds it (CUDA only)."""
    args = make_cpp_args(world_size, is_arch_support_pdl())
    cls = f"SPCollectiveKernel<{args}>"
    # Only when set: the default module keeps its name and build.
    bounded = (f"wait{wait_timeout_ns}",) if wait_timeout_ns else ()
    return load_jit(
        "kimi_k3_sp_collective",
        *args,
        *bounded,
        cuda_files=["kimi_k3/comm/sp_collective.cuh"],
        cuda_wrappers=[
            ("reduce_scatter_res", f"{cls}::reduce_scatter_res"),
            ("reduce_scatter_pushed", f"{cls}::reduce_scatter_pushed"),
            ("reduce_scatter_pull", f"{cls}::reduce_scatter_pull"),
            ("all_gather", f"{cls}::all_gather"),
            ("all_gather_push", f"{cls}::all_gather_push"),
            ("all_gather_direct", f"{cls}::all_gather_direct"),
            *(
                [
                    (
                        "reduce_scatter_res_unrolled",
                        f"{cls}::reduce_scatter_res_unrolled",
                    ),
                ]
                if torch.version.hip
                else []
            ),
        ],
        extra_cuda_cflags=[
            "-O3",
            *([f"-DSGL_SP_WAIT_TIMEOUT_NS={wait_timeout_ns}ull"] if bounded else []),
        ],
    )


_COMMS = CommRegistry("sp_collective")
_NAMED_COMMS: dict[str, CommRegistry] = {}


def precompile(world_size: int, *, wait_timeout_ns: int = 0) -> None:
    """Build the module these ops launch for ``world_size`` (and
    ``wait_timeout_ns``) now, so no launch compiles, e.g. inside CUDA-graph capture."""
    _jit_module(world_size, wait_timeout_ns)


def try_register_comm(provider: Callable[[], Communicator], *, world_size: int) -> bool:
    """``register_comm`` for a caller that declines when another communicator
    already holds ``world_size``: whether ``provider`` holds it afterwards."""
    return _COMMS.try_register(provider, world_size=world_size)


def register_comm(
    provider: Callable[[], Communicator], *, world_size: int, key: Optional[str] = None
) -> None:
    registry = (
        _COMMS if key is None else _NAMED_COMMS.setdefault(key, CommRegistry(key))
    )
    registry.register(provider, world_size=world_size)


def unregister_comm(key: str) -> None:
    _NAMED_COMMS.pop(key, None)


@register_custom_op(mutates_args=["output"])
def _reduce_scatter_res_op(
    world_size: int,
    input: torch.Tensor,
    output: torch.Tensor,
    residual: Optional[torch.Tensor],
    residual_is_local: bool,
    num_blocks: int,
    block_size: int,
    comm_key: Optional[str] = None,
    wait_timeout_ns: int = 0,
) -> None:
    _jit_module(world_size, wait_timeout_ns).reduce_scatter_res(
        (_COMMS if comm_key is None else _NAMED_COMMS[comm_key]).get(world_size),
        input.view(-1),
        output.view(-1),
        None if residual is None else residual.view(-1),
        residual_is_local,
        num_blocks,
        block_size,
    )


@register_custom_op(mutates_args=["output"])
def _reduce_scatter_res_unrolled_op(
    world_size: int,
    input: torch.Tensor,
    output: torch.Tensor,
    residual: Optional[torch.Tensor],
    residual_is_local: bool,
    num_blocks: int,
    block_size: int,
) -> None:
    _jit_module(world_size).reduce_scatter_res_unrolled(
        _COMMS.get(world_size),
        input.view(-1),
        output.view(-1),
        None if residual is None else residual.view(-1),
        residual_is_local,
        num_blocks,
        block_size,
    )


@register_custom_op(mutates_args=["output"])
def _reduce_scatter_pushed_op(
    world_size: int,
    output: torch.Tensor,
    num_blocks: int,
    block_size: int,
    unrolled: bool,
) -> None:
    _jit_module(world_size).reduce_scatter_pushed(
        _COMMS.get(world_size), output.view(-1), num_blocks, block_size, unrolled
    )


@register_custom_op(mutates_args=["output"])
def _reduce_scatter_pull_op(
    world_size: int,
    input: torch.Tensor,
    output: torch.Tensor,
    residual: Optional[torch.Tensor],
    residual_is_local: bool,
    input_mc_ptr: int,
    num_blocks: int,
    block_size: int,
) -> None:
    _jit_module(world_size).reduce_scatter_pull(
        _COMMS.get(world_size),
        input.view(-1),
        output.view(-1),
        None if residual is None else residual.view(-1),
        residual_is_local,
        input_mc_ptr,
        num_blocks,
        block_size,
    )


@register_custom_op(mutates_args=["output"])
def _all_gather_op(
    world_size: int,
    input: torch.Tensor,
    output: torch.Tensor,
    num_blocks: int,
    block_size: int,
    comm_key: Optional[str] = None,
    wait_timeout_ns: int = 0,
) -> None:
    _jit_module(world_size, wait_timeout_ns).all_gather(
        (_COMMS if comm_key is None else _NAMED_COMMS[comm_key]).get(world_size),
        input.view(-1),
        output.view(-1),
        num_blocks,
        block_size,
    )


@register_custom_op(mutates_args=["output"])
def _all_gather_push_op(
    world_size: int,
    input: torch.Tensor,
    output: torch.Tensor,
    num_blocks: int,
    block_size: int,
    wait_timeout_ns: int = 0,
) -> None:
    _jit_module(world_size, wait_timeout_ns).all_gather_push(
        _COMMS.get(world_size),
        input.view(-1),
        output.view(-1),
        num_blocks,
        block_size,
    )


@register_custom_op(mutates_args=["output"])
def _all_gather_direct_op(
    world_size: int,
    input: torch.Tensor,
    output: torch.Tensor,
    output_mc_ptr: int,
    num_blocks: int,
    block_size: int,
) -> None:
    _jit_module(world_size).all_gather_direct(
        _COMMS.get(world_size),
        input.view(-1),
        output.view(-1),
        output_mc_ptr,
        num_blocks,
        block_size,
    )


def reduce_scatter_res(
    world_size: int,
    input: torch.Tensor,
    output: torch.Tensor,
    residual: Optional[torch.Tensor] = None,
    *,
    tuning: Tuning = DEFAULT_TUNING,
    comm_key: Optional[str] = None,
    wait_timeout_ns: int = 0,
) -> torch.Tensor:
    """``wait_timeout_ns`` > 0: trap once a wait for a peer exceeds it (fail-stop)."""
    residual_is_local = residual is not None and residual.numel() == output.numel()
    _reduce_scatter_res_op(
        world_size,
        input,
        output,
        residual,
        residual_is_local,
        tuning.num_blocks,
        tuning.block_size,
        comm_key,
        wait_timeout_ns,
    )
    return output


def reduce_scatter_res_unrolled(
    world_size: int,
    input: torch.Tensor,
    output: torch.Tensor,
    residual: Optional[torch.Tensor] = None,
    *,
    tuning: Tuning = DEFAULT_TUNING,
) -> torch.Tensor:
    """ROCm ``reduce_scatter_res`` with peer-spread, unrolled pushes (one warp group per peer)."""
    residual_is_local = residual is not None and residual.numel() == output.numel()
    _reduce_scatter_res_unrolled_op(
        world_size,
        input,
        output,
        residual,
        residual_is_local,
        tuning.num_blocks,
        tuning.block_size,
    )
    return output


def reduce_scatter_pushed(
    world_size: int,
    output: torch.Tensor,
    *,
    tuning: Tuning = DEFAULT_TUNING,
    unrolled: bool = False,
) -> torch.Tensor:
    """The reduction half of ``reduce_scatter_res`` (into this rank's shard ``output``) for partial rows a fused
    producer already pushed into every owner's slot of the current phase (``sp_push_target``); ``unrolled``: the
    ROCm ``reduce_scatter_res_unrolled`` reduction."""
    _reduce_scatter_pushed_op(
        world_size, output, tuning.num_blocks, tuning.block_size, unrolled
    )
    return output


def reduce_scatter_pull(
    world_size: int,
    input: torch.Tensor,
    output: torch.Tensor,
    residual: Optional[torch.Tensor] = None,
    *,
    input_mc_ptr: int,
    tuning: Tuning = DEFAULT_TUNING,
) -> torch.Tensor:
    residual_is_local = residual is not None and residual.numel() == output.numel()
    _reduce_scatter_pull_op(
        world_size,
        input,
        output,
        residual,
        residual_is_local,
        input_mc_ptr,
        tuning.num_blocks,
        tuning.block_size,
    )
    return output


def all_gather(
    world_size: int,
    input: torch.Tensor,
    output: torch.Tensor,
    *,
    tuning: Tuning = DEFAULT_TUNING,
    comm_key: Optional[str] = None,
    wait_timeout_ns: int = 0,
) -> torch.Tensor:
    """``wait_timeout_ns`` > 0: trap once a wait for a peer exceeds it (fail-stop)."""
    _all_gather_op(
        world_size,
        input,
        output,
        tuning.num_blocks,
        tuning.block_size,
        comm_key,
        wait_timeout_ns,
    )
    return output


def all_gather_push(
    world_size: int,
    input: torch.Tensor,
    output: torch.Tensor,
    *,
    tuning: Tuning = DEFAULT_TUNING,
    wait_timeout_ns: int = 0,
) -> torch.Tensor:
    """``all_gather`` through unicast pushes, for push planes without multicast (ROCm).
    ``wait_timeout_ns`` > 0: trap once a wait for a peer exceeds it (fail-stop)."""
    _all_gather_push_op(
        world_size,
        input,
        output,
        tuning.num_blocks,
        tuning.block_size,
        wait_timeout_ns,
    )
    return output


def all_gather_direct(
    world_size: int,
    input: torch.Tensor,
    output: torch.Tensor,
    *,
    output_mc_ptr: int,
    tuning: Tuning = DEFAULT_TUNING,
) -> torch.Tensor:
    _all_gather_direct_op(
        world_size,
        input,
        output,
        output_mc_ptr,
        tuning.num_blocks,
        tuning.block_size,
    )
    return output
