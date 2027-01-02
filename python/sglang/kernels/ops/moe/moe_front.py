"""K3 MoE front: merged gate + routed_expert_down_proj GEMM, and the fp32 router.

The unfused MoE front -- the path every EP-a2a / WideEP deployment takes -- runs
three ops over the same `hidden_states [T, 7168]`:

    router_logits = gate(hidden_states)                     # [896, 7168]  12.85 MB
    topk_output   = topk(hidden_states, router_logits)
    routed_input  = routed_expert_down_proj(hidden_states)   # [3584, 7168] 51.4 MB

Plain [M, 896] fp32 logits go to route_radix. This module covers what that
cannot: the merged front.

**fused_front** -- the two GEMMs share their input, so their weights are merged
and one cuBLAS GEMM emits `[T, 896 + 3584]` fp32; a single epilogue kernel then
runs the top-k on the gate slice and casts the latent slice to bf16.  Routing
stays bit-identical to the fp32 path and routed_input comes out dense.

**overlap** -- the original fp32 gate + top-k run on the model's side stream
while the latent down-projection runs on the main stream. The streams join
before expert dispatch, and the side stream is then reused by the existing
shared-expert overlap.

Measured in-graph on a GB300, us per MoE layer:

    T            512    768   1024   1280   2048   2560   4096   8192  16384
    baseline    31.1   37.6   50.9   54.3   91.5   99.3  152.7  304.7  629.3
    merged      26.1   37.3   46.7      -      -      -      -      -      -
    overlap     29.0   33.7   46.5   52.4   90.5   96.4  151.2  307.1  637.8

The fastest strategy is non-monotonic because cuBLAS changes GEMM algorithms at
specific row counts. A GB300 JSON table therefore opts exact, repeatedly
measured token counts into overlap; unmeasured shapes keep the conservative
defaults (merged through 1024, unfused above it). This captures the clear 768
and 2560 wins without regressing 512, 8192, or 16384.

A bf16-output merged GEMM was measured too (fastest at T=1, 11.8 us).  It is not
used: bf16 rounds the router logits and moves the selected expert set on 2-25% of
rows depending on T, for ~1.2 us -- and from T>=8 it loses to the fp32 variant
anyway, because its routed_input is a strided slice a dense-input runner must copy.
"""

from __future__ import annotations

import json
import os
from collections.abc import Callable
from typing import TYPE_CHECKING, Optional, Tuple

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import (
    cache_once,
    is_arch_support_pdl,
    load_jit,
    make_cpp_args,
)

if TYPE_CHECKING:
    from tvm_ffi.module import Module

NUM_EXPERTS = 896
TOPK = 16

# Above this token count the merged GEMM stops paying by default; see the table
# above. A device strategy table may override individual, measured token counts
# with the dual-stream overlap.
MERGED_FRONT_MAX_TOKENS = 1024

_CONFIG_DIR = os.path.join(os.path.dirname(__file__), "configs", "moe_front")

# Kernel tunables, per token bucket, from the JSON table.
#   block_size  threads per CTA; sets experts-per-thread in the radix select
#               (896 / block_size). 224 -> 4, 448 -> 2.
#   cast_vec    fp32 elements each thread converts per step in the latent cast.
#   cast_first  issue the cast before the select (loads in flight during the
#               radix rounds) or after it.
# Fallbacks when no tuned table matches the device. On Blackwell (SM100+),
# cast_vec=8 hits the 32B vector-load limit and won at every measured token
# count; pre-Blackwell arches cap global vector loads at 16B (cast_vec=4).


def default_epilogue_config() -> dict:
    return {
        "block_size": 224,
        "cast_vec": 8 if current_arch().is_sm_at_least(10) else 4,
        "cast_first": False,
    }


_tables = {}


def _table(kind: str, device_name: str):
    path = os.path.join(
        _CONFIG_DIR,
        f"{kind},E={NUM_EXPERTS},topk={TOPK},device_name={device_name}.json",
    )
    if path not in _tables:
        table = None
        if os.path.exists(path):
            with open(path) as f:
                table = {int(k): v for k, v in json.load(f)["configs"].items()}
        _tables[path] = table
    return _tables[path]


@cache_once
def _device_name(device) -> str:
    return torch.cuda.get_device_name(device).replace(" ", "_").replace("/", "_")


def get_config(
    kind: str,
    num_tokens: int,
    device,
    default: dict | Callable[[], dict],
) -> dict:
    """Tuned config for the nearest token bucket at or below `num_tokens`."""
    table = _table(kind, _device_name(device))
    if not table:
        return dict(default() if callable(default) else default)
    pick = min(table)
    for k in sorted(table):
        if k <= num_tokens:
            pick = k
        else:
            break
    return dict(table[pick])


def get_front_strategy(num_tokens: int, device) -> str:
    """Return the measured front strategy for this exact workload.

    GEMM algorithm changes make the merged/overlap crossover non-monotonic in
    M. Therefore strategy tables are exact-match only. Unmeasured shapes keep
    the robust defaults: merged fp32 through 1024 tokens, then unfused.
    """
    table = _table("strategy", _device_name(device))
    if table is not None and num_tokens in table:
        return str(table[num_tokens])
    return "merged_fp32" if num_tokens <= MERGED_FRONT_MAX_TOKENS else "unfused"


def is_supported() -> bool:
    return current_arch().is_sm_at_least(8)


@cache_once
def _jit_module(block_size: int, cast_vec: int, cast_first: bool) -> Module:
    if not current_arch().is_sm_at_least(8):
        raise RuntimeError("moe_front requires CUDA SM80+")
    args = make_cpp_args(is_arch_support_pdl(), block_size, cast_vec, cast_first)
    return load_jit(
        "moe_front",
        *args,
        cuda_files=["moe/route_radix.cuh"],
        cuda_wrappers=[
            ("front_epilogue", f"FusedFrontEpilogueKernel<{args}>::run"),
        ],
        extra_cuda_cflags=["-O3"],
    )


# merged front: [gate | down] GEMM -> top-k + routed_input


def fused_front(
    hidden_states: torch.Tensor,
    merged_weight: torch.Tensor,
    correction_bias: torch.Tensor,
    latent: int,
    topk: int = TOPK,
    renormalize: bool = True,
    routed_scaling_factor: float = 1.0,
    apply_routed_scaling_factor_on_output: bool = False,
    config: Optional[dict] = None,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Merged front GEMM + fused top-k/cast epilogue.

    Returns ``(topk_weights [M, topk] fp32, topk_ids [M, topk] int32,
    routed_input [M, latent] bf16)``.
    """
    M = hidden_states.shape[0]
    device = hidden_states.device
    if config is None:
        config = get_config("epilogue", M, device, default_epilogue_config)

    # fp32 out keeps routing exact; the extra output traffic versus bf16 is
    # M x (896 + latent) x 2 bytes, negligible against the 64 MB weight read at
    # the sizes this path serves.
    merged = torch.mm(hidden_states, merged_weight.t(), out_dtype=torch.float32)

    weights = torch.empty((M, topk), dtype=torch.float32, device=device)
    ids = torch.empty((M, topk), dtype=torch.int32, device=device)
    routed = torch.empty((M, latent), dtype=torch.bfloat16, device=device)

    module = _jit_module(config["block_size"], config["cast_vec"], config["cast_first"])
    module.front_epilogue(
        merged,
        correction_bias,
        weights,
        ids,
        routed,
        topk,
        routed_scaling_factor if routed_scaling_factor is not None else 1.0,
        renormalize,
        apply_routed_scaling_factor_on_output,
    )
    return weights, ids, routed
