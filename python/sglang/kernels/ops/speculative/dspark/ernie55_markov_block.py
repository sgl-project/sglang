# Copyright 2026 Baidu ERNIE Team and The SGLang Team. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Fused greedy DSpark Markov draft block on SM100 (LOWL-27).

Runs all ``gamma`` greedy Markov steps in one persistent kernel per rank
(``markov_block.cuh``), keeping ``markov_w2`` shard rows in shared memory and
exchanging the per-step argmax in-kernel over ``CustomAllReduceV2``'s Lamport
push plane. Falls back to the per-step fused kernel (``markov_step.cuh``) +
``all_gather_push`` when the persistent smem plan or push plane is unavailable.
"""

from __future__ import annotations

import functools
from typing import Optional, Tuple

import torch

from sglang.kernels.jit.utils import is_arch_support_pdl, load_jit, make_cpp_args
from sglang.kernels.ops.communication.nvlink_comm import all_gather_push
from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import (
    CustomAllReduceV2,
)
from sglang.srt.distributed.parallel_state import get_tp_group
from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_parallel

_STEP_ROWS_PER_CTA = 128
_STEP_MAX_BS = 8
_HALVES = 8
_PEER_PTRS_CACHE: dict = {}


@functools.lru_cache(maxsize=None)
def _markov_step_module(use_pdl: bool):
    args = make_cpp_args(use_pdl)
    return load_jit(
        "ernie55_markov_step",
        *args,
        cuda_files=["ernie55/markov_step.cuh"],
        cuda_wrappers=[("run", f"sglang::ernie55::MarkovStep<{args}>::run")],
    )


@functools.lru_cache(maxsize=None)
def _markov_block_module(world: int, use_pdl: bool):
    args = make_cpp_args(world, use_pdl)
    return load_jit(
        "ernie55_markov_block",
        *args,
        cuda_files=["ernie55/markov_block.cuh"],
        cuda_wrappers=[("run", f"sglang::ernie55::MarkovBlock<{args}>::run")],
    )


@functools.lru_cache(maxsize=None)
def _step_workspace(device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    return (
        torch.zeros(2 * _STEP_MAX_BS, dtype=torch.int64, device=device),
        torch.zeros(_STEP_MAX_BS, dtype=torch.int32, device=device),
    )


@functools.lru_cache(maxsize=None)
def _block_rows_per_cta(device: torch.device, org_width: int) -> int:
    props = torch.cuda.get_device_properties(device)
    sms = props.multi_processor_count
    optin = getattr(
        props,
        "shared_memory_per_block_optin",
        props.shared_memory_per_multiprocessor - 1024,
    )
    rpc = (-(-org_width // sms) + 15) // 16 * 16
    if rpc > 512 or rpc * 528 + 4096 > optin:
        return 0
    return rpc


def _peer_ptrs_tensor(slots) -> torch.Tensor:
    key = tuple(int(s.data_ptr()) for s in slots)
    t = _PEER_PTRS_CACHE.get(key)
    if t is None:
        t = torch.tensor(key, dtype=torch.int64, device="cpu")
        _PEER_PTRS_CACHE[key] = t
    return t


def _block_comm(bs: int):
    if not envs.SGLANG_ERNIE55_FUSED_MARKOV_BLOCK.get():
        return None
    group = get_tp_group()
    if get_parallel().attn_tp_size != group.world_size:
        return None
    comm = group.ca_comm
    if not isinstance(comm, CustomAllReduceV2) or comm.disabled:
        return None
    world = getattr(comm, "world_size", 1)
    if world <= 1 or world * bs > 32:
        return None
    if bs * _HALVES * 2 > int(comm._max_push_size):
        return None
    return comm


def _resolve_multimax_params(
    markov_head,
) -> Tuple[bool, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
    act = getattr(markov_head, "step_logits_activation", None)
    if act is None:
        return True, None
    owner = getattr(act, "__self__", None)
    ranges = getattr(owner, "multimax_ranges", None)
    ts = getattr(owner, "multimax_ts", None)
    if (
        getattr(act, "__name__", "") == "_multimax"
        and isinstance(ranges, torch.Tensor)
        and isinstance(ts, torch.Tensor)
        and ranges.is_cuda
        and ts.is_cuda
        and ranges.dtype == torch.bfloat16
        and ts.dtype == torch.bfloat16
        and ranges.numel() == 4
        and ts.numel() == 4
        and ranges.is_contiguous()
        and ts.is_contiguous()
    ):
        return True, (ranges, ts)
    return False, None


def fused_markov_eligible(markov_head, base_logits: torch.Tensor) -> bool:
    """Return True when the DSpark Markov head and logits satisfy fused greedy requirements."""
    if not (
        envs.SGLANG_ERNIE55_LOW_LATENCY_DECODE.get()
        and (
            envs.SGLANG_ERNIE55_FUSED_MARKOV_BLOCK.get()
            or envs.SGLANG_ERNIE55_FUSED_MARKOV_STEP.get()
        )
    ):
        return False
    shard = getattr(markov_head, "_tp_shard", None)
    group = getattr(markov_head, "_shard_group", None)
    if shard is None or group is None or group.world_size <= 1:
        return False
    act_ok, _ = _resolve_multimax_params(markov_head)
    if (
        not act_ok
        or getattr(markov_head, "step_softcap", None) is not None
        or getattr(markov_head, "step_vocab_limit", None) is not None
    ):
        return False
    w1_mod = getattr(markov_head, "markov_w1", None)
    w2_mod = getattr(markov_head, "markov_w2", None)
    if w1_mod is None or w2_mod is None:
        return False
    w1, w2 = w1_mod.weight, w2_mod.weight
    bs = int(base_logits.shape[0])
    org_width = shard.org_vocab_end - shard.org_vocab_start
    return bool(
        base_logits.is_cuda
        and base_logits.dim() == 3
        and 1 <= bs <= _STEP_MAX_BS
        and getattr(markov_head, "_opt_markov_w2_bf16", False)
        and getattr(markov_head, "markov_rank", 0) == 256
        and w1.dtype == torch.bfloat16
        and w2.dtype == torch.bfloat16
        and w1.is_contiguous()
        and w2.is_contiguous()
        and base_logits.dtype in (torch.bfloat16, torch.float32)
        and base_logits.stride(-1) == 1
        and base_logits.shape[-1] >= org_width
    )


def fused_greedy_block_persistent(
    markov_head, base_logits: torch.Tensor, anchor_tokens: torch.Tensor
) -> Optional[torch.Tensor]:
    """Run all gamma greedy Markov draft steps in one persistent kernel over Lamport push slots."""
    shard = markov_head._tp_shard
    group = markov_head._shard_group
    bs, gamma, _ = base_logits.shape
    comm = _block_comm(bs)
    if comm is None or comm.world_size != group.world_size:
        return None
    org_width = shard.org_vocab_end - shard.org_vocab_start
    rpc = _block_rows_per_cta(base_logits.device, org_width)
    if rpc == 0:
        return None
    lease = comm._lease
    peer_ptrs = _peer_ptrs_tensor(lease.data.push_slots)
    w1 = markov_head.markov_w1.weight
    w2 = markov_head.markov_w2.weight[shard.org_vocab_start : shard.org_vocab_end]
    _, mm = _resolve_multimax_params(markov_head)
    mm_ranges, mm_ts = (w1, w1) if mm is None else mm
    first_prev = anchor_tokens.long().contiguous()
    slot, counter = _step_workspace(base_logits.device)
    tokens = torch.empty((bs, gamma), dtype=torch.int64, device=base_logits.device)
    mod = _markov_block_module(int(comm.world_size), bool(is_arch_support_pdl()))
    mod.run(
        peer_ptrs,
        lease.control.epoch,
        int(lease.capacity.push_slot_bytes),
        int(comm.rank),
        w1,
        w2,
        base_logits,
        first_prev,
        tokens,
        slot,
        counter,
        mm_ranges,
        mm_ts,
        mm is not None,
        int(shard.org_vocab_start),
        int(rpc),
    )
    return tokens


def fused_greedy_block_stepwise(
    markov_head, base_logits: torch.Tensor, anchor_tokens: torch.Tensor
) -> Optional[torch.Tensor]:
    """Run greedy Markov draft steps one launch per step with push all-gather fallback."""
    if not envs.SGLANG_ERNIE55_FUSED_MARKOV_STEP.get():
        return None
    shard = markov_head._tp_shard
    group = markov_head._shard_group
    world = group.world_size
    bs, gamma, _ = base_logits.shape
    device = base_logits.device
    w1 = markov_head.markov_w1.weight
    w2 = markov_head.markov_w2.weight[shard.org_vocab_start : shard.org_vocab_end]
    _, mm = _resolve_multimax_params(markov_head)
    mm_ranges, mm_ts = (w1, w1) if mm is None else mm
    first_prev = anchor_tokens.long().contiguous()
    slot, counter = _step_workspace(device)
    tokens = torch.empty((bs, gamma), dtype=torch.int64, device=device)
    mod = _markov_step_module(bool(is_arch_support_pdl()))
    comm = group.ca_comm
    use_push = isinstance(comm, CustomAllReduceV2) and not comm.disabled
    gathered = None
    for step_idx in range(gamma + 1):
        local = torch.empty((bs, _HALVES), dtype=torch.int16, device=device)
        mod.run(
            w1,
            w2,
            base_logits[:, min(step_idx, gamma - 1), :],
            first_prev,
            local.unsqueeze(0) if gathered is None else gathered,
            tokens,
            slot,
            counter,
            local,
            local,
            mm_ranges,
            mm_ts,
            mm is not None,
            int(shard.org_vocab_start),
            int(step_idx),
            int(world),
            int(_STEP_ROWS_PER_CTA),
            False,
        )
        if step_idx < gamma:
            if use_push:
                gathered = torch.empty(
                    (world, bs, _HALVES), dtype=torch.int16, device=device
                )
                all_gather_push(comm.obj, local, gathered.view(-1, _HALVES))
            else:
                gathered = group.all_gather(local.unsqueeze(0), dim=0)
    return tokens


def try_fused_greedy_markov_block(
    markov_head, base_logits: torch.Tensor, anchor_tokens: torch.Tensor
) -> Optional[torch.Tensor]:
    """Run the fused greedy Markov block when eligible, else return None."""
    if not fused_markov_eligible(markov_head, base_logits):
        return None
    tokens = fused_greedy_block_persistent(markov_head, base_logits, anchor_tokens)
    if tokens is not None:
        return tokens
    return fused_greedy_block_stepwise(markov_head, base_logits, anchor_tokens)
