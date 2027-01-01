# SPDX-License-Identifier: Apache-2.0
"""Shortcut MoE overlap scheduling for Mistral 5 / Nemotron Shortcut on Blackwell.

Upgrades dual-stream routed-vs-mixer/shared execution in full decode/verify CUDA
graphs on Blackwell GPUs (leaving breakable prefill CUDA graphs untouched, where
routed MoE is the critical path):

1. **Bounded CUDA graph node priorities (``num_tokens <= priority_max_tokens``):**
   captures small full decode/verify graphs on a highest-priority main stream
   against the default-priority routed MoE side stream so critical-path
   attention/GDP/shared work preempts routed MoE. Above ``priority_max_tokens``,
   falls back to the default capture stream unless a green-context partition
   is active, avoiding routed-MoE starvation at medium/large batch sizes.
2. **CUDA green-context SM partitioning (optional, gated on FlashInfer
   ``sm_count`` support):** when FlashInfer's ``CuteDslMoEWrapper.run`` accepts
   ``sm_count``, large full decode/verify graphs (``num_tokens >= green_min_tokens``)
   fork routed W4A8 MoE onto a highest-priority CUDA green-context side stream
   holding ``green_sm_count`` SMs while capturing the main stream at lowest
   priority to run concurrently on the remaining SMs without persistent-grid
   tail-wave quantization.
3. **Configurable CLC and side-epilogue policy:** preserves SGLang's autotuned
   FlashInfer CLC choice and push-allreduce side-stream epilogue by default,
   while supporting JSON overrides via ``SGLANG_SHORTCUT_MOE_OVERLAP_CONFIG``.
"""

from __future__ import annotations

import contextlib
import contextvars
import functools
import json
import logging
from collections.abc import Iterator
from pathlib import Path
from typing import Any, Optional

import msgspec
import torch

from sglang.srt.environ import envs
from sglang.srt.utils.log_utils import log_info_on_rank0, print_warning_once

logger = logging.getLogger(__name__)

# Retain driver-level green context and stream handles for process lifetime.
_GREEN_CTX_REFS: list[tuple[Any, Any]] = []


class ShortcutMoEOverlapPolicy(msgspec.Struct, frozen=True):
    """Per-shape overlap policy for Shortcut MoE dual-stream execution."""

    priority_max_tokens: int = 16
    side_all_reduce_max_tokens: Optional[int] = None
    green_min_tokens: Optional[int] = None
    clc_min_tokens: Optional[int] = None
    green_sm_count: Optional[int] = None

    def elevates_main_priority(self, num_tokens: int) -> bool:
        return self.priority_max_tokens > 0 and num_tokens <= self.priority_max_tokens

    def runs_green_side_stream(self, num_tokens: int) -> bool:
        return (
            self.green_sm_count is not None
            and self.green_min_tokens is not None
            and num_tokens >= self.green_min_tokens
        )

    def forces_clc(self, num_tokens: int) -> Optional[bool]:
        if self.clc_min_tokens is None:
            return None
        return num_tokens >= self.clc_min_tokens


class _ActiveCaptureState(msgspec.Struct, frozen=True):
    is_full_graph: bool
    num_tokens: int
    green_stream: Optional[Any] = None
    green_sm_count: Optional[int] = None


_ACTIVE_CAPTURE_STATE: contextvars.ContextVar[Optional[_ActiveCaptureState]] = (
    contextvars.ContextVar("sglang_shortcut_moe_overlap_capture_state", default=None)
)

# Tuned Blackwell W4A8 CuTe-DSL overlap policies for SGLang.
# Key: (blackwell_sku, num_experts, top_k, hidden_size, intermediate_size_per_partition)
_NANO_POLICY = ShortcutMoEOverlapPolicy(
    priority_max_tokens=16,
    side_all_reduce_max_tokens=None,
    green_min_tokens=None,
    clc_min_tokens=None,
    green_sm_count=None,
)
_FLASH_B300_POLICY = ShortcutMoEOverlapPolicy(
    priority_max_tokens=16,
    side_all_reduce_max_tokens=None,
    green_min_tokens=128,
    clc_min_tokens=None,
    green_sm_count=104,
)
_FLASH_B200_POLICY = ShortcutMoEOverlapPolicy(
    priority_max_tokens=16,
    side_all_reduce_max_tokens=None,
    green_min_tokens=128,
    clc_min_tokens=None,
    green_sm_count=112,
)

_W4A8_OVERLAP_POLICIES: dict[
    tuple[str, int, int, int, int], ShortcutMoEOverlapPolicy
] = {
    # B300 / GB300 (SM103): Flash TP4 / TP8, Nano TP1 / TP2 / TP4, wide H=3072
    ("B300", 512, 10, 1536, 1792): _FLASH_B300_POLICY,
    ("B300", 512, 10, 1536, 896): _FLASH_B300_POLICY,
    ("B300", 512, 10, 768, 4096): _NANO_POLICY,
    ("B300", 512, 10, 768, 2048): _NANO_POLICY,
    ("B300", 512, 10, 768, 1024): _NANO_POLICY,
    ("B300", 512, 10, 3072, 640): _FLASH_B300_POLICY,
    # B200 / GB200 (SM100): Flash TP4 / TP8, Nano TP1 / TP2
    ("B200", 512, 10, 1536, 1792): _FLASH_B200_POLICY,
    ("B200", 512, 10, 1536, 896): _FLASH_B200_POLICY,
    ("B200", 512, 10, 768, 4096): _NANO_POLICY,
    ("B200", 512, 10, 768, 2048): _NANO_POLICY,
}


def blackwell_sku(device_name: str) -> Optional[str]:
    """Normalize a CUDA device name to ``'B300'`` or ``'B200'`` when Blackwell."""
    tokens = set(device_name.replace("-", "_").replace(" ", "_").split("_"))
    if tokens & {"B300", "GB300"}:
        return "B300"
    if tokens & {"B200", "GB200"}:
        return "B200"
    return None


def _load_override_policy(override: str) -> Optional[ShortcutMoEOverlapPolicy]:
    if override.startswith("{"):
        data = json.loads(override)
    else:
        path = Path(override)
        if not path.is_file():
            print_warning_once(
                f"Shortcut MoE overlap config override not found: {override}"
            )
            return None
        data = json.loads(path.read_text())
    return ShortcutMoEOverlapPolicy(
        priority_max_tokens=int(data.get("priority_max_tokens", 16)),
        side_all_reduce_max_tokens=(
            None
            if data.get("side_all_reduce_max_tokens") is None
            else int(data["side_all_reduce_max_tokens"])
        ),
        green_min_tokens=(
            None
            if data.get("green_min_tokens") is None
            else int(data["green_min_tokens"])
        ),
        clc_min_tokens=(
            None if data.get("clc_min_tokens") is None else int(data["clc_min_tokens"])
        ),
        green_sm_count=(
            None if data.get("green_sm_count") is None else int(data["green_sm_count"])
        ),
    )


def resolve_w4a8_overlap_policy(
    *,
    num_experts: int,
    top_k: int,
    hidden_size: int,
    intermediate_size_per_partition: int,
    device_name: Optional[str] = None,
) -> Optional[ShortcutMoEOverlapPolicy]:
    """Return the tuned overlap policy for a W4A8 CuTe-DSL MoE shape on this GPU."""
    override = envs.SGLANG_SHORTCUT_MOE_OVERLAP_CONFIG.get().strip()
    if override:
        if override.lower() in ("0", "off", "none", "false", "disabled"):
            return None
        return _load_override_policy(override)

    if device_name is None:
        if not torch.cuda.is_available():
            return None
        device_name = torch.cuda.get_device_name()
    sku = blackwell_sku(device_name)
    if sku is None:
        return None
    return _W4A8_OVERLAP_POLICIES.get(
        (sku, num_experts, top_k, hidden_size, intermediate_size_per_partition)
    )


def _check_cuda_driver(error: Any) -> None:
    if int(error) != 0:
        raise RuntimeError(f"CUDA driver error {error}")


@functools.lru_cache(maxsize=None)
def _flashinfer_cutedsl_supports_sm_count() -> bool:
    """Return True when the installed FlashInfer CuteDslMoEWrapper.run accepts
    ``sm_count`` so persistent MoE kernels match a green context's SM budget."""
    try:
        from flashinfer.fused_moe.cute_dsl import CuteDslMoEWrapper

        from sglang.srt.layers.moe.moe_runner.flashinfer_cutedsl import (
            _wrapper_accepts_sm_count,
        )

        return _wrapper_accepts_sm_count(CuteDslMoEWrapper)
    except Exception:
        return False


@functools.lru_cache(maxsize=None)
def get_priority_capture_stream(
    device_index: int, *, highest_priority: bool
) -> torch.cuda.Stream:
    """Cached CUDA graph capture stream at the device's highest or lowest priority."""
    lowest, highest = torch.cuda.Stream.priority_range()
    priority = highest if highest_priority else lowest
    return torch.cuda.Stream(device=device_index, priority=priority)


@functools.lru_cache(maxsize=None)
def get_green_side_stream(
    device_index: int, sm_count: int
) -> Optional[torch.cuda.ExternalStream]:
    """Create a highest-priority stream backed by a CUDA green context holding
    ``sm_count`` SMs so routed MoE kernels (and captured graph nodes) are capped
    to those SMs. Returns ``None`` when unavailable on the current driver/GPU."""
    try:
        from cuda.bindings import driver as cu

        err, cu_device = cu.cuDeviceGet(device_index)
        _check_cuda_driver(err)
        err, sms = cu.cuDeviceGetDevResource(
            cu_device, cu.CUdevResourceType.CU_DEV_RESOURCE_TYPE_SM
        )
        _check_cuda_driver(err)
        total_sms = int(sms.sm.smCount)
        if sm_count <= 0 or sm_count >= total_sms:
            print_warning_once(
                f"Shortcut MoE green side stream skipped: requested {sm_count} SMs "
                f"on device {device_index} with {total_sms} SMs."
            )
            return None
        err, groups, _, _ = cu.cuDevSmResourceSplitByCount(1, sms, 0, sm_count)
        _check_cuda_driver(err)
        actual_sms = int(groups[0].sm.smCount)
        if actual_sms != sm_count or actual_sms >= total_sms:
            print_warning_once(
                f"Shortcut MoE green side stream skipped: split returned {actual_sms} "
                f"SMs for requested {sm_count} on device {device_index} ({total_sms} SMs)."
            )
            return None
        err, desc = cu.cuDevResourceGenerateDesc([groups[0]], 1)
        _check_cuda_driver(err)
        err, green_ctx = cu.cuGreenCtxCreate(
            desc,
            cu_device,
            cu.CUgreenCtxCreate_flags.CU_GREEN_CTX_DEFAULT_STREAM,
        )
        _check_cuda_driver(err)
        _, highest = torch.cuda.Stream.priority_range()
        err, stream = cu.cuGreenCtxStreamCreate(
            green_ctx,
            cu.CUstream_flags.CU_STREAM_NON_BLOCKING,
            highest,
        )
        _check_cuda_driver(err)
        _GREEN_CTX_REFS.append((green_ctx, stream))
        log_info_on_rank0(
            logger,
            f"Shortcut MoE overlap: created CUDA green side stream "
            f"({actual_sms} of {total_sms} SMs, priority={highest}).",
        )
        return torch.cuda.ExternalStream(int(stream), device=device_index)
    except Exception as exc:
        print_warning_once(
            f"Shortcut MoE green side stream unavailable, falling back to plain side stream: {exc}"
        )
        return None


class ShortcutMoEOverlapController:
    """Owns the overlap policy and CUDA graph capture-stream selection for a
    Mistral 5 / Nemotron Shortcut model."""

    def __init__(
        self,
        *,
        alt_stream: Optional[torch.cuda.Stream],
        policy: Optional[ShortcutMoEOverlapPolicy],
    ) -> None:
        self.alt_stream = alt_stream
        self.policy = policy
        if alt_stream is not None and policy is not None:
            log_info_on_rank0(
                logger,
                f"Shortcut MoE overlap enabled: {policy}",
            )

    @property
    def enabled(self) -> bool:
        return self.alt_stream is not None

    def resolve_step(
        self, *, num_tokens: int, has_tp_reduce: bool, has_push_comm: bool
    ) -> tuple[
        Optional[torch.cuda.Stream],
        Optional[bool],
        Optional[int],
        bool,
    ]:
        """Resolve ``(fork_stream, clc_override, sm_count, run_epilogue_on_side)``
        for one MoE layer invocation."""
        alt = self.alt_stream
        if alt is None:
            return None, None, None, False

        policy = self.policy
        if policy is None:
            # Legacy behavior for non-Blackwell or non-W4A8 backends.
            run_epilogue_on_side = not (not has_push_comm and has_tp_reduce)
            return alt, None, None, run_epilogue_on_side

        capture_state = _ACTIVE_CAPTURE_STATE.get()
        is_full_graph = capture_state is not None and capture_state.is_full_graph
        clc_override = policy.forces_clc(num_tokens)

        if (
            is_full_graph
            and capture_state.green_stream is not None
            and policy.runs_green_side_stream(num_tokens)
        ):
            fork_stream: torch.cuda.Stream = capture_state.green_stream
            sm_count: Optional[int] = capture_state.green_sm_count
        else:
            fork_stream = alt
            sm_count = None

        if not has_tp_reduce:
            # At TP=1 finish_routed has no collective, so always overlap it with shared experts.
            run_epilogue_on_side = True
        elif not has_push_comm:
            # Without push comm, shared_experts reduces on main, so keep finish_routed on main.
            run_epilogue_on_side = False
        elif policy.side_all_reduce_max_tokens is None:
            # Push comm serializes collectives via mixer_done event; overlap at all token counts.
            run_epilogue_on_side = True
        else:
            run_epilogue_on_side = (
                is_full_graph and num_tokens <= policy.side_all_reduce_max_tokens
            )
        return fork_stream, clc_override, sm_count, run_epilogue_on_side

    @contextlib.contextmanager
    def cuda_graph_capture_context(
        self,
        *,
        num_tokens: int,
        is_full_graph: bool,
        default_stream: torch.cuda.Stream,
    ) -> Iterator[torch.cuda.Stream]:
        """Select the capture stream for a full decode/verify CUDA graph (bounded
        node priority or green-context side stream) and bind active capture state."""
        policy = self.policy
        if (
            not is_full_graph
            or self.alt_stream is None
            or policy is None
            or not torch.cuda.is_available()
        ):
            yield default_stream
            return

        # Respect explicit SGLANG_PLB_STREAM_PRIORITY override when set.
        if envs.SGLANG_PLB_STREAM_PRIORITY.is_set():
            yield default_stream
            return

        device_index = (
            default_stream.device_index
            if getattr(default_stream, "device_index", None) is not None
            else torch.cuda.current_device()
        )
        use_green = (
            policy.runs_green_side_stream(num_tokens)
            and _flashinfer_cutedsl_supports_sm_count()
        )
        green_stream: Optional[torch.cuda.Stream] = None
        green_sm_count: Optional[int] = None
        if use_green and policy.green_sm_count is not None:
            green_stream = get_green_side_stream(device_index, policy.green_sm_count)
            if green_stream is not None:
                green_sm_count = policy.green_sm_count

        lowest, highest = torch.cuda.Stream.priority_range()
        if lowest == highest:
            capture_stream = default_stream
        elif green_stream is not None:
            # Green side stream runs routed MoE at highest priority within its
            # SM partition; main stream runs at lowest priority on remaining SMs.
            capture_stream = get_priority_capture_stream(
                device_index, highest_priority=False
            )
        elif policy.elevates_main_priority(num_tokens):
            # Small decode/verify graph: elevate main stream over default alt.
            capture_stream = get_priority_capture_stream(
                device_index, highest_priority=True
            )
        else:
            # Medium/large decode without green context: keep equal priority
            # with alt so critical-path routed MoE is not preempted.
            capture_stream = default_stream

        state = _ActiveCaptureState(
            is_full_graph=True,
            num_tokens=num_tokens,
            green_stream=green_stream,
            green_sm_count=green_sm_count,
        )
        token = _ACTIVE_CAPTURE_STATE.set(state)
        try:
            yield capture_stream
        finally:
            _ACTIVE_CAPTURE_STATE.reset(token)
