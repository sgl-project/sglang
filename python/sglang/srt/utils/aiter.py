# Copyright 2023-2026 SGLang Team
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
"""AITER utility helpers."""

import functools
import logging
import os
import sys
from typing import Optional

from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_platform
from sglang.srt.utils.device import get_hip_version, is_hip

logger = logging.getLogger(__name__)


def use_aiter() -> bool:
    """Whether AITER kernels are on: a ROCm build with SGLANG_USE_AITER set."""
    return get_platform().is_hip and envs.SGLANG_USE_AITER.get()


def use_aiter_gfx95() -> bool:
    return use_aiter() and get_platform().is_gfx95


def use_aiter_bpreshuffle_gfx95() -> bool:
    return use_aiter_gfx95() and get_hip_version() >= (7, 2, 0)


_aiter_chip_info_cached = False


def maybe_pre_warm_aiter_chip_info() -> None:
    """Pre-populate AITER chip info env vars before CUDA graph capture.

    AITER chip info probes can shell out to rocminfo. During graph capture the
    GPU context is locked, so pre-caching CU_NUM/GPU_ARCHS avoids a hang.
    """
    if not use_aiter():
        return

    global _aiter_chip_info_cached
    if _aiter_chip_info_cached:
        return
    _aiter_chip_info_cached = True

    try:
        from aiter.jit.utils.chip_info import get_cu_num, get_gfx
    except ImportError:
        logger.debug("Skip aiter chip info pre-warm because aiter is unavailable")
        return

    try:
        if not os.environ.get("CU_NUM"):
            cu_num = get_cu_num()
            os.environ["CU_NUM"] = str(cu_num)
            logger.info("Pre-warmed aiter CU_NUM=%s", cu_num)

        if not os.environ.get("GPU_ARCHS"):
            gfx = get_gfx()
            os.environ["GPU_ARCHS"] = gfx
            logger.info("Pre-warmed aiter GPU_ARCHS=%s", gfx)
    except Exception as e:
        logger.warning("Failed to pre-warm aiter chip info: %s", e)


@functools.lru_cache(maxsize=None)
def aiter_unified_attention_supports_non_causal() -> bool:
    """Whether the installed AITER ``unified_attention`` accepts ``causal=False``."""
    try:
        from aiter.ops.triton._triton_kernels.attention.unified_attention import (
            kernel_unified_attention_2d,
            kernel_unified_attention_3d,
        )

        # AITER added non-causal attention together with this kernel constexpr.
        return all(
            "CAUSAL" in kernel.arg_names
            for kernel in (kernel_unified_attention_2d, kernel_unified_attention_3d)
        )
    except (ImportError, AttributeError) as e:
        logger.debug("AITER unified_attention non-causal probe failed: %s", e)
        return False


def aiter_dspark_draft_default_on_this_device() -> bool:
    """Whether a hook may pick aiter for a DSpark draft unasked: validated on gfx950 only."""
    from sglang.kernels.arch import current_arch

    hip = current_arch().hip
    return hip is not None and hip.gcn_arch == "gfx950"


def aiter_dspark_draft_reject_reason(
    *,
    draft_is_mla: bool,
    draft_has_sliding_window: bool,
    enable_unified_memory: bool,
    enable_deterministic_inference: bool,
) -> Optional[str]:
    """Why the aiter backend cannot run a DSpark draft, or None when it can;
    the draft verify is unified_attention(causal=False) over a 4D NHD pool."""
    if draft_is_mla:
        return "MLA draft (the aiter MLA verify is causal-only)"
    if draft_has_sliding_window:
        return (
            "sliding-window draft (unified_attention takes no window with causal=False)"
        )
    if not envs.SGLANG_AITER_UNIFIED_VERIFY.get():
        return "SGLANG_AITER_UNIFIED_VERIFY=0"
    if envs.SGLANG_AITER_KV_CACHE_LAYOUT.get().lower() != "nhd":
        return "SGLANG_AITER_KV_CACHE_LAYOUT is not nhd"
    if enable_unified_memory:
        return "unified memory"
    if enable_deterministic_inference:
        return "deterministic inference (unified_attention is not batch-invariant)"
    if not aiter_unified_attention_supports_non_causal():
        return (
            "the installed AITER unified_attention has no causal=False "
            "(ROCm/aiter#7244)"
        )
    return None


def pin_aiter_hip_runtime() -> None:
    """Bind AITER's HIP runtime handle before a NIXL agent installs UCX's hooks."""
    # Workaround: once UCX's memory hooks wrap dlopen, AITER's load_hip_runtime()
    # misses torch's HIP runtime by soname and loads a second one, whose LLVM aborts
    # the process. It caches its first result, so bind it before the agent exists;
    # drop once AITER's _loaded_hip_runtime() finds the runtime by its mapped path.
    if not is_hip() or "aiter" not in sys.modules:
        return
    try:
        import aiter.jit.utils.hip_runtime  # noqa: F401
    except ImportError:
        return
    try:
        import aiter.jit.utils.chip_info  # noqa: F401
    except ImportError:
        pass
    # chip_info imports the same file as top-level `hip_runtime`, a second module
    # with its own cache, so bind both copies.
    for name in ("aiter.jit.utils.hip_runtime", "hip_runtime"):
        module = sys.modules.get(name)
        if module is not None:
            module.load_hip_runtime()
