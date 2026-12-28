"""Fit a Triton kernel's pipeline depth to the LDS of the ROCm device it runs on."""

import functools

import torch
import triton

from sglang.srt.utils import is_hip

_is_hip = is_hip()


@functools.cache
def lds_layout(device: int) -> tuple[int, str]:
    """(LDS bytes, gfx arch) of a ROCm device."""
    props = triton.runtime.driver.active.utils.get_device_properties(device)
    return props["max_shared_mem"], props["arch"].split(":")[0]


def is_async_copy_enabled(arch: str) -> bool:
    """Whether Triton's AMD pipeliner copies global loads straight into LDS on arch, as
    Triton 3.8's compiler decides: TRITON_HIP_USE_ASYNC_COPY if set, else gfx950 and
    gfx1250 only. Without async copy one stage is staged through registers instead."""
    amd_knobs = getattr(getattr(triton, "knobs", None), "amd", None)
    forced = getattr(amd_knobs, "use_async_copy", None)
    return arch in ("gfx950", "gfx1250") if forced is None else forced


def fit_num_stages(num_stages: int, stage_bytes: int, device: torch.device) -> int:
    """num_stages, lowered on ROCm until the pipelined operand tiles of a plain
    load-and-dot loop (stage_bytes per stage, padding included) fit in device's LDS.
    With async copy LDS holds num_stages copies; without it (every arch but gfx950
    and gfx1250 by default) num_stages - 1, and at least one. The async-copy setting
    is read here, so set TRITON_HIP_USE_ASYNC_COPY before the first launch: callers
    cache the result. Raises if even one stage does not fit."""
    if not _is_hip:
        return num_stages
    limit, arch = lds_layout(device.index)
    via_registers = not is_async_copy_enabled(arch)

    def lds_bytes(stages):
        return max(1, stages - via_registers) * stage_bytes

    while num_stages > 1 and lds_bytes(num_stages) > limit:
        num_stages -= 1
    if lds_bytes(num_stages) > limit:
        raise ValueError(
            f"A {stage_bytes}-byte operand stage does not fit the {limit}-byte LDS "
            f"of {device}; use a smaller tile"
        )
    return num_stages
