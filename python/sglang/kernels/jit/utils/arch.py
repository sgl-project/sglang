"""JIT compile target and default compile flags.

Runtime decisions (capability, SM count, feature support) read
`sglang.kernels.arch`; this module only decides what nvcc/hipcc compiles for.
"""

from __future__ import annotations

import logging
import os
import re
import subprocess
from typing import List, Literal

import msgspec
import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils.common import (
    cache_once,
    is_hip_runtime,
    is_musa_runtime,
    is_sail_runtime,
    rocm_gcn_arch_name,
)
from sglang.srt.environ import envs
from sglang.srt.utils.device import is_cuda

logger = logging.getLogger(__name__)


class CompileArch(msgspec.Struct, frozen=True):
    major: int
    minor: int
    suffix: str

    @classmethod
    def for_capability(cls, major: int, minor: int) -> CompileArch:
        """The CUDA target for an explicitly requested capability."""
        return cls(major, minor, _cuda_arch_suffix(major, minor))

    @property
    def target_name(self) -> str:
        return f"{self.major}.{self.minor}{self.suffix}"

    @property
    def jit_flag(self) -> str:
        return f"-DSGL_CUDA_ARCH={self.major * 100 + self.minor * 10}"


@cache_once
def jit_cuda_version() -> tuple[int, ...]:
    """CUDA version of the nvcc that JIT builds actually run.

    The target has to match the compiler, not the toolkit PyTorch was built
    against: a cu130 wheel on a CUDA 12.8 toolkit would otherwise select
    `sm_120f`, which nvcc 12.8 rejects. Falls back to `torch.version.cuda` when
    nvcc cannot be probed.
    """
    # toolchain imports this module at load time, so its import stays local.
    from sglang.kernels.jit.utils.compile.toolchain import cuda_home

    nvcc = os.path.join(cuda_home(), "bin", "nvcc")
    try:
        output = subprocess.check_output([nvcc, "--version"], text=True)
        match = re.search(r"release (\d+)\.(\d+)", output)
        if match is not None:
            return int(match.group(1)), int(match.group(2))
        logger.warning("Cannot parse `%s --version` output: %s", nvcc, output)
    except (OSError, subprocess.SubprocessError) as error:
        logger.warning("Cannot run `%s --version`: %s", nvcc, error)
    from sglang.srt.utils.device import get_cuda_version

    return get_cuda_version()


def _sail_arch_suffix(major: int, minor: int) -> str:
    """SAIL devices below the SM89 capability require the arch-specific target
    variant for JIT compilation (the ``"a"`` suffix); SM89+ SAIL devices stay
    unsuffixed like HIP/MUSA.
    """
    return "a" if (major <= 8 and minor < 9) else ""


def _cuda_arch_suffix(major: int, minor: int) -> str:
    """Mirror FlashInfer's `_normalize_cuda_arch`: 9.x/10.x+ -> "a"; 12.0 -> "f"
    and 12.x (x>0) -> "a" (SM120/SM121 need separate cubins to avoid
    cudaErrorIllegalInstruction); below 9.0 -> plain.

    The family-specific "f" target needs a CUDA >= 12.9 nvcc; older toolkits
    fall back to "a", which SM120 has had since 12.8. Plain sm_120 is never a
    valid fallback: without an a/f target CUTLASS's SM120 atoms lose LDSM/STSM
    and compile down to trap stubs (verified via SASS), which asserts at launch
    instead of failing the build.
    """
    if major == 9:
        return "a"
    if major == 12:
        if minor == 0 and jit_cuda_version() >= (12, 9):
            return "f"
        return "a"
    if major >= 10:
        return "a"
    return ""


MODULE_USES_CUTLASS = ["deep_select_topk"]


@cache_once
def get_compile_arch(kernel_name: str = "") -> CompileArch:
    """The target JIT builds compile for: the local GPU, with its a/f suffix.

    Only the build pipeline reads this; kernels branch on `sglang.kernels.arch`.
    """
    cuda = current_arch().cuda
    try:
        major, minor = (
            cuda.capability if cuda is not None else torch.cuda.get_device_capability()
        )
    except Exception:
        logger.warning("Cannot detect CUDA architecture.")
        major, minor = 0, 0  # invalid value to trigger compile error if used
    # JIT builds target the exact local GPU, so the arch-specific target is
    # always correct on Hopper+ and unlocks arch-only instructions (redux.f32).
    # HIP/MUSA capability numbers aren't CUDA SM versions and stay unsuffixed.
    if is_hip_runtime() or is_musa_runtime():
        suffix = ""
    elif is_sail_runtime():
        suffix = _sail_arch_suffix(major, minor)
    else:
        suffix = _cuda_arch_suffix(major, minor)
        if (major, minor) == (10, 7) and kernel_name in MODULE_USES_CUTLASS:
            from flashinfer.compilation_context import cutlass_supports_sm107

            if not cutlass_supports_sm107():
                major, minor, suffix = 10, 0, "f"

    return CompileArch(major, minor, suffix)


CudaArchPolicy = Literal["specific", "family"]
NvccHostOptLevel = Literal[0, 1, 2, 3]


def resolve_nvcc_host_opt_flag(opt_level: NvccHostOptLevel | None) -> str | None:
    """Return ``-O<level>`` for nvcc host code, or None on non-nvcc backends.

    In nvcc, ``-O<n>`` sets only the host C++ compiler optimization level while
    device ``cicc``/``ptxas`` stay at ``-O3`` (unlike ``-Xcompiler -O0``, which
    nvcc places before its own trailing ``-O3`` so host code stays at ``-O3``).
    HIP, MUSA, and SAIL apply ``-O<n>`` to device codegen too, so non-nvcc
    backends ignore this override.
    """
    if opt_level is None:
        return None
    if type(opt_level) is not int or opt_level not in (0, 1, 2, 3):
        raise ValueError(
            f"Invalid nvcc_host_opt_level={opt_level!r}; expected 0, 1, 2, 3, or None."
        )
    if is_hip_runtime() or is_musa_runtime() or is_sail_runtime():
        return None
    return f"-O{opt_level}"


def get_family_compile_arch(kernel_name: str = "") -> CompileArch:
    """The family-specific target of the local GPU (``sm_100f`` for 10.0 and
    10.3), which every device of that family runs; the local target where there
    is none (before Blackwell, nvcc older than 12.9, HIP/MUSA/SAIL).

    A family build gives up what only the arch-specific target has, such as
    its instructions and its larger static shared memory, so that one artifact
    serves the whole family.
    """
    arch = get_compile_arch(kernel_name)
    if is_hip_runtime() or is_musa_runtime() or is_sail_runtime():
        return arch
    if arch.major < 10 or jit_cuda_version() < (12, 9):
        return arch
    return CompileArch(arch.major, 0, "f")


def resolve_compile_arch(
    policy: CudaArchPolicy | None = None, kernel_name: str = ""
) -> CompileArch:
    """The target JIT module ``kernel_name`` compiles for under ``policy``: the
    local GPU's arch-specific one ("specific") or its family's ("family"). None
    takes ``SGLANG_JIT_CUDA_ARCH_POLICY``."""
    policy = policy or envs.SGLANG_JIT_CUDA_ARCH_POLICY.get()
    if policy == "specific":
        return get_compile_arch(kernel_name)
    if policy == "family":
        return get_family_compile_arch(kernel_name)
    raise ValueError(
        f"Unknown CUDA arch policy {policy!r}; expected 'specific' or 'family'"
    )


def get_default_target_flags(
    arch: CompileArch | None = None,
    *,
    with_device: bool = True,
    nvcc_host_opt_level: NvccHostOptLevel | None = None,
) -> List[str]:
    """Default compile flags for `arch`, defaulting to the detected local GPU.

    On HIP, ``with_device=False`` (a module hipcc never compiles) skips the GPU
    probe; otherwise a failed probe raises instead of guessing the FP8 format.
    """
    nvcc_opt_flag = resolve_nvcc_host_opt_flag(nvcc_host_opt_level)
    if is_hip_runtime():
        flags = ["-DUSE_ROCM", "-std=c++20", "-O3"]
        if with_device:
            # Must match the --offload-arch that toolchain.target_flags emits.
            if "gfx942" in rocm_gcn_arch_name():
                flags.append("-DHIP_FP8_TYPE_FNUZ=1")
            else:
                flags.append("-DHIP_FP8_TYPE_E4M3=1")
            # The headers default to wave64; gfx1250 is wave32.
            if "gfx1250" in rocm_gcn_arch_name():
                flags.append("-DSGL_ROCM_WARP_SIZE=32")
        return flags
    if is_musa_runtime():
        if arch is None:
            arch = get_compile_arch()
        return [
            arch.jit_flag,
            "-std=c++20",
            "-O3",
            "-DUSE_MUSA=1",
        ]
    else:
        if arch is None:
            arch = get_compile_arch()
        flags = [
            arch.jit_flag,
            "-std=c++20",
            nvcc_opt_flag or "-O3",
            "--expt-relaxed-constexpr",
        ]
        if is_sail_runtime():
            flags.append("-DUSE_SAIL=1")
        return flags


@cache_once
def is_arch_support_pdl() -> bool:
    # SAIL devices report CUDA capabilities but do not implement PDL.
    if is_sail_runtime():
        return False
    return current_arch().supports_pdl


def get_activation_cuda_cflags() -> list[str]:
    if is_cuda():
        return ["--use_fast_math"]
    return []
