# Copyright 2025 SGLang Team. All Rights Reserved.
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

import os
import platform
import sys
from pathlib import Path

import torch
from setuptools import find_packages, setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

root = Path(__file__).parent.resolve()
arch = platform.machine().lower()


def _get_version():
    with open(root / "pyproject.toml") as f:
        for line in f:
            if line.startswith("version"):
                return line.split("=")[1].strip().strip('"')


operator_namespace = "sgl_kernel"
include_dirs = [
    root / "include",
    root / "include" / "impl",
    root / "csrc",
]

# Custom multi-GPU all-reduce (custom/deterministic/quick) is CDNA-oriented
# (peer IPC + wave64). gfx1250 keeps the sources with RDNA4 compile stubs.
# RDNA 3.5 (gfx115x) omits them; single-GPU never all-reduces, and a future
# multi-GPU path would fall back to RCCL.
sources = [
    "csrc/common_extension_rocm.cc",
    "csrc/elementwise/activation.cu",
    "csrc/elementwise/deepseek_v4_topk.cu",
    "csrc/elementwise/dsv4_norm_rope.cu",
    # Native HIP implementation of the same three ops exposed by topk.cu.
    "csrc/elementwise/topk.hip",
    "csrc/grammar/apply_token_bitmask_inplace_cuda.cu",
    "csrc/moe/moe_align_kernel.cu",
    "csrc/moe/moe_topk_softmax_kernels.cu",
    "csrc/moe/moe_topk_sigmoid_kernels.cu",
    "csrc/kvcacheio/transfer.cu",
    "csrc/memory/weak_ref_tensor.cpp",
    "csrc/elementwise/pos_enc.cu",
]

def _get_cxx_standard() -> str:
    override = os.environ.get("SGL_KERNEL_CXX_STANDARD", "").strip()
    if override:
        return override if override.startswith("c++") else f"c++{override}"
    # PyTorch 2.14+ headers use C++20 features (std::string_view::starts_with,
    # std::strong_ordering, requires). Keep C++17 on PyTorch <= 2.13.
    try:
        parts = torch.__version__.split("+")[0].split(".")
        if (int(parts[0]), int(parts[1])) >= (2, 14):
            return "c++20"
    except (ValueError, IndexError):
        pass
    return "c++17"


cxx_std_flag = f"-std={_get_cxx_standard()}"
cxx_flags = ["-O3", cxx_std_flag]
libraries = ["hiprtc", "amdhip64", "c10", "torch", "torch_python"]
extra_link_args = ["-Wl,-rpath,$ORIGIN/../../torch/lib", f"-L/usr/lib/{arch}-linux-gnu"]

default_target = "gfx942"
amdgpu_target = os.environ.get("AMDGPU_TARGET", default_target)

if torch.cuda.is_available():
    try:
        amdgpu_target = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    except Exception as e:
        print(f"Warning: Failed to detect GPU properties: {e}")
else:
    print(f"Warning: torch.cuda not available. Using default target: {amdgpu_target}")

# CDNA3/3.5 (gfx942/gfx950), RDNA4 (gfx1250), and RDNA 3.5 Wave32 (gfx115x:
# gfx1150 Strix Point / gfx1151 Strix Halo). gfx115x shares the same Wave32
# ISA and 64 KB workgroup LDS limit; CU count differs (16 vs 40).
cdna_targets = ["gfx942", "gfx950"]
is_rdna35 = amdgpu_target.startswith("gfx115")
supported_targets = cdna_targets + ["gfx1250"]
if amdgpu_target not in supported_targets and not is_rdna35:
    print(
        f"Warning: Unsupported GPU architecture detected '{amdgpu_target}'. "
        f"Expected one of {supported_targets} or an RDNA 3.5 gfx115x target "
        f"(e.g. gfx1150, gfx1151)."
    )
    sys.exit(1)

if not is_rdna35:
    sources = [
        "csrc/allreduce/custom_all_reduce.hip",
        "csrc/allreduce/deterministic_all_reduce.hip",
        "csrc/allreduce/quick_all_reduce.cu",
        *sources,
    ]

fp8_macro = (
    "-DHIP_FP8_TYPE_FNUZ" if amdgpu_target == "gfx942" else "-DHIP_FP8_TYPE_E4M3"
)  # gfx950, gfx1250, and gfx115x use E4M3

# Dynamic shared-memory budget for the TopK kernels.
# - gfx942 (MI300/MI325): LDS is typically 64KB per workgroup -> keep dynamic smem <= ~48KB
#   (leaves room for static shared allocations in the kernel).
# - gfx95x (MI350), gfx1250, and gfx115x: keep 40KB. gfx115x LDS is 64KB per
#   workgroup, so 40KB fits with room for static allocations.
topk_dynamic_smem_bytes = 48 * 1024 if amdgpu_target == "gfx942" else 40 * 1024

hipcc_flags = [
    "-DNDEBUG",
    f"-DOPERATOR_NAMESPACE={operator_namespace}",
    "-O3",
    "-Xcompiler",
    "-fPIC",
    cxx_std_flag,
    f"--amdgpu-target={amdgpu_target}",
    "-DENABLE_BF16",
    "-DENABLE_FP8",
    fp8_macro,
    f"-DSGL_TOPK_DYNAMIC_SMEM_BYTES={topk_dynamic_smem_bytes}",
]

# Host and device compiler passes must agree on warp width. utils.h otherwise
# reports 64 on the host pass and 32 on a non-GFX9 device pass, which mismatches
# MoE TopK launch bounds on Wave32 parts. CDNA stays on the historical 64 path.
# gfx1250 is left unchanged (already an accepted target).
if is_rdna35:
    warp_and_rdna_flags = ["-DSGL_ROCM_WARP_SIZE=32", "-DSGL_IS_RDNA"]
    hipcc_flags += warp_and_rdna_flags
    cxx_flags += warp_and_rdna_flags

ext_modules = [
    CUDAExtension(
        name="sgl_kernel.common_ops",
        sources=sources,
        include_dirs=include_dirs,
        extra_compile_args={
            "nvcc": hipcc_flags,
            "cxx": cxx_flags,
        },
        libraries=libraries,
        extra_link_args=extra_link_args,
        py_limited_api=False,
    ),
]

setup(
    name="sglang-kernel",
    version=_get_version(),
    packages=find_packages(where="python"),
    package_dir={"": "python"},
    ext_modules=ext_modules,
    cmdclass={"build_ext": BuildExtension.with_options(use_ninja=True)},
)
