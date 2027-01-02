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
import subprocess
import sys
from pathlib import Path

# isort: off
# Activate MUSA patches before importing the torch ecosystem.
import torchada  # noqa: F401
import torch  # noqa: F401

# isort: on
from setuptools import find_packages, setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

root = Path(__file__).parent.resolve()
sys.path.insert(0, str(root))

from build_info import write_build_info  # noqa: E402

third_party = Path(os.environ.get("SGLANG_MUSA_THIRD_PARTY_DIR", "build/_deps"))
arch = platform.machine().lower()


class _RepoInfo:
    """Configuration for a third-party git repository."""

    def __init__(self, name, git_repository, git_tag):
        self.name = name
        self.git_repository = git_repository
        self.git_tag = git_tag
        self.source_dir = third_party / name


_FLASHINFER_REPO = _RepoInfo(
    name="flashinfer",
    git_repository="https://github.com/flashinfer-ai/flashinfer.git",
    git_tag="bc29697ba20b7e6bdb728ded98f04788e16ee021",
)

_MUTLASS_REPO = _RepoInfo(
    name="mutlass",
    git_repository="https://github.com/MooreThreads/mutlass.git",
    git_tag="3abd6a728aacd190df0d922514aca8a8bc3c46b7",
)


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
    # Speculative device kernels are shared with the JIT launchers, which own
    # the header tree they live in.
    root.parent / "jit" / "include",
    root / _FLASHINFER_REPO.source_dir / "include",
    root / _FLASHINFER_REPO.source_dir / "csrc",
    root / _MUTLASS_REPO.source_dir / "include",
]

sources = [
    "csrc/allreduce/custom_all_reduce.cu",
    "csrc/attention/merge_attn_states.cu",
    "csrc/common_extension_musa.cc",
    "csrc/elementwise/activation.cu",
    "csrc/elementwise/concat_mla.cu",
    "csrc/elementwise/pos_enc.cu",
    "csrc/elementwise/fused_add_rms_norm_kernel.mu",
    "csrc/grammar/apply_token_bitmask_inplace_cuda.cu",
    "csrc/moe/moe_align_kernel.cu",
    "csrc/moe/moe_sum.cu",
    "csrc/moe/moe_sum_reduce.cu",
    "csrc/moe/moe_topk_softmax_kernels.cu",
    "csrc/quantization/gguf/gguf_kernel.cu",
    "csrc/speculative/eagle_utils.cu",
    "csrc/speculative/ngram_utils.cu",
    "csrc/speculative/packbit.cu",
    "csrc/speculative/speculative_sampling.cu",
    "csrc/kvcacheio/transfer.cu",
    "csrc/gemm/per_token_quant_fp8.cu",
    "csrc/gemm/per_token_group_quant_8bit.cu",
    "csrc/gemm/per_token_group_quant_8bit_v2.cu",
    "csrc/memory/weak_ref_tensor.cpp",
    str(_FLASHINFER_REPO.source_dir / "csrc/norm.cu"),
    str(_FLASHINFER_REPO.source_dir / "csrc/renorm.cu"),
    str(_FLASHINFER_REPO.source_dir / "csrc/sampling.cu"),
    # XXX (MUSA): The following files contain MUSA-specific implementations.
    "csrc/musa/pos_encoding_contiguous.mu",
    "csrc/musa/moe_gemv_swiglu.mu",
    "csrc/musa/ternary.mu",
    "csrc/musa/top_k_top_p_sampling.mu",
]

cxx_flags = ["force_mcc"]
libraries = ["c10", "torch", "torch_python"]
extra_link_args = [
    "-Wl,-rpath,$ORIGIN/../../torch/lib",
    f"-L/usr/lib/{arch}-linux-gnu",
    "-lmublasLt",
]

# `arch` is the host CPU architecture in this file.
from torchada import arch as musa_arch  # noqa: E402

# MTGPU_TARGET, then TORCH_MUSA_ARCH_LIST, then the visible devices, then mp_31.
# No device check: a build may target an arch other than the build host's.
musa_archs = musa_arch.target_archs(env=("MTGPU_TARGET", "TORCH_MUSA_ARCH_LIST"))
if len(musa_archs) != 1:
    print(
        "sglang-kernel builds for one MUSA arch per build; "
        f"got {[a.name for a in musa_archs]}"
    )
    sys.exit(1)
musa_target = musa_archs[0]
if musa_target not in musa_arch.ARCHS:
    print(
        f"Unsupported GPU architecture '{musa_target.name}'. "
        f"Expected one of: {[a.name for a in musa_arch.ARCHS]}"
    )
    sys.exit(1)
print(f"Building for MUSA arch {musa_target.name}")
# torch_musa's MUSAExtension takes --offload-arch from TORCH_MUSA_ARCH_LIST.
os.environ["TORCH_MUSA_ARCH_LIST"] = musa_arch.torch_arch_list(musa_archs)

mcc_flags = [
    "-DNDEBUG",
    f"-DOPERATOR_NAMESPACE={operator_namespace}",
    "-O3",
    "-fPIC",
    "-std=c++17",
    *musa_arch.arch_flags(musa_archs),
    "-x",
    "musa",
    "-mtgpu",
    "-Od3",
    "-ffast-math",
    "-fmusa-flush-denormals-to-zero",
    "-fno-strict-aliasing",
    "-DUSE_MUSA",
    "-DENABLE_BF16",
    "-DFLASHINFER_ENABLE_F16",
    "-DFLASHINFER_ENABLE_BF16",
    # flashinfer's sampling.cuh picks CUB SubtractLeft vs the removed legacy
    # FlagHeads through nvcc-only macros, which mcc does not define. The shim
    # is version-gated and is a no-op unless the bundled CUB dropped FlagHeads.
    "-include",
    "musa/musa_flashinfer_cub_compat.cuh",
]

if musa_target.fp8:
    mcc_flags.extend(
        [
            "-DENABLE_FP8",
            "-DFLASHINFER_ENABLE_FP8",
            "-DFLASHINFER_ENABLE_FP8_E4M3",
            "-DFLASHINFER_ENABLE_FP8_E5M2",
        ]
    )

ext_modules = [
    CUDAExtension(
        name="sgl_kernel.common_ops",
        sources=sources,
        include_dirs=include_dirs,
        extra_compile_args={
            "mcc": mcc_flags,
            "cxx": cxx_flags,
        },
        libraries=libraries,
        extra_link_args=extra_link_args,
        py_limited_api=False,
    ),
]


class _CustomBuildExt(BuildExtension):
    """Custom build extension that clones third-party repositories before building."""

    def build_extensions(self):
        super().build_extensions()
        # The source tree serves editable installs; build_lib is what a wheel
        # or setup.py install packs, and build_py has already copied the package there.
        package_dirs = {root / "python" / "sgl_kernel"}
        if self.build_lib and (Path(self.build_lib) / "sgl_kernel").is_dir():
            package_dirs.add(Path(self.build_lib) / "sgl_kernel")
        for package_dir in package_dirs:
            path = write_build_info(package_dir, [a.capability for a in musa_archs])
            print(f"Recorded MUSA arch {musa_target.name} in {path}")

    @staticmethod
    def _clone_and_checkout(repo_path, repo_url, git_tag):
        """Fetch the pinned commit of a repository and check it out.

        Only that commit is fetched: a full clone of these repositories stalls on
        CI links, and the build needs nothing but the pin. Re-running on an
        existing checkout re-fetches the pin instead of cloning again.
        """
        if (repo_path / ".git").exists():
            subprocess.check_call(
                [
                    "git",
                    "-C",
                    str(repo_path),
                    "remote",
                    "set-url",
                    "origin",
                    repo_url,
                ]
            )
        else:
            repo_path.mkdir(parents=True, exist_ok=True)
            subprocess.check_call(["git", "init", "-q", str(repo_path)])
            subprocess.check_call(
                ["git", "-C", str(repo_path), "remote", "add", "origin", repo_url]
            )
        subprocess.check_call(
            [
                "git",
                "-C",
                str(repo_path),
                "fetch",
                "-q",
                "--depth",
                "1",
                "origin",
                git_tag,
            ]
        )
        subprocess.check_call(
            [
                "git",
                "-C",
                str(repo_path),
                "checkout",
                "-q",
                "--force",
                "FETCH_HEAD",
            ]
        )

    def run(self):
        if os.environ.get("SGLANG_MUSA_SKIP_THIRD_PARTY", "0") == "1":
            print(
                "Skipping third-party repositories cloning (SGLANG_MUSA_SKIP_THIRD_PARTY=1)"
            )
        else:
            print("Cloning third-party repositories...")
            self._clone_and_checkout(
                _MUTLASS_REPO.source_dir,
                _MUTLASS_REPO.git_repository,
                _MUTLASS_REPO.git_tag,
            )
            self._clone_and_checkout(
                _FLASHINFER_REPO.source_dir,
                _FLASHINFER_REPO.git_repository,
                _FLASHINFER_REPO.git_tag,
            )
            print("Third-party repositories ready.")

        super().run()


setup(
    name="sglang-kernel",
    version=_get_version(),
    packages=find_packages(where="python"),
    package_dir={"": "python"},
    ext_modules=ext_modules,
    cmdclass={"build_ext": _CustomBuildExt.with_options(use_ninja=True)},
)
