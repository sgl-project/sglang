# SPDX-License-Identifier: Apache-2.0
"""Build the two prefill DSA top-k CUDA ops for Rubin (SM107) and Blackwell (SM100 family); needs no GPU.

usage: python3 build_natives.py SOURCE_DIR OUT_DIR"""

import shutil
import sys
from pathlib import Path

from torch.utils.cpp_extension import load

ARCHS = ["-gencode=arch=compute_107,code=sm_107", "-gencode=arch=compute_100f,code=sm_100f"]
OPS = {
    "topk_overflow_prefix": ["topk_overflow_prefix.cu", "native_binding.cc"],
    "hcb_prefill_port": ["prefill_port.cu"],
}


def main():
    source, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    for name, files in OPS.items():
        build = Path("/tmp/natives") / name
        build.mkdir(parents=True, exist_ok=True)
        library = load(
            name=name,
            sources=[str(source / f) for f in files],
            extra_include_paths=[str(source / "include"), str(source / "include/sgl_kernel/dsa"), str(source)],
            extra_cflags=["-O3", "-std=c++20", "-DNDEBUG"],
            extra_cuda_cflags=["-O3", "-std=c++20", "-DNDEBUG", *ARCHS],
            build_directory=str(build),
            is_python_module=False,
            verbose=True,
        )
        shutil.copy(library, out / f"{name}.so")


if __name__ == "__main__":
    main()
