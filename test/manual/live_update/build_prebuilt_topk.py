"""Build two isolated TopK operator libraries ahead of the GPU test, not in the worker.

Under the supplied directory put sgl-kernel/include/utils.h and, under
{before,after}/, sgl-kernel/csrc/moe/moe_topk_softmax_kernels.cu (by basename)
from e27d4fb70f^ and e27d4fb70f respectively. Use a fresh directory per build.
"""

import hashlib
import json
import subprocess
import sys
import sysconfig
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import torch
from torch.utils.cpp_extension import CUDA_HOME, include_paths, library_paths

SOURCES = {
    "utils.h": "c5a517cea019fad7f2b54d607f0d88d1ca66f952",
    "before/moe_topk_softmax_kernels.cu": "82f8b89fcf95747753db2d3974096bf51e94d16b",
    "after/moe_topk_softmax_kernels.cu": "44cf9b3148c9ca24d7168e56d3616f7d28d9e6a2",
}


def build(root):
    for name, oid in SOURCES.items():
        data = (root / name).read_bytes()
        if hashlib.sha1(b"blob %d\0" % len(data) + data).hexdigest() != oid:
            raise ValueError(f"not the expected source: {name}")
    out = root / "build"
    out.mkdir()
    nvcc = str(Path(CUDA_HOME) / "bin/nvcc")
    arch = "sm_%d%d" % torch.cuda.get_device_capability()
    flags = [
        "-std=c++20",
        "-O3",
        f"-D_GLIBCXX_USE_CXX11_ABI={int(torch.compiled_with_cxx11_abi())}",
        *(f"-I{p}" for p in include_paths("cuda")),
        f"-I{sysconfig.get_path('include')}",
        f"-I{root}",
    ]
    host = ["-fPIC", "-fvisibility=hidden", "-fno-gnu-unique"]
    bridge = Path(__file__).with_name("prebuilt_topk.cpp")
    wrapper = out / "bridge.o"
    subprocess.run(["c++", *flags, *host, "-c", bridge, "-o", wrapper], check=True)

    def compile_one(side):
        binary = out / f"{side}.so"
        subprocess.run(
            [
                nvcc,
                *flags,
                "-arch=" + arch,
                "--shared",
                "--cudart=shared",
                "-Xcompiler=" + ",".join(host),
                "--expt-relaxed-constexpr",
                "--expt-extended-lambda",
                "--use_fast_math",
                root / side / "moe_topk_softmax_kernels.cu",
                wrapper,
                *(f"-L{p}" for p in library_paths("cuda")),
                "-ltorch_python",
                "-ltorch",
                "-ltorch_cpu",
                "-ltorch_cuda",
                "-lc10",
                "-lc10_cuda",
                "-o",
                binary,
            ],
            check=True,
        )
        digest = hashlib.sha256(binary.read_bytes()).hexdigest()
        binary.rename(out / f"{digest}.so")
        return side, digest

    with ThreadPoolExecutor(max_workers=2) as pool:
        digests = dict(pool.map(compile_one, ("before", "after")))
    (out / "builds.json").write_text(json.dumps(digests))
    print("Built isolated TopK libraries:", arch, digests)


if __name__ == "__main__":
    build(Path(sys.argv[1]).resolve())
