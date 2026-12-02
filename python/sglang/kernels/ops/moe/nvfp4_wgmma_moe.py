"""Build grouped FP4 expert kernels for Hopper."""

import functools

from sglang.kernels.jit.utils import cache_once, load_jit
from sglang.kernels.jit.utils.compile.parallel import parallel_compile

WGMMA_BLOCK_SIZE_M = 64
MARLIN_BLOCKS_PER_SM = 2
MAX_LOCAL_EXPERTS = 32


@cache_once
def jit_module(
    size_n: int, size_k: int, adaptive=False, fusion=False, peer_output=False
):
    if adaptive and not fusion:
        gemm = f"sglang::nvfp4_wgmma_moe_compact_gemm<{size_n}, {size_k}>"
    else:
        gemm = f"sglang::nvfp4_wgmma_moe_gemm<{size_n}, {size_k}, {str(adaptive).lower()}, {str(fusion).lower()}>"
    return load_jit(
        "nvfp4_wgmma_moe",
        size_n,
        size_k,
        adaptive,
        fusion,
        cuda_files=["moe/nvfp4_wgmma_moe.cuh"],
        cuda_wrappers=[
            ("norm_gather", f"sglang::nvfp4_wgmma_moe_norm_gather<{size_k}>"),
            ("gemm", gemm),
            ("copy_fallback", "sglang::nvfp4_wgmma_moe_copy_fallback"),
            ("route", "sglang::nvfp4_wgmma_moe_route"),
            ("activate", "sglang::nvfp4_wgmma_moe_activate"),
        ],
        extra_cuda_cflags=["-O3", "-DSGL_MOE_PEER_OUTPUT"] if peer_output else ["-O3"],
        extra_dependencies=["cutlass"],
        extra_ldflags=["-lcuda"],
    )


def build_wgmma_modules(hidden: int, intermediate: int) -> None:
    gemm1_n = 2 * intermediate
    fusion = hidden == intermediate
    variants = [
        (gemm1_n, hidden, True, fusion),
        (gemm1_n, hidden, False, fusion),
        (hidden, intermediate, True, False),
        (hidden, intermediate, False, False),
    ]
    parallel_compile(
        functools.partial(jit_module, *variant) for variant in dict.fromkeys(variants)
    )
