import math

import torch

from sglang.kernels.jit.benchmark import marker
from sglang.kernels.ops.diffusion import (
    try_fused_flux2_qkv_epilogue,
    try_fused_flux2_qkv_epilogue_vibecuda,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.flux2_qkv_epilogue import invoke, make_case, reference

register_cuda_ci(
    est_time=120, stage="base-b-kernel-benchmark", runner_config="1-gpu-b200"
)

BACKENDS = {
    "kda": try_fused_flux2_qkv_epilogue,
    "vibecuda": try_fused_flux2_qkv_epilogue_vibecuda,
}
# (image tokens, text tokens, heads, seed): unit shapes plus 512/1024/2048px TP1/2/4.
WORKLOADS = [
    (17, 7, 4, 20260831),
    (256, 64, 8, 20260832),
    (1024, 512, 24, 20260833),
    (4096, 512, 6, 20260834),
    (4096, 512, 12, 20260835),
    (4096, 512, 24, 20260836),
    (4096, 512, 32, 20260837),
    (16384, 512, 12, 20260838),
    (16384, 512, 24, 20260839),
]
_MEASUREMENTS = {}


@marker.parametrize("img_tokens,txt_tokens,heads,seed", WORKLOADS, WORKLOADS[:2])
@marker.benchmark("impl", ["kda", "vibecuda"], unit="us", gate=["vibecuda"])
def benchmark(img_tokens: int, txt_tokens: int, heads: int, seed: int, impl: str):
    img_qkv, txt_qkv, norms, cache = make_case(img_tokens, txt_tokens, heads, seed=seed)
    expected = reference(img_qkv, txt_qkv, norms, cache)
    out = tuple(torch.full_like(expected[0], float("nan")) for _ in range(3))
    actual = invoke(BACKENDS[impl], img_qkv, txt_qkv, norms, cache, out=out)
    assert actual is not None
    assert all(torch.isfinite(tensor).all() for tensor in actual)
    assert all(torch.equal(a, b) for a, b in zip(actual, expected, strict=True))

    def fn():
        return invoke(BACKENDS[impl], img_qkv, txt_qkv, norms, cache, out=out)

    total_tokens = img_tokens + txt_tokens
    result = marker.do_bench(
        fn,
        use_cuda_graph=False,
        warmup_iters=20,
        replay_iters=1000,
        metrics=(0.5, "avg"),
        memory_args=(
            *img_qkv,
            *txt_qkv,
            *(norm.weight for norm in norms),
            cache,
        ),
        memory_output=out,
        flops=2 * total_tokens * heads * 898,
    )
    _MEASUREMENTS[(img_tokens, txt_tokens, heads, impl)] = result.times[0]
    return result


def _print_summary():
    rows = []
    for img_tokens, txt_tokens, heads, _ in WORKLOADS:
        key = (img_tokens, txt_tokens, heads)
        if (*key, "kda") not in _MEASUREMENTS or (
            *key,
            "vibecuda",
        ) not in _MEASUREMENTS:
            continue
        baseline = _MEASUREMENTS[(*key, "kda")]
        candidate = _MEASUREMENTS[(*key, "vibecuda")]
        rows.append((key, baseline, candidate, baseline / candidate))
    for (img_tokens, txt_tokens, heads), baseline, candidate, speedup in rows:
        print(
            f"flux2_img{img_tokens}_txt{txt_tokens}_h{heads}: "
            f"kda={baseline * 1e3:.6f} ms, vibecuda={candidate * 1e3:.6f} ms, "
            f"speedup={speedup:.6f}x"
        )
    if rows:
        speedups = [row[3] for row in rows]
        print(
            f"Coverage: {len(rows)}/{len(WORKLOADS)} workloads; "
            f"arithmetic={math.fsum(speedups) / len(speedups):.6f}x; "
            f"geometric={math.exp(math.fsum(math.log(x) for x in speedups) / len(speedups)):.6f}x; "
            f"min={min(speedups):.6f}x; max={max(speedups):.6f}x"
        )


if __name__ == "__main__":
    benchmark.run()
    _print_summary()
