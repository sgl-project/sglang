# Kernel Benchmarking with `sglang.kernels.jit.benchmark.marker`

Every benchmark must defeat L2 cache reuse -- see [rules/kernel-benchmark.md](../../../../.claude/rules/kernel-benchmark.md).

Place `bench_*.py` under `test/registered/kernels/benchmark/<group>/` with `stage="base-b-kernel-benchmark"`. Use `1-gpu-large` (H100) by default, `1-gpu-small` for SM120 paths, and `1-gpu-b200` for SM100 paths and hot kernels served on B200 (note B200 benchmark and unit runners differ).

## CI regression gating

Marker benchmarks feed a regression check: CI sets `SGLANG_JIT_BENCHMARK_OUTPUT` so every case writes a record, `kernel-bench-nightly.yml` runs each runner's benchmark suite with full ranges and publishes a per-GPU baseline, and the PR's `kernel-bench-compare` job reports cases slower than baseline beyond the benchmark's `tolerance` (the Compare step fails, but the job does not block merge).

By default every line is checked (`gate=...`). When a benchmark includes reference lines such as `torch` or `flashinfer`, list only this repo's own implementations in `@marker.benchmark(..., gate=[...])` (`gate=[]` checks nothing). `tolerance=marker.Tolerance(rel=..., abs_us=...)` sets allowed slowdown.

## Public API (`sglang.kernels.jit.benchmark.marker` and `utils`)

Public `marker` names: `benchmark`, `parametrize`, `do_bench`, `skip`, `BenchResult`, `BenchSkip`.

- **`@marker.benchmark(line_arg, line_vals, *, unit="us", gate=..., tolerance=...)`** -- **innermost** decorator (bottom of the stack, directly above `def benchmark`). Declares the column axis: each value in `line_vals` becomes a result column, and `line_arg` matches a parameter name on `benchmark`. `unit` is `"us" | "ms" | "s"`.
- **`@marker.parametrize(names, vals, ci_vals=None)`** -- stackable decorator adding a row axis (Cartesian product across stacked decorators). `names` may be a single name (`"size"`) or comma-separated correlated tuple axis (`"h,d"`, with `vals` as tuples like `[(1, 64), (2, 128)]`). Pass the optional third `ci_vals` for a smaller sweep auto-selected under `is_in_ci()`.
- **`marker.do_bench(fn, *, input_args=(), input_kwargs={}, ...)`** -- runs `fn` under CUDA graph (default) or a naive loop, returning a `BenchResult`. Key knobs:
  - `memory_args`: defaults to `"all"` (footprint derived from all input args/kwargs). Pass an explicit tuple of tensors (e.g. `(k, v, indices)`) to count only tensors the kernel touches.
  - `memory_output`: defaults to `"out"` -- re-runs `fn` once to capture its returned tensor and count it. For in-place kernels (returning `None`), pass the written tensors explicitly (e.g. `memory_output=(k, v)`); the re-run is skipped. Set `None` to count no output.
  - Together `memory_args` + `memory_output` produce the GB/s column; with both defaults `out = f(src)` reports `bytes(src) + bytes(out)`.
  - `graph_clone_args` / `graph_clone_kwargs`: which inputs to clone per CUDA-graph iteration to defeat L2 cache reuse. Defaults to `"all"`. If narrowed, keep every read, in-place, and write/output tensor (write tensors set rotation count and otherwise stay L2-hot). Only write-only unused buffers can be skipped.
  - `use_cuda_graph=False`: only when the kernel cannot be captured.
  - `metrics=(0.5, "avg")`: reported quantiles (first metric becomes table latency column).
  - `disable_log_bandwidth` (defaults from `SGLANG_JIT_BENCHMARK_DISABLE_LOG_BANDWIDTH=1`): skips the bandwidth column (useful for compute-bound kernels).
- **`utils.create_random(*shape)` / `utils.create_empty(*shape)`** -- shorthand for `torch.randn` / `torch.empty` with `DEFAULT_DTYPE` (`bfloat16`) and `DEFAULT_DEVICE` (`"cuda"`), overridable via `dtype=` / `device=`.
- **`utils.get_benchmark_range(full_range, ci_range)`** -- returns `ci_range` under `is_in_ci()`, `full_range` locally (for `benchmark(...)` column axes; prefer `ci_vals` on `parametrize`).

## Example (`test/registered/kernels/benchmark/elementwise/bench_scale.py`)

```python
import torch

from sglang.kernels.jit.benchmark import marker
from sglang.kernels.jit.benchmark.utils import create_random
from sglang.kernels.ops.elementwise.scale import scale as jit_scale
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(
    est_time=6, stage="base-b-kernel-benchmark", runner_config="1-gpu-large"
)


@torch.compile()
def torch_impl_scale(src: torch.Tensor, factor: float) -> torch.Tensor:
    return src * factor


FN_MAP = {
    "jit": jit_scale,
    "torch": torch_impl_scale,
}


@marker.parametrize("size", [2**n for n in range(10, 20)], [4096, 65536])
@marker.benchmark("impl", ["jit", "torch"], gate=["jit"])
def benchmark(size: int, impl: str):
    src = create_random(size)
    factor = 2.0
    return marker.do_bench(
        FN_MAP[impl],
        input_args=(src, factor),
        # `src` is read -> clone it per iter to avoid L2 reuse; factor is a scalar.
        graph_clone_args=(0,),
    )


if __name__ == "__main__":
    benchmark.run()
```

**Key points:**

- `line_arg` (`"impl"`) and every `parametrize` name (`"size"`) must match parameters on `benchmark(...)`.
- Stack `@parametrize` above `@marker.benchmark` (`@marker.benchmark` is always innermost).
- Call `benchmark.run()` (no `print_data=` kwarg).
- Real references: `test/registered/kernels/benchmark/layernorm/bench_qknorm.py` (multi-axis `parametrize` + in-place `memory_output`), `test/registered/kernels/benchmark/kvcache/bench_store_cache.py` (scoped `memory_args`/`memory_output` + selective `graph_clone_args`).

## Running and baseline comparison

```bash
# Run locally
python test/registered/kernels/benchmark/elementwise/bench_scale.py

# Run benchmark suite like CI
(cd test && python3 run_suite.py --hw cuda --suite base-b-kernel-benchmark-test-1-gpu-large)

# Record and compare against a baseline (e.g. nightly kernel-bench-baseline artifact)
SGLANG_JIT_BENCHMARK_OUTPUT=/tmp/kb python test/registered/kernels/benchmark/elementwise/bench_scale.py
python3 scripts/ci/utils/kernel_bench_baseline.py build --inputs /tmp/kb_main --out /tmp/baseline.json
python3 scripts/ci/utils/kernel_bench_baseline.py compare --baseline /tmp/baseline.json --current /tmp/kb
```
