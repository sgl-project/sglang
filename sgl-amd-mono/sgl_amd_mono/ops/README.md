# `sgl_amd_mono.ops`

Standalone FlyDSL op kernels for AMD Instinct GPUs (`gfx950`), registered into SGLang
through `sglang.kernels.plugin_kernels.amd.ops` via the existing `sglang.srt.plugins`
entry point (`sgl_amd_mono:register_specs`).

## Layout

- `ops/routes.py`: canonical op and `(family, model, dtype, shape)` lookup; returns
  `(op, "")` or `(None, reason)` when declined.
- `ops/common/`: vendored FlyDSL launch, buffer, warmup, pure-PyTorch shuffle, and
  `torch._C` (`RTLD_NOLOAD`) HIP runtime helpers.
- `ops/gemm/common/`: shared MXFP8 GEMM tile generators and scale layouts.
- `ops/<family>/<model>/<dtype>/<shape>/`: one kernel family per leaf folder
  (`gemm`, `moe`, `attention`, `indexer`, `norm`, `comm`, `activation`, `embedding`,
  `sampling`, `decoder`).

## Invariants

1. **One-way dependency**: nothing under `sgl_amd_mono/ops/` imports `sglang`.
2. **No AITER**: nothing under `sgl_amd_mono/ops/` imports `aiter`.
3. **FlyDSL only**: no Triton, Gluon, TLX, TileLang, or raw assembly in `ops/`.
4. **Decided at load**: SGLang queries `find_op(name, isa=...)` once at load and logs
   the decline reason when falling back.
