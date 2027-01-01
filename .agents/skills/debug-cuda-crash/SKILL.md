---
name: debug-cuda-crash
description: Debug CUDA crashes in SGLang using kernel API logging.
---

# Debugging CUDA Crashes with Kernel API Logging

Use SGLang's `@debug_kernel_api` logging to capture tensor metadata, statistics,
and crash-safe inputs BEFORE a CUDA kernel aborts (illegal memory access,
device-side assert, out-of-bounds, NaN/Inf, OOM).

## Coverage

Covered boundaries (both LLM and diffusion):
- Custom ops via `register_custom_op(...)` and `register_custom_op_from_extern(...)`
- LLM attention, linear, quantization, and multi-platform wrapper entry points
- Diffusion attention, linear, rotary, and custom-op wrapper entry points
- Selected direct `torch.ops.sglang.*` hotspots and model-specific bypasses

Not automatically covered: arbitrary pure PyTorch calls. If no logs appear,
verify `SGLANG_KERNEL_API_LOGLEVEL`, `SGLANG_KERNEL_API_LOGDEST`, and that the
failing path crosses a covered boundary. Unset `SGLANG_KERNEL_API_LOGLEVEL` in
production (zero overhead when disabled).

## Environment Variables & Log Levels

| Variable | Values | Behavior |
| --- | --- | --- |
| `SGLANG_KERNEL_API_LOGLEVEL` | `0` (default) | Disabled |
| | `1` | Function names only |
| | `3` | Inputs/outputs with shape, dtype, device, contiguity (start here for crashes) |
| | `5` | Level 3 + tensor stats (`min`, `max`, `mean`, `nan_count`, `inf_count`) |
| | `10` | Level 5 + crash-safe `inputs.pt`, `outputs.pt`, `metadata.json` saved before execution |
| `SGLANG_KERNEL_API_LOGDEST` | `stdout`, `stderr`, `<path>`, `log_%i.txt` | Output destination (`%i` = PID); prefer a file over stdout on crashes |
| `SGLANG_KERNEL_API_DUMP_DIR` | `<path>` (supports `%i`) | Root directory for level-10 dumps |
| `SGLANG_KERNEL_API_DUMP_INCLUDE` | shell wildcard(s) | Only dump matching API names (e.g. `'sglang.custom_op.*'`) |
| `SGLANG_KERNEL_API_DUMP_EXCLUDE` | shell wildcard(s) | Skip matching API names (e.g. `'*.fake_impl'`) |

### Compact Output Excerpts

Level 3/5 entry (level 5 adds `min`/`max`/`mean`/`nan_count`/`inf_count`):

```text
[2026-03-19 00:47:30] SGLang Kernel API Call: sglang.quant_method.UnquantizedLinearMethod.apply
  arg[1]=Tensor(shape=(1, 1024), dtype=torch.bfloat16, device=cuda:0, is_contiguous=True,
                min=-27.25, max=28.50, mean=0.0117, nan_count=0, inf_count=0)
  return=Tensor(shape=(1, 4096), dtype=torch.bfloat16, device=cuda:0, is_contiguous=True)
```

Level-10 dump directory (`<ts>_pid<pid>_<func>_call<N>/`) contains `inputs.pt`
(saved BEFORE execution, survives crashes), `outputs.pt` (absent on crash), and
`metadata.json`:

```json
{"function_name": "RotaryEmbedding.forward", "process_id": 919286,
 "execution_status": "exception", "input_tensor_keys": ["arg_0", "arg_1", "arg_2"]}
```

Quick start (single process):

```bash
export SGLANG_KERNEL_API_LOGLEVEL=3          # 5 for NaN/Inf, 10 for crash dumps
export SGLANG_KERNEL_API_LOGDEST=crash.log   # safer than stdout when process aborts
export SGLANG_KERNEL_API_DUMP_DIR=/tmp/sglang_kernel_api_dumps  # needed for level 10
python3 my_script.py
```

CUDA graph capture note: level-5 statistics (`statistics=[skipped: CUDA graph capture in progress]`) and level-10 CPU tensor copies are intentionally skipped during CUDA graph capture to avoid capture-time errors. Temporarily disable CUDA graph / piecewise CUDA graph when you need level-5 stats or level-10 dumps from a real model run. Level-10 dumps are call-boundary snapshots, not guaranteed one-click replays for stateful modules.

## Multi-Process Logging & Filtering

Use `%i` (expands to PID) in both log and dump paths to prevent ranks from colliding, and filter noisy level-10 runs with shell wildcards:

```bash
export SGLANG_KERNEL_API_LOGLEVEL=10
export SGLANG_KERNEL_API_LOGDEST=debug_rank_%i.log
export SGLANG_KERNEL_API_DUMP_DIR=/tmp/sglang_kernel_api_dumps_%i
export SGLANG_KERNEL_API_DUMP_INCLUDE='sglang.custom_op.*'
export SGLANG_KERNEL_API_DUMP_EXCLUDE='*.fake_impl'

torchrun --nproc_per_node=4 my_script.py
```

## Error-Class Checklist

### Illegal Memory Access / Device-Side Assert (`LOGLEVEL=3`)
- Compare tensor shapes across inputs (e.g. `query` last dim `256` vs `key` last dim `64` -> projection/head-packing/cache-layout bug, not the rotary kernel itself).
- Verify dtypes, CUDA vs CPU placement, and `is_contiguous`.
- Find the last call with inputs logged and no `Output:` line.

### NaN / Inf (`LOGLEVEL=5`)
- Scan `min`, `max`, `mean`, `nan_count`, `inf_count` backwards to find the earliest boundary where bad values enter (often upstream of the crashing kernel).

### Out of Memory (`LOGLEVEL=3`)
- Inspect batch size, sequence length, frame count, or image resolution in tensor shapes for accidental full-sequence/full-image materialization where a per-token/per-frame tensor was expected.

## Low-Level CUDA Tooling

### `compute-sanitizer` (memory errors)

```bash
SGLANG_KERNEL_API_LOGLEVEL=3 SGLANG_KERNEL_API_LOGDEST=debug.log \
  compute-sanitizer --tool memcheck python3 repro.py
```

Match the sanitizer's failing kernel (`Invalid __global__ write ... in SomeKernel`) with the last logged API boundary in `debug.log`. Try `CUDA_LAUNCH_BLOCKING=1` only as a follow-up (it alters timing and can mask concurrency bugs).

### `cuda-gdb` (stack traces)

```bash
SGLANG_KERNEL_API_LOGLEVEL=3 SGLANG_KERNEL_API_LOGDEST=debug.log \
  cuda-gdb --args python3 repro.py
# inside cuda-gdb: run -> where
```

### Kernel-Level `printf()` & Assertions

Flush device `printf()` after launch with `torch.cuda.synchronize()`. Remove temporary `printf()` calls, host `print()` probes, and synchronization flushes before committing — do not leave bringup trace switches behind in runtime code or `python/sglang/srt/environ.py`. In warp-specialized kernels, do not gate on `threadIdx.x == 0` alone (it only prints warp 0 and misses other warps/groups):

```cpp
// Representative lane per warp:
if ((threadIdx.x % 32) == 0) {
  printf("block=%d warp=%d\n", blockIdx.x, threadIdx.x / 32);
}
assert(value >= 0.0f && "value must be non-negative");
static_assert(BLOCK_SIZE % 32 == 0, "BLOCK_SIZE must be warp aligned");
```

| Kernel Type | Print Condition | Notes |
| --- | --- | --- |
| Simple kernel | `threadIdx.x == 0 && blockIdx.x == 0` | One thread per launch/block |
| Warp-specialized | `(threadIdx.x % 32) == 0` | One lane per warp |
| Group-specialized | One representative lane per group | Match kernel scheduling layout |
