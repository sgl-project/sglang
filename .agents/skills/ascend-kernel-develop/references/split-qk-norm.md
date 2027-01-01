# Trace and measure fused_split_qk_norm

The example uses [sgl-kernel-npu 2026.12.0.post7](https://github.com/sgl-project/sgl-kernel-npu/tree/7bd5a99c00be178d9bd9f1a4ccc12f6503c1046c).
Read the target [Dockerfile](../../../../docker/npu.Dockerfile) for the default tag
and archive selection. Check build overrides and the installed wheel independently.

## Check the caller

In [DeepSeek NPU attention](../../../../python/sglang/srt/hardware_backend/npu/modules/deepseek_v2_attention_mla_npu.py),
find both calls. When their respective branches are reached,
`forward_mla_prepare_npu` checks `rows < 65536` and `forward_dsa_prepare_npu`
checks `rows < 65535`. Count rows on the local projection after padding.

- For MLA, check that MLA preprocessing is off, `q_lora_rank` is set and
  the gather-after-QLoRA branch for attention TP slices is inactive.
- For DSA, check that `mla_preprocess_used` is false and the layer has
  a rotary embedding with `is_neox_style` false.
- Both require `dsa_use_prefill_cp(forward_batch)` to be false and no
  model opt-out. Preserve the numerical opt-out in [Kimi-K3](../../../../python/sglang/srt/models/kimi_k3.py).

If all other conditions pass, these are the expected dispatch decisions.
Read the first dimension of the local projection tensor. Request length
can differ because of padding and sharding.

| Local rows | MLA (`qkv_latent`) | DSA (`fused_qkv_a_proj_out`) |
| ---: | --- | --- |
| 65534 | fused | fused |
| 65535 | fused | unfused |
| 65536 | unfused | unfused |

Check dispatch with a spy on the caller's imported symbol. Hold the shape
fixed and exercise an opt-out separately. Establish numerical and device
limits before proposing any threshold change.

For [this operator](https://github.com/sgl-project/sgl-kernel-npu/blob/7bd5a99c00be178d9bd9f1a4ccc12f6503c1046c/python/sgl_kernel_npu/sgl_kernel_npu/operators/norm/fused_split_qk_norm.py),
`auto` and `triton` call the same function. Compare against `torch_native`
for independent arithmetic. Check both normalized outputs, exact copying
of the rotary slice, singleton K dimensions and unchanged inputs. Also
compare with the actual unfused model path, including its epsilon and
rounding behavior.

## Verify the wheel and dispatch

Use the serving interpreter on the NPU host. Match the image's Torch, Python,
CANN, device and host architecture. Start a fresh process after changing
wheels or device visibility. The [registry](https://github.com/sgl-project/sgl-kernel-npu/blob/7bd5a99c00be178d9bd9f1a4ccc12f6503c1046c/python/sgl_kernel_npu/sgl_kernel_npu/operators/utils/registry.py)
selects the generation at import and expects one visible generation.

```bash
python3 -m pip show sgl-kernel-npu
python3 - <<'PYTHON'
import inspect
from sgl_kernel_npu.operators.norm import fused_split_qk_norm as op
from sgl_kernel_npu.operators.utils.registry import get_impl, get_op_name

print(get_op_name(op), inspect.getfile(op), inspect.signature(op))
for name in ("auto", "triton", "torch_native"):
    fn = get_impl(op, name)
    print(name, fn.__module__, fn.__name__)
PYTHON
```

An unknown implementation suggests a name, export or version mismatch.
A generation rejection identifies a declared restriction. A successful
lookup proves registration only. Run the API to exercise lazy imports and
trace the model request to verify the call.

## Build only for a source change

Use separate environments for baseline and candidate wheels.

From the **sgl-kernel-npu root**, prepare a matching Linux NPU environment
using the [build guide](https://github.com/sgl-project/sgl-kernel-npu/blob/7bd5a99c00be178d9bd9f1a4ccc12f6503c1046c/docs/build.md).
With CANN initialized, build via `python3 setup.py --arch-version 2201`
for arch22 or use `3510` for arch35. Install the exact wheel printed after
`ARTIFACT:` into the isolated environment. The `--ops` selector takes
native operator IDs and does not select this Triton function.

## Test the public API

From the **sgl-kernel-npu root**, run the [public tests](https://github.com/sgl-project/sgl-kernel-npu/blob/7bd5a99c00be178d9bd9f1a4ccc12f6503c1046c/tests/python/operators/norm/test_fused_split_qk_norm.py)
including supplementary edge and invalid-input cases with `-m ""`.

```bash
python3 -m pytest tests/python/operators/norm/test_fused_split_qk_norm.py \
  -m "" --impl=auto --impl-ref=torch_native --skip-acc-check=false \
  --enable-perf=false -v -x -rs
```

After checking pass counts and skips, profile the production cases serially
on the same device for each build. Use a fresh directory per run. If needed,
`--npu-device` selects a visible logical index in both pytest commands.

```bash
out=$(mktemp -d) && python3 -m pytest \
  tests/python/operators/norm/test_fused_split_qk_norm.py -k production \
  --impl=auto --impl-ref=torch_native --skip-acc-check=false \
  --prof-dir="$out/profiles" --csv-path="$out/timing.csv" -v -s -rs
```

The [test harness](https://github.com/sgl-project/sgl-kernel-npu/blob/7bd5a99c00be178d9bd9f1a4ccc12f6503c1046c/tests/python/README.md)
times only the tested implementation. With no `--enable-perf` override,
each test selects its own performance shapes. Require populated CSV rows
with `accuracy_checked=True`. At this revision expect eight production cases
(1, 16, 128 and 2048 rows, each with BF16 and FP32 weights). Check
`test_case`, `parameters`, device and warmup before pairing results.
Compare repeated `average_device_task_us`
(mean summed device task time per call) by shape and weight dtype. These
cases use model-derived dimensions. Add traced shapes if the bottleneck
differs. The [Triton implementation](https://github.com/sgl-project/sgl-kernel-npu/blob/7bd5a99c00be178d9bd9f1a4ccc12f6503c1046c/python/sgl_kernel_npu/sgl_kernel_npu/implementation/triton/norm/fused_split_qk_norm.py)
launches one program per row. Compare single-token decode and chunked
prefill separately. Check [cache reuse](../../../../.claude/rules/kernel-benchmark.md)
before extrapolating from repeated inputs.

## Verify integration

From the **SGLang root**, run
`python3 -m pytest test/registered/unit/npu/modules/test_npu_deepseek_v2_attention_mla.py -v`
for [caller coverage](../../../../test/registered/unit/npu/modules/test_npu_deepseek_v2_attention_mla.py).
These tests stub NPU boundaries and use two rows. They do not cover the
thresholds above. For dispatch changes, exercise both prepare functions
at the boundary and check which operator receives the local input.
On hardware, trace fused and fallback paths separately.
If the microbenchmark improves but serving stalls, inspect
layout copies, launch gaps and the fraction of time spent in this kernel
before tuning another tile or changing a guard.
