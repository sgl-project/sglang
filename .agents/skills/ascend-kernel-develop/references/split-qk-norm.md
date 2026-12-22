# Trace and measure fused_split_qk_norm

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

Probe 65534, 65535 and 65536 rows. At 65535 only the eligible MLA call
selects fusion. Establish numerical and device limits before proposing any
threshold change.

For [this operator](https://github.com/sgl-project/sgl-kernel-npu/blob/a1810790d3cf0db7332eb1c836b3bcb1f5f0d578/python/sgl_kernel_npu/sgl_kernel_npu/operators/norm/fused_split_qk_norm.py),
`auto` and `triton` call the same function. Compare against `torch_native`
for independent arithmetic. Check both normalized outputs, exact copying
of the rotary slice, singleton K dimensions and unchanged inputs. Also
compare with the actual unfused model path, including its epsilon and
rounding behavior.

## Test each wheel in its own environment

From the **sgl-kernel-npu root**, prepare a matching Linux NPU environment
using the [build guide](https://github.com/sgl-project/sgl-kernel-npu/blob/a1810790d3cf0db7332eb1c836b3bcb1f5f0d578/docs/build.md).
With CANN initialized, build via `python3 setup.py --arch-version 2201`
for arch22 or use `3510` for arch35. Install the exact wheel printed after
`ARTIFACT:` into the isolated environment. The `--ops` selector takes
native operator IDs and does not select this Triton function.

Run the [public tests](https://github.com/sgl-project/sgl-kernel-npu/blob/a1810790d3cf0db7332eb1c836b3bcb1f5f0d578/tests/python/operators/norm/test_fused_split_qk_norm.py)
including supplementary edge and invalid-input cases with `-m ""`.

```bash
python3 -m pip show sgl-kernel-npu
python3 -c 'import sgl_kernel_npu as k; print(k.__file__)'
python3 -m pytest tests/python/operators/norm/test_fused_split_qk_norm.py \
  -m "" --impl=auto --impl-ref=torch_native --skip-acc-check=false \
  --enable-perf=false -v -x -rs
```

After checking pass counts and skips, profile the production cases serially
on the same device for each build. Use a fresh directory per run.

```bash
out=$(mktemp -d) && python3 -m pytest \
  tests/python/operators/norm/test_fused_split_qk_norm.py -k production \
  --impl=auto --impl-ref=torch_native --skip-acc-check=false \
  --prof-dir="$out/profiles" --csv-path="$out/timing.csv" -v -s -rs
```

The [test harness](https://github.com/sgl-project/sgl-kernel-npu/blob/a1810790d3cf0db7332eb1c836b3bcb1f5f0d578/tests/python/README.md)
times only the tested implementation. With no `--enable-perf` override,
each test selects its own performance shapes. Require populated CSV rows
with `accuracy_checked=True`. Compare repeated `average_device_task_us`
(mean summed device task time per call) by shape and weight dtype. These
cases use model-derived dimensions. Add traced shapes if the bottleneck
differs. The [Triton implementation](https://github.com/sgl-project/sgl-kernel-npu/blob/a1810790d3cf0db7332eb1c836b3bcb1f5f0d578/python/sgl_kernel_npu/sgl_kernel_npu/implementation/triton/norm/fused_split_qk_norm.py)
launches one program per row. Compare single-token decode and chunked
prefill separately. Check [cache reuse](../../../../.claude/rules/kernel-benchmark.md)
before extrapolating from repeated inputs.

## Verify integration

From the **SGLang root**, run
`python3 -m pytest test/registered/unit/npu/modules/test_npu_deepseek_v2_attention_mla.py -v`
for [caller coverage](../../../../test/registered/unit/npu/modules/test_npu_deepseek_v2_attention_mla.py).
These tests stub NPU boundaries. They do not cover the row thresholds.
For dispatch changes add focused boundary cases and check which operator
receives the local input. On hardware, trace fused and fallback paths
separately. If the microbenchmark improves but serving stalls, inspect
layout copies, launch gaps and the fraction of time spent in this kernel
before tuning another tile or changing a guard.
