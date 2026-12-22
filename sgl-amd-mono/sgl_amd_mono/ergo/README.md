# Amazon Ergo on AMD MI355X

This plugin serves the native [Amazon-FMR/Ergo](https://huggingface.co/Amazon-FMR/Ergo)
checkpoint with [Ergo-dspark](https://huggingface.co/Amazon-FMR/Ergo-dspark).
It requires upstream SGLang's gfx950 Ergo path, AITER, and FlyDSL 0.5.0+.
Use [the recipe](../../test/e2e/ergo_server.py) with
`--enable-amd-monokernel`. The flag is optional: with it off the normal
SGLang model uses the same loaded weights.

```bash
SGLANG_USE_AITER=1 ROCM_QUICK_REDUCE_QUANTIZATION=NONE ROCM_QUICK_REDUCE_CAST_BF16_TO_FP16=0 \
python -m sglang.launch_server \
  --model-path Amazon-FMR/Ergo --trust-remote-code \
  --tp-size 8 --ep-size 8 --shared-experts-tp-size 8 \
  --attention-backend triton --enable-fp32-lm-head --kv-cache-dtype fp8_e4m3 \
  --speculative-algorithm DSPARK --speculative-dspark-block-size 6 \
  --speculative-draft-model-path Amazon-FMR/Ergo-dspark \
  --speculative-draft-kv-cache-dtype bf16 --enable-amd-monokernel \
  --swa-full-tokens-ratio 0.04 --mem-fraction-static 0.81 \
  --chunked-prefill-size 8192 --max-prefill-tokens 16384 \
  --max-running-requests 16 --cuda-graph-max-bs-decode 8 --watchdog-timeout 1200
```

Use the same size for attention TP, shared TP and routed EP. The 256 experts are
contiguous by rank. No expert is tensor-sharded: its full 8192-element output
is normalized before weighting. Do not enable attention DP, EPLB, pipeline
parallelism or ragged verify.

| DSpark proposed tokens | Rows per request | Padded verify batches |
| --- | ---: | --- |
| 6 | 7 | 1, 2 |
| 8 | 9 | 1 |

The graph key decides on every rank. The embedding, dense layer 0, the output
head, sampling and all uncovered batches run in SGLang. Each of layers 1–63
runs one persistent launch from the attention-core output through the two TP
reductions, residuals, shared and routed experts, and the next layer's QKV
projection when present. On BF16 sliding-window (`window=511`) verification
layers (`i >= 2`), `ergo_mono_layer` fuses the sliding-window attention into
the same persistent launch (`SGLANG_AMD_MONO_ERGO_SWA`, default `1`, zero
weight copies). On FP8-KV global verification layers (`i >= 2`, `l_ext <= 8`,
e.g. with `--kv-cache-dtype fp8_e4m3 --kv-cache-dtype-skip-layers sliding_window`),
`ergo_mono_layer` fuses the wave-parallel global FP8 attention into the same
launch (`SGLANG_AMD_MONO_ERGO_GLOBAL`, default `1`, zero weight copies). The
5-layer Qwen3 DSpark draft model runs its own persistent TP8 monokernel
(`ergo_dspark_draft_hip`, widths `[6, 8, 12, 16]`, `SGLANG_AMD_MONO_ERGO_DRAFT`,
default `1`, zero weight copies). The next layer's sliding or global write
locations come from the attention backend, including padded rows. For views
with direct stores the launch scatters K and V separately using 64-bit byte
addresses. Otherwise the attention backend owns the store.

Router and shared weights are BF16. The kernel consumes SGLang's existing
shuffled MXFP4 slabs and quantizes activation blocks of 32 to MXFP8. Q stays
BF16, the state carried across layers stays FP32, and peer reductions sum BF16
partials in FP32. The kernel changes reduction order and forms the FFN norm
statistics from partial moments. It is a tolerance implementation, not a
bitwise substitute. The layer test compares residual, output and QKV with an
independent reference, checks the stored KV bytes, and alternates graphs of
different widths against their eager outputs. The serving test checks DSpark
log probabilities against fresh prefill on both sides of the routing limit.

```bash
pytest test/unit/test_ergo_spec.py test/unit/test_ergo_forward_drift.py
pytest test/kernels/test_ergo_kernels.py
ERGO_MODEL_PATH=/models/Ergo ERGO_DRAFT_MODEL_PATH=/models/Ergo-dspark \
  pytest test/e2e/test_ergo_server.py
```

The layer, stages and kernel harness are adapted from
[vLLM's Apache-2.0 implementation](https://github.com/vllm-project/vllm/tree/2573ec592e42ee0999a422a3b504ed876be29a96/vllm/models/ergo/amd/mono).
The SGLang integration uses the shared plugin peer and guard code, the
SGLang HIP RoPE rounding order, and separate key and value pools.
