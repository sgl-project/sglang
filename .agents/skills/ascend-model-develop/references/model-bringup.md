# Model bring-up on Day 0

Start with the model's [cookbook](../../../../docs/cookbook/autoregressive/)
recipe and the [Ascend adaptation guide](../../../../docs/docs/hardware-platforms/ascend-npus/development/support_new_models.mdx).
If there is no matching recipe, identify the closest supported architecture and
list the differences that need validation.

1. Follow the checkpoint's `architectures` through
   [get_model_architecture](../../../../python/sglang/srt/model_loader/utils.py)
   and the [registry](../../../../python/sglang/srt/models/registry.py).
   Confirm the loaded class and whether the native or Transformers path ran.
   For a new native model, check its module's `EntryClass` and import failures.
2. Trace one representative layer from checkpoint keys through `load_weights`
   to the invoked NPU operators. Verify packed projections, rank-local shards
   and scale layout. For multimodal inputs also check placeholder expansion
   and feature counts against the processor.
3. Select the smallest supported topology that fits the weights and KV cache.
   Preserve required quantization and parallelism. Record any reduced context,
   disabled features or differences from the cookbook.

## Example smoke test

On one allocated logical A3 device with the [Qwen3](../../../../docs/cookbook/autoregressive/Qwen/Qwen3.mdx)
environment prepared, set `MODEL` to a pinned local Qwen3-0.6B checkpoint.
This adapts the [BF16 recipe](../../../../docs/src/snippets/configs/Qwen/qwen3-ascend.jsx)
by disabling graph execution explicitly for both phases. Confirm the resolved
settings and [actual eager path](../../ascend-feature-development/references/graph-workflow.md).

```bash
PYTORCH_NPU_ALLOC_CONF=expandable_segments:True sglang serve \
  --model-path "${MODEL:?set MODEL}" --device npu --attention-backend ascend \
  --tp-size 1 --dtype bfloat16 --chunked-prefill-size 256 \
  --cuda-graph-config '{"prefill":{"backend":"disabled"},"decode":{"backend":"disabled"}}' \
  --host 127.0.0.1 --port 30000
```

From a second terminal after readiness, request multiple tokens to exercise
decode as well as prefill.

```bash
curl -fsS --max-time 60 http://127.0.0.1:30000/generate \
  -H 'Content-Type: application/json' \
  -d '{"text":"Count from one to ten: one,","sampling_params":{"temperature":0,"max_new_tokens":8,"ignore_eos":true}}'
```

Check the finish reason, returned token IDs and completion count. Save the
request and response. A successful smoke test establishes execution only.
Compare fixed token inputs with a known-good reference, then measure task
accuracy using the [sgl-eval rule](../../../../.claude/rules/prefer-sgl-eval.md)
and its exceptions. Match harness, generation settings and thinking mode.
For the [Qwen3 CI case](../../../../test/registered/npu/llm_models/test_npu_qwen3_0_6b.py),
verify whether the [test mixin](../../../../python/sglang/test/ascend/gsm8k_ascend_mixin.py)
ran a smoke check or a full evaluation before quoting a score.

Restore the target deployment incrementally. Check affected sequence lengths,
batch sizes, prefix reuse, graph phases and parallel groups. Follow
[model debugging](model-debug.md) at the first failed check and
[model performance](model-performance.md) for the validated configuration.
