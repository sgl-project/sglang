Quantization [ModelSlim](https://gitcode.com/Ascend/msit) module.

`--quantization modelslim` flag introduced. To load already quantized models, simply load the model weights. For models quantized with ModelSlim, there's no need to add `--quantization modelslim` argument when starting the engine. The quantization method will be automatically parsed from the downloaded `quant_model_description.json` config.

ModelSlim was developed in the format of compressed_tensors and includes support for various quantization schemes, such as:
- [x] W4A4 dynamic linear
- [x] W8A8 static linear
- [x] W8A8 dynamic linear
- [x] W4A8 dynamic MOE
- [x] W8A8 dynamic MOE

Also ModelSlim module include:
- [x] Automated config detection for modelslim format (without the need to specify --quantization modelslim flag)
- [x] Unit-tests for w4a4 modelslim, w8a8 modelslim

## MiniMax M3.1 Flash on Ascend arch35

For a ModelSlim W8A8 MXFP8 target with a global QuaRot rotation, prepare a
matching DSpark checkpoint once. The target passes rotated hidden states to
the draft. The converter folds the rotation into each of the five input
blocks of the draft FC and saves the original embedding and LM head. It sets
`dspark_use_local_vocab` so that both eager and graph execution use these
tables. Start from the original model for each conversion. Other MiniMax
drafts keep sharing the target vocabulary by default.

The converter keeps the draft's original MXFP8 projections and their UE8M0
scale bytes. SGLang reads the draft quantization from its checkpoint. The
draft FC, vocabulary tables and KV cache stay in BF16.

Run the converter from the repository root with PyTorch and safetensors on CPU.
Use local copies of the original MiniMax-M3.1-Flash model (including `dspark/`)
and its matching ModelSlim export. The tool checks the rotation against both
vocabulary tables and writes a new directory. Allow at least 10 GiB of free disk
space for the output.

```bash
export ORIGINAL=/path/to/MiniMax-M3.1-Flash
export TARGET=/path/to/MiniMax-M3.1-Flash-w8a8-mxfp8
export DRAFT=/path/to/new-mxfp8-draft
python python/sglang/srt/hardware_backend/npu/prepare_minimax_m31_dspark.py \
    --original "$ORIGINAL" --target "$TARGET" --output "$DRAFT"
```

The following single-node example uses eight Ascend 950DT devices, static
verification, a 128-token page size, and decode graphs for batch sizes 1 and
64. Use an `sgl-kernel-npu` build with the MiniMax cached-prefix prefill and
fused decode TopK fixes ([#1208](https://github.com/sgl-project/sgl-kernel-npu/pull/1208)
and [#1209](https://github.com/sgl-project/sgl-kernel-npu/pull/1209)).

```bash
export SGLANG_RAGGED_VERIFY_MODE=static
export SGLANG_DSPARK_ENABLE_MULTI_STREAM=0
export SGLANG_DSPARK_EMBED_IN_GRAPH=1
export SGLANG_DSPARK_FOLDED_PROPOSAL=1
python -m sglang.launch_server \
    --model-path "$TARGET" --tp-size 8 --device npu --attention-backend ascend \
    --quantization modelslim --trust-remote-code --dtype bfloat16 --page-size 128 \
    --language-model-only --reasoning-parser minimax-m3 --tool-call-parser minimax-m3 \
    --context-length 16384 --max-total-tokens 65536 --chunked-prefill-size 1024 \
    --max-running-requests 64 --mem-fraction-static 0.82 \
    --disable-prefill-cuda-graph --cuda-graph-backend-decode full \
    --cuda-graph-bs-decode 1 64 \
    --speculative-algorithm DSPARK --speculative-draft-model-path "$DRAFT" \
    --speculative-draft-attention-backend ascend --speculative-draft-kv-cache-dtype bf16 \
    --speculative-dspark-block-size 7 --speculative-num-draft-tokens 8
```

Check the server log for `DSpark draft uses its checkpoint-local embedding and LM head.`
Verify the average acceptance length as well as accuracy. A target can reject
most proposals and still return correct answers.
