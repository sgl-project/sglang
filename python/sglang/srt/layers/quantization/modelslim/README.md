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

Use the original MiniMax-M3.1-Flash `dspark/` directory with its matching
ModelSlim W8A8 MXFP8 target. Keep the original model index and the shards
containing the embedding and LM head in the parent directory of `dspark/`.
The target LM head includes the final normalization scale, so the draft
needs both original tables, including for anchor tokens.

SGLang detects the draft's MXFP8 weights and the target's QuaRot metadata.
Each TP rank folds the rotation into its own rows of the five BF16 FC
blocks at load time. The normal TP loaders read the original vocabulary
tables.
The MXFP8 projections and their UE8M0 scale bytes stay unchanged.
Use the unmodified draft on every launch. A pre-folded FC would apply the
rotation twice.

The following single-node example uses eight Ascend 950DT devices, static
verification, a 128-token page size, and decode graphs for batch sizes 1 and
64. Use an `sgl-kernel-npu` build with the MiniMax cached-prefix prefill and
fused decode TopK fixes ([#1208](https://github.com/sgl-project/sgl-kernel-npu/pull/1208)
and [#1209](https://github.com/sgl-project/sgl-kernel-npu/pull/1209)).

```bash
export ORIGINAL=/path/to/MiniMax-M3.1-Flash
export TARGET=/path/to/MiniMax-M3.1-Flash-w8a8-mxfp8
export SGLANG_RAGGED_VERIFY_MODE=static
export SGLANG_DSPARK_ENABLE_MULTI_STREAM=0
export SGLANG_DSPARK_EMBED_IN_GRAPH=1
export SGLANG_DSPARK_FOLDED_PROPOSAL=1
python -m sglang.launch_server \
    --model-path "$TARGET" --tp-size 8 --device npu --attention-backend ascend \
    --quantization modelslim --trust-remote-code --dtype bfloat16 --page-size 128 \
    --pre-warm-nccl --language-model-only --reasoning-parser minimax-m3 --tool-call-parser minimax-m3 \
    --context-length 16384 --max-total-tokens 65536 --chunked-prefill-size 1024 \
    --max-running-requests 64 --mem-fraction-static 0.82 \
    --disable-prefill-cuda-graph --cuda-graph-backend-decode full \
    --cuda-graph-bs-decode 1 64 \
    --speculative-algorithm DSPARK --speculative-draft-model-path "$ORIGINAL/dspark" \
    --speculative-draft-attention-backend ascend --speculative-draft-kv-cache-dtype bf16 \
    --speculative-dspark-block-size 7 --speculative-num-draft-tokens 8
```

Check the server log for `DSpark draft uses its checkpoint-local embedding and LM head.`
Verify the average acceptance length as well as accuracy. A target can reject
most proposals and still return correct answers.

## Adding a dense DSpark draft with an unrotated checkpoint

Implement `DraftQuaRotAdapter` in the NPU backend and register the target
architecture in `_DSPARK_ADAPTERS` in `dspark_quarot.py`.

- In `try_create`, check the target metadata and the draft export contract.
  Return `None` for unrelated exports and reject incomplete matching ones.
  A rotated target alone cannot establish the draft's coordinate system.
- In `prepare_weights`, map checkpoint keys and supply the original embedding
  and LM head. Leave FC unrotated.
- The loader calls `ModelSlimRotation.fold_fc` once per fresh load. It needs
  complete hidden-size input blocks and can operate on TP output rows.
  Test with a non-symmetric rotation and reload the same checkpoint twice.
