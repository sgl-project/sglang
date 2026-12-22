# Qwen4-35B-A3B monokernel on gfx950

This package runs Qwen4-35B-A3B's EAGLE target verify steps on Qwen3.8-Flash-Next's
persistent kernel (`sgl_amd_mono/qwen38_flash_next/`), built at this checkpoint's
geometry and on its BF16 weights. The kernel's stages are the ones
[Flash-Next's README](../qwen38_flash_next/README.md) describes; this document gives
what differs. The SGLang interface is the one of RFC sgl-project/sglang#43949.

## Scope

| | target verify (`spec.py`) |
| --- | --- |
| model class | `Qwen4ExpForConditionalGeneration`, selected by `sgl_amd_mono/qwen4_exp/spec.py` |
| SGLang step | EAGLE `TARGET_VERIFY`: topk 1, 3 draft steps, 4 draft tokens |
| rows | R <= 6 requests x L = 4 tokens (<= 24 rows) |
| launches per step | 11 |
| other steps | SGLang's forward, verify steps of 7 and 8 requests included (SGLang's forward is as fast there) |
| MTP draft | SGLang's forward: the architecture's draft spec is Flash-Next's, which requires Flash-Next's shape |

GPU: gfx950 (MI355X), TP 1 only: the BF16 checkpoint (`Qwen/Qwen4-35B-A3B-1118`) is
105 GB of weights on one GPU, so a step has no all-reduce. Context: the launches' index
selection covers 294,912 tokens (`MAX_CTX`), so a server caps `--context-length` below
the checkpoint's 1M.

## Geometry

40 layers (3 Gated DeltaNet + 1 QSA, repeated), hidden size 2048, 16 query / 2 KV
heads of 256, 32 GDN value heads, 256 experts top-8 with a shared expert, 4
hyper-connection branches. `runner.launch_plans` splits them into 11 launches: layer 0
behind the prelude (the token embedding and the PLE n-gram history), layers 1-3 behind
the PLE block, then 9 launches of 3 GDN + 1 QSA layers, the last followed by the
model-level hyper-connection mixer. SGLang's logits processor closes the step.

## Weights

The kernels read SGLang's experts in place, in AITER's (16, 16) shuffle of the BF16
FusedMoE params. Every other weight they GEMM (the projections, the hyper-connection
mixers and the router with the shared expert's gate) is packed once at build into the
MFMA tiles, and each copy is logged at startup.

## Files

| file | contents |
| --- | --- |
| `__init__.py` | the checkpoint's config the forward is built for (`HF_CONFIG`, `INDEXER_CONFIG`, `MAX_CTX`) |
| `spec.py` | the `MonoSpec`, its refusal reasons and its forward (`_Built.forward`) |
| `check.py` | check mode (`SGLANG_AMD_MONO_CHECK=1`): the weights of three layers against the checkpoint, then each eager routed step against SGLang's forward |
| `gfx950/config.py` | the model geometry and the build key of one launch |
| `gfx950/layout.py` | compile-time geometry, pointer-table slots and the scratch layout |
| `gfx950/kernel.py` | the FlyDSL kernel of one launch |
| `gfx950/device.py` | the guarded wait of a one-GPU launch |
| `gfx950/weights.py` | the layer views of SGLang's params and what the kernel assumes of them |
| `gfx950/packing.py` | the BF16 tile packing and the pointer-table rows |
| `gfx950/runner.py` | the buffers, pointer tables and launch sequence |

## Serving

The recipe is `test/e2e/qwen4_35b_a3b_mtp_server.py` (`QWEN4_35B_A3B_MODEL_PATH` set):

```bash
SGLANG_USE_AITER=1 SGLANG_USE_AITER_UNIFIED_ATTN=1 AITER_FLYDSL_FORCE=1 \
SGLANG_MAMBA_SSM_DTYPE=bfloat16 \
python -m sglang.launch_server \
  --model-path $QWEN4_35B_A3B_MODEL_PATH \
  --tp 1 \
  --attention-backend aiter \
  --context-length 262144 \
  --speculative-algorithm EAGLE \
  --speculative-num-steps 3 \
  --speculative-eagle-topk 1 \
  --speculative-num-draft-tokens 4 \
  --cuda-graph-config '{"decode":{"backend":"full","max_bs":8,"bs":[1,2,3,4,5,6,7,8]}}' \
  --enable-amd-monokernel
```

## Tests

```bash
pytest test/unit -k qwen4_35b_a3b      # CPU: the spec, the layout and the layer views
pytest test/kernels -k qwen4_35b_a3b   # 1 x MI355X, no model needed: the 11 launches on random BF16 weights
```
