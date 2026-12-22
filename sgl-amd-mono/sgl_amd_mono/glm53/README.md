# GLM-5.3 monokernels on gfx950

`sgl_amd_mono/glm53/` runs GLM-5.3's decode and MTP verify steps of up to 16 rows (12 at TP 4) on MI355X (gfx950),
at TP 4 or 8 (and up to 12 target verify rows at TP 2 with A4W4, see [Widths by TP size](#widths-by-tp-size)),
through SGLang's monokernel interface (RFC sgl-project/sglang#43949). Each of the 78 decoder layers is one launch, and the final norm, LM head
and logits all-gather are one more (the tail). The NextN draft's steps run on the same launches. SGLang's forward
runs prefill, extend and the steps wider than the TP size's widths.

With HiCache (`--enable-hierarchical-cache`) the launches read and write SGLang's device DSA pool as without it, and
each launch takes its layer's caches from the pool's getters, which wait for HiCache's load of that layer. The other
KV offloads (LMCache, FlexKV, the decode side's offload) keep SGLang's forward.

## Files

| file | contents |
| --- | --- |
| `__init__.py` | `HF_CONFIG`, the GLM-5.3 config values the kernel builds in |
| `spec.py` | the spec, its refusal reasons, the build, the forward and the check bounds `NUMERICS` |
| `draft.py` | the spec and forward of the NextN (MTP) draft |
| `check.py` | check mode (`SGLANG_AMD_MONO_CHECK=1`): each launch against SGLang's layer on the same input |
| `tables.py` | a step's row tables and the draft's top-k seed |
| `gfx950/kernel.py` | the FlyDSL layer launch and the tail |
| `gfx950/runner.py` | the build key `Glm53Build`, the runtimes and the per-layer ops |
| `gfx950/weights.py` | the tensors a launch reads, from SGLang's loaded modules |
| `gfx950/layout.py`, `config.py`, `tiles.py`, `packing.py` | shapes, scratch layout, CTA schedule and weight packing |

Tests: `test/unit/test_glm53_*.py` (CPU), `test/kernels/test_glm53_kernels.py` with the scripts in
`test/kernels/glm53/` (8 GPUs, random weights; TP 2, 4 and 8), and `test/e2e/test_glm53_server.py` (the server at TP 8
on the checkpoint `GLM_53_MODEL_PATH` names). `test/e2e/glm53_server.py`'s `TP2_ARGS` is the CI's TP 2 server
(`scripts/ci/models.py`, `glm53_mxfp4_tp2`).

## Checkpoints

| module | `zai-org/GLM-5.3` | `amd/GLM-5.3-Quark-MXFP4-AttnFP8` | `amd/GLM-5.2-MXFP4` |
| --- | --- | --- | --- |
| attention and indexer linears | FP8 (128 x 128 blocks) | FP8 (128 x 128 blocks) | bf16, copied once at startup |
| dense MLPs (layers 0 to 2) | FP8 | MXFP4 | bf16, copied once at startup |
| routed and shared experts | FP8 | MXFP4 | MXFP4 |

`Glm53Build.mxfp4` selects the MLP format. FP8 MLPs quantize their activations to FP8 per 128 values. MXFP4 MLPs
quantize them to MXFP4 (one E8M0 scale per 32 values) and run FP4 x FP4 MFMAs; the quantization equals SGLang's
bitwise (AITER `fused_moe` per_1x32 for the experts, Triton `dynamic_mxfp4_quant` for the dense MLPs).

`amd/GLM-5.2-MXFP4` has GLM-5.3's architecture, so the same launches serve it, but its Quark checkpoint keeps only the
routed and shared experts in MXFP4 and every other matrix in bf16. `Glm53Build.native_fp4` runs those experts against
MXFP8 rows on the FP4 MFMA (AITER's A4W4 weights in ATOM's addressing) instead of the MXFP4 rows above, which is why
the two forms cannot share a launch: the kernel asserts `act_fp4` and `atom_experts` apart. The bf16 matrices have no
launch path, so `weights.py` copies each one to 128 x 128 block FP8 at build, about 2.7 GiB a rank, and records it in
`copies` for the startup log. In check mode this makes the launch and SGLang's forward read different weights on the
dense layers and on the draft's entry, so `check.dense` takes SGLang's per-128 FP8 MLP on that copy as its stock side
and `NUMERICS` carries the wider `draft.eh.rel`.

## Widths by TP size

A step of S rows runs at the smallest built width of at least S rows (`spec.TP_WIDTHS`, `tp_widths`); a step wider
than the largest runs SGLang's forward. SGLang routes steps of 1 to 16 rows at every TP size (the spec's
`DeviceLimits` widths are not per TP size), so its startup lines list all of them; the build logs the widths it built
and the routed steps that fall back.

| TP | heads a rank | widths | decode, no MTP | MTP (3 steps, 4 draft tokens) |
| --- | --- | --- | --- | --- |
| 8 | 8 | 2, 4, 8, 12, 16 | concurrency 1 to 16 | 1 to 4 requests (4 to 16 verify rows) |
| 4 | 16 | 2, 4, 8, 12 | concurrency 1 to 12 | 1 to 3 requests (4 to 12 verify rows) |
| 2 | 32 | 4 (A4W4 MTP target: 4, 8, 12) | concurrency 1 to 4 | A4W4: 1 to 3 requests; other layouts: 1 request |

At TP 4 a rank has 16 attention heads, and a 16-row launch's LDS arena outgrows the 160 KiB a workgroup has, so
`spec.TP_WIDTHS` caps TP 4 at 12 rows. Up to 8 rows a launch's arena stays within 128 KiB. GLM-5.2's MXFP4 experts on
MXFP8 rows (the FP4 MFMA, `native_fp4`) launch up to 12 rows at either TP size (`spec.NATIVE_FP4_ROWS`): a wider step
(100K keys) is no faster than SGLang's path.

The NextN draft runs its extends of whole requests on the launches as the target runs its verify steps: an extend of
rows that are not a width runs at the next one, with pad rows, and one past the TP size's cap runs SGLang's forward.
It runs its decode steps of up to 4 rows on the launches; a draft decode step of 5 or more rows runs SGLang's forward.

On the A4W4 `amd/GLM-5.3-Quark-MXFP4-AttnFP8` checkpoint at TP 2,
four configured draft tokens use widths 4, 8, and 12 for one, two, and three
requests. Six configured draft tokens use width 8 (two pad rows) for one request
and width 12 for two. Wider batches use stock target verification; one 12-token
chain is not supported. Ordinary TP 2 decode and GLM-5.2 launches are unchanged.

The wide TP 2 target kernels tile the output projection and the LM head over rows and accumulate expert-down
products directly to stay within 128 KiB of LDS. At TP 2, NextN retains its width-4 launches:
its extends wider than four rows use stock SGLang.

For six draft tokens at up to two concurrent requests, add these flags to the TP 2 recipe:

```text
--enable-amd-monokernel --speculative-algorithm EAGLE
--speculative-num-steps 5 --speculative-eagle-topk 1 --speculative-num-draft-tokens 6
--max-running-requests 2 --cuda-graph-max-bs-decode 2
```

For four draft tokens at up to three concurrent requests, use `--speculative-num-steps 3`,
`--speculative-num-draft-tokens 4`, `--max-running-requests 3`, and
`--cuda-graph-max-bs-decode 3` with the same recipe.

For a TP 2 synthetic index-layer timing at about 8K context, use
`torchrun --nproc-per-node=2 test/kernels/glm53/time_layers.py --kind index --rows 8,12 --mxfp4 --verify-tokens 6`.
The TP 2 MTP servers are `test/e2e/glm53_tp2_mtp_server.py` (`ARGS` for four draft tokens, `ARGS_MTP6` for six),
and `test/e2e/test_glm53_tp2_mtp_server.py`, the `glm53_mxfp4_tp2` CI job's `server-tests`, checks both ranks' routing,
graph replay at each supported batch size and at the first batch above each MTP configuration's limit, decode against
prefill (KL), and each covered layer in check mode.

Long prompts at TP 2 also need two prefill fixes outside this package: one 131072-token chunk (the e2e recipe's
`--chunked-prefill-size`) passes 2^31 elements in two Triton kernels' int32 offsets above 116,508 tokens at 32 heads a
rank. sgl-project/sglang#50870 (merged) fixes the sparse MLA kernels; ROCm/aiter#7952 fixes AITER's
`fused_qk_rope_cat_and_cache_mla`, which faults without it.
