# DeepSeek-V4-Flash BF16 on Ascend 950

This is an opt-in path for single-node post-training rollouts on A5.
SGLang generates samples, returns log probabilities and accepts refreshed
weights. An external trainer owns gradients and optimizer steps. The
launcher sets `SGLANG_ENABLE_DSV4_NPU_BF16=1`. The default A5 KV layout stays
packed when the flag is off. The previous name `SGLANG_DSV4_NPU_BF16`
is a deprecated alias. The new name takes precedence.

Run either launcher with `bash` so its kernel settings stay in that process.
For a custom Engine, apply the exports in `launch.sh` before importing
SGLang in a dedicated worker process. Initialization reports incompatible
settings without rewriting the caller's kernel switches. The worker checks
the device, graph mode and attention TP before constructing the layers.

The target loads unquantized BF16 projections and experts. SWA, C4, C128
and the C4 index keys use BF16 rows without quantization scales. Attention
and index selection use tiled PyTorch operations on the selected device.
The router, softmax, compressor state and other stability-sensitive
reductions retain FP32. Token IDs, slots and page tables remain integer.
This path needs validation on A5 hardware before use in production.

## Requirements

- Use an initialized Ascend 950 SGLang environment with the CANN,
  torch-npu and sgl-kernel-npu versions from the
  [NPU Dockerfile](../../../../docker/npu.Dockerfile). Run the commands
  from the root of this checkout, including when using an existing image.
- Supply a local DeepSeek-V4-Flash BF16 safetensors export with its
  tokenizer and config. Expert projections must be separate
  `w1/w2/w3` or `gate_proj/down_proj/up_proj` tensors. Packed FP4/FP8
  checkpoints require a separate export. Changing the config alone
  cannot convert their weights.
- The original `launch.sh` uses TP8, EP1, eager execution, context length 8192,
  chunk size 2048, page size 128 and no radix caching or speculation.
  Allow room for the model, runtime workspaces and KV pools on every
  device. Attention TP must divide both 64 heads and 8 output groups.
  This mode does not support CP, layer splitting, PD or HiCache. The
  launcher selects ND weights so that trainer updates can write in place.

## A5 graph rollout

Use `start_a5_bf16.sh` from this checkout for the single-node TP8,
attention DP8, EP1 configuration. It binds to 127.0.0.1:8001. It keeps
the BF16 pool and attention backend in every mode. Its baseline uses
`--mem-fraction-static 0.92`, `--max-total-tokens 16384`,
`--swa-full-tokens-ratio 0.25`, context length 8192 and 16 concurrent
requests. DP8 divides the 8192-token prefill chunk into 1024 per rank.

| GRAPH_MODE | Decode | Prefill |
| --- | --- | --- |
| `eager` (default) | Eager | Eager |
| `decode` | Full, 1 and 2 requests per rank | Eager |
| `prefill` | Eager | Breakable, 128 tokens per rank |
| `both` | Full, 1 and 2 requests per rank | Breakable, 128 tokens per rank |

Use the phase options explicitly for custom launches. Full prefill and
breakable decode are rejected by this BF16 path. The DSV4 prefill graph
supports one request per rank. Larger or otherwise ineligible batches
can run eager. The graph pool also takes device memory. Validate capacity
and results on your A5 before relying on these settings.

```bash
export MODEL_PATH=/path/to/DeepSeek-V4-Flash-BF16
export PYTHONPATH="$PWD/python${PYTHONPATH:+:$PYTHONPATH}"
D=test/manual/npu/dsv4_bf16
python3 "$D/check_checkpoint.py" "$MODEL_PATH"
python3 "$D/check_ops.py" --device npu --graph
GRAPH_MODE=decode bash "$D/start_a5_bf16.sh"
```

The one-device check captures an NPUGraph of the BF16 writes, C4 indexer
and all three attention cases. It changes lengths, slots and weights
in place, then compares replays with eager outputs. It does not exercise
the fused compressor, HCCL or the complete serving graph.

### Compare whole-model results with eager

Run the following in a clean checkout on the inference node, with no
other client traffic. Stop the previous service first. Test `eager`,
then `decode`, `prefill` and `both` separately with the same export.
Use a fresh server log per run. In the first terminal set `MODEL_PATH`
and run the following with the chosen MODE.

```bash
MODE=eager
D=test/manual/npu/dsv4_bf16
GRAPH_MODE="$MODE" REPLAY=1 bash "$D/start_a5_bf16.sh" 2>&1 | tee "$MODE.log"
```

After the server is ready, set the same MODE and MODEL_PATH in the
second terminal and run from the same directory.

```bash
MODE=eager
D=test/manual/npu/dsv4_bf16
ref=(--reference eager.json)
if [[ "$MODE" == eager ]]; then ref=(--write-reference eager.json); fi
python3 "$D/smoke.py" --base-url http://127.0.0.1:8001 \
    --graph-mode "$MODE" --server-log "$MODE.log" \
    --replay-config "$MODEL_PATH/config.json" --chunked-prefill-size 1024 \
    --timeout 1800 --atol 0.01 "${ref[@]}"
```

The check sends eight distinct prompts together to exercise DP8 and a
2051-token prompt to cross the 512-key C4 selection boundary. The long
response with indexer metadata is over 100 MiB. Expect 17 prompts in
total. The comparison requires identical greedy IDs and ordered C4 and
routed-expert IDs on the metadata requests, and bounds the absolute
output logprob error per token. Routing IDs are compared by SHA-256.
The fixed hash layers do not publish expert IDs. The log check reads
only new scheduler lines and requires graph hits for the selected phases.
Missing hits fail the check even when all numerical results match.
This is phase coverage, not proof that every rank replayed every bucket.

### Refit with graphs enabled

Stop the HTTP server. Start the private Engine with the same profile.

```bash
GRAPH_MODE=both REFIT_TEST=1 bash test/manual/npu/dsv4_bf16/start_a5_bf16.sh \
    2>&1 | tee refit.log
grep -E '(Prefill|Decode) batch.*npu graph: True|PASS BF16 refit' refit.log
```

Check for both graph phases during the update and restore requests.
This exercises the default tensor loader and cache flush with eight
128-token prompts. It keeps the direct update guard. Use `GRAPH_MODE=eager`
on the same script for a baseline with the same memory and DP settings.

## Original TP8 eager launcher

```bash
export MODEL_PATH=/path/to/DeepSeek-V4-Flash-BF16
export PYTHONPATH="$PWD/python${PYTHONPATH:+:$PYTHONPATH}"
python3 test/manual/npu/dsv4_bf16/check_ops.py --device npu
bash test/manual/npu/dsv4_bf16/launch.sh
```

The operator check compares C4 Top-K and all three attention ratios
against a CPU reference. The launcher first checks the config, shard
headers, offsets and shapes of 33,368 required matrices. To run that
check independently, use `python3 test/manual/npu/dsv4_bf16/check_checkpoint.py "$MODEL_PATH"`.
It skips `mtp.*` and does not verify tensor contents or completeness of
auxiliary parameters. Confirm that the worker logs show `dtype=torch.bfloat16`
for `DSV4 BF16 SWA`, `C4`, `C128` and `C4.index_K`. For Flash, the last
dimension should be 512 for KV and 128 for the index. Startup checks
the allocated tensors and requires an empty index scale buffer.

Once the server is ready, run this in another terminal.

```bash
python3 test/manual/npu/dsv4_bf16/smoke.py --chunked-prefill-size 2048
```

Expect `PASS 7 prompts, 8 tokens each`. The test crosses page and
compression boundaries, exercises a chunked prefill and a variable-length
batch, and checks token counts and finite output log probabilities.
The default endpoint is `http://127.0.0.1:30000`. Set `PORT` for the
launcher and `--base-url` for the client if needed.

For an accuracy comparison, save results from a known-good BF16 server
running the same checkpoint and chunk size, then compare on the A5 host.
The comparison requires identical greedy IDs and checks the absolute
log-probability error for each token. The example tolerance is adjustable.

```bash
python3 test/manual/npu/dsv4_bf16/smoke.py --base-url "$REFERENCE_URL" \
  --chunked-prefill-size 2048 --write-reference ref.json
python3 test/manual/npu/dsv4_bf16/smoke.py --chunked-prefill-size 2048 \
  --reference ref.json --atol 0.05
```

## Post-training checks

Stop the previous server before starting another run on the same devices.
To check a weight update, start an isolated Engine with the same launcher.

```bash
REFIT_TEST=1 bash test/manual/npu/dsv4_bf16/launch.sh
```

Use `Engine.update_weights_from_tensor` with its default `load_format=None`
and `flush_cache=True` inside a weight-update session. BF16 rollout rejects
`load_format="direct"` because it skips dtype checks and the refresh of
the per-rank attention sink.

The test independently changes and restores layer 2 WKV, the attention sink
and one routed expert's down projection. It uses the layer 2 hash table
(`tid2eid`) to select an expert for the final prompt token. Each update
must change at least one generated ID or log probability. Each restore
must recover the original greedy IDs and log probabilities (absolute
tolerance 0.01). The private Engine flushes its cache on all six updates.
The on-disk checkpoint stays unchanged.

For replay, start a new server with attention DP equal to TP. This gives
the mainline indexer capturer one attention TP rank per group.

```bash
REPLAY=1 bash test/manual/npu/dsv4_bf16/launch.sh
```

In a second terminal, set `MODEL_PATH` to the same checkpoint and run

```bash
python3 test/manual/npu/dsv4_bf16/smoke.py --chunked-prefill-size 2048 \
  --replay-config "$MODEL_PATH/config.json" --timeout 1800
```

This adds a request that validates the causal C4 index set and the range
and uniqueness of routed expert IDs. Fixed hash layers are excluded from
the expert ID check because mainline HashTopK does not capture them.

## Existing A5 model regression checks

Use a fresh shell with both `SGLANG_ENABLE_DSV4_NPU_BF16` and its old alias unset. Run the existing
weight's normal production command separately on the base commit and on
this branch, using the same device set, graph settings, image and load.
Do not use the BF16 launcher for this comparison. Compare greedy IDs and
log probabilities on fixed prompts. For throughput and latency, run the
same client against each server after warm-up, repeating at least three
times. For example, with the server on port 30000, run

```bash
python3 -m sglang.benchmark.server_traffic --backend sglang \
  --host 127.0.0.1 --port 30000 --dataset-name random \
  --random-input-len 2048 --random-output-len 128 --random-range-ratio 1 \
  --max-concurrency 8 --num-prompts 128 --output-file "${RUN_ID:-trial}.jsonl"
```

Compare output throughput, TTFT, inter-token latency and peak device memory
against baseline variation. Check that the default V4 kernels still use
`mixed_quant_sparse_flash_mla` and `quant_lightning_indexer`.

## CPU checks without a checkpoint

```bash
export PYTHONPATH="$PWD/python${PYTHONPATH:+:$PYTHONPATH}"
python3 -m unittest test/registered/unit/npu/attention/test_dsv4_bf16_{attention,indexer}.py
python3 test/manual/npu/dsv4_bf16/check_ops.py --device cpu
```

These checks exercise the reference math and input validation. They do
not exercise the Ascend compressor, HCCL collectives or full model loading.
