# MiniMax M3.1 Flash on AMD with AgentX

These are experimental TP4 launch settings for gfx950. They exercise two different parts of the latency and throughput curve. Use four visible GPUs with peer access and a local copy of the complete [native checkpoint](https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash/tree/ce7f4df87d2e05262f5775f373dac4772f134041), including its `dspark` directory. Both launches use real draft acceptance by default.

## Launch the selected configurations

[launch_tp4.sh](launch_tp4.sh) starts one server on localhost with the settings selected for full-length validation. The native checkpoint needs a trusted local model directory. Set `PYTHON` to the ROCm interpreter and `PORT` to change the default port of 30000. Use a fresh shell and choose one example per allocation.

* For one session, first [apply the FP8 plugin adapter](#route-the-low-batch-plugin-through-the-fp8-verify-indexer). This configuration uses the packed output projection, FP8 page scoring for verification only, and a tokenizer cache that retains prompt text. Run `bash benchmark/minimax_m31_agentx/launch_tp4.sh 1 "$MODEL"`.
* For 96 sessions, allow for **240 GB per rank** of host cache and a static fraction of 0.89. This configuration splits page scoring across the four ranks, schedules shorter prefills first and runs one decode round between prefill batches. Run `bash benchmark/minimax_m31_agentx/launch_tp4.sh 96 "$MODEL"`.

Both configurations return literal tool markup on requests that declare no tools. Both use real draft acceptance unless you append `--agentx-speed`. That option explicitly enables the synthetic acceptance protocol and is unsuitable for correctness checks. The commands below provide the individual components for controlled comparisons.

## Start a server

Use a fresh shell with an SGLang ROCm build, AITER and the MiniMax tokenizer. Replace `MODEL` with the local snapshot path.

```bash
export MODEL=/path/to/MiniMax-M3.1-Flash
export SGLANG_USE_AITER=1
export SGLANG_MINIMAX_M3_INDEX_TOPK_FREQ=1
export SGLANG_TIMEOUT_KEEP_ALIVE=1800
common=(
    --model-path "$MODEL" --served-model-name MiniMaxAI/MiniMax-M3.1-Flash
    --host 127.0.0.1 --port 30000 --trust-remote-code
    --tensor-parallel-size 4
    --reasoning-parser minimax-m3 --tool-call-parser minimax-m3
    --speculative-algorithm DSPARK --speculative-use-block-verification
    --chunked-prefill-size 32768 --cuda-graph-backend-prefill breakable
    --fp8-gemm-backend aiter --enable-metrics --watchdog-timeout 3600
)
```

### One active session

Use a separate environment with FlyDSL and the MiniMax plugin from [sgl-amd-mono #140](https://github.com/sgl-project/sgl-amd-mono/pull/140). The setup below pins the experimental plugin revision. The packed projection also needs `amd_kernels.gemm.bf16_n50016_k6144`. Verify that the ROCm development library directory containing `libamdhip64.so` is on the linker's search path when the plugin builds its extensions.

```bash
python -m pip install --no-deps \
    'sgl-amd-mono @ git+https://github.com/sgl-project/sgl-amd-mono.git@2a9f8a8bffd154dc6e9e3c37f65cc73849449585'
python -c 'import sgl_amd_mono.minimax_m31, amd_kernels.gemm.bf16_n50016_k6144'
export SGLANG_MINIMAX_M3_AMD_LM_HEAD=1
export SGLANG_ROCM_VERIFY_SPLIT_SOFTMAX=1
export SGLANG_RENDERED_PROMPT_CACHE_TOKENS=1048576
export TORCH_BLAS_PREFER_HIPBLASLT=0
export RAYON_NUM_THREADS=8
python -m sglang.launch_server "${common[@]}" \
    --mem-fraction-static 0.8 --speculative-dspark-block-size 7 --enable-amd-monokernel \
    --cuda-graph-max-bs-decode 2 --max-running-requests 2 \
    --language-model-only --tokenizer-worker-num 1 --cuda-graph-max-bs-prefill 2048
```

Check the startup log for the M3.1 attention front, verify indexer, sparse attention, DSpark draft and sampled Markov block. The SGLang backend keeps linear verify lengths on the device when every active backend supports that. Leave the plugin's experimental GPU length switch unset. For a comparison against standard SGLang, start a fresh process without the optional settings or `--enable-amd-monokernel`.

* The BLAS setting changes PyTorch's preference for matrix multiplies. Check for failed hipBLASLt calls and retries on ragged prompt batches.
* The packed BF16 head costs about 586 MiB extra per rank. Both the target and draft use it when their shapes and implementations match.
* For a separate experiment with the standard SGLang indexer, `SGLANG_MINIMAX_M3_AMD_FP8_INDEX=1` uses `amd_kernels.indexer.indexer_nvfp4_d128_p128_top16`. The plugin handles its own index selection on covered layers. FP8 query and index-key rounding can change which pages enter attention. The main attention still reads packed NVFP4 KV. Compare answers on long inputs before adopting this mode.
* The split softmax changes reduction order. The small-batch fast paths leave unsupported shapes on standard kernels.
* The rendering cache retains plaintext prompt segments and token IDs across requests within a tokenizer. Its token budget applies per tokenizer and does not bound Python object overhead. Leave the setting at zero for workloads that require prompt isolation or immediate erasure.

### 96 active sessions

Use a fresh process for this configuration. A 240 GB HiCache budget **per TP rank** requires a host with sufficient free RAM and GPU-addressable host memory. Check the server log for the actual device and host token capacities. The test host has 2 TiB of system memory. The 0.89 static fraction below leaves little headroom on a busy server. Start at 0.8 if memory is tight. Limiting prefill graph capture to 2,048 tokens releases memory for additional device KV pages.

```bash
export HSA_USERPTR_FOR_PAGED_MEM=0
python -m sglang.launch_server "${common[@]}" \
    --mem-fraction-static 0.89 --cuda-graph-max-bs-prefill 2048 \
    --speculative-dspark-block-size 3 --speculative-draft-kv-cache-dtype fp8_e4m3 \
    --cuda-graph-max-bs-decode 192 --max-running-requests 192 \
    --tokenizer-worker-num 8 --enable-hierarchical-cache \
    --hicache-size 240 --hicache-write-policy write_back
```

### Screen the middle of the throughput curve

The high-concurrency launcher also accepts 64, 72 and 80. Use the same
concurrency in AgentX. Each profile sets both admission and the maximum
decode graph batch size to twice the requested concurrency. Other settings
match the 96-session launch, including the 240 GB per-rank host cache.
Use a text-only dataset for the following example.

```bash
bash benchmark/minimax_m31_agentx/launch_tp4.sh 72 "$MODEL" --language-model-only
```

For a scheduling comparison, set `PREFILL_DECODE_INTERVAL=6` on the
second launch and keep the default of 1 on the first. Track TTFT and long
prefills alongside full-response interactivity. For a separate verifier
comparison, set `SGLANG_ROCM_DSPARK_BATCH_SHARDED_VERIFY=1` and leave
the interval unchanged. Keep native acceptance for correctness. Append
`--agentx-speed` only for the speed protocol described below.

### Measure text-only tokenization

For a text-only AgentX trace, compare the 96-session launch above with the following variant. The one-session launch already sets `--language-model-only`.

```bash
bash benchmark/minimax_m31_agentx/launch_tp4.sh 96 "$MODEL" --language-model-only
```

This skips the multimodal processor, which otherwise disables parallel encoding. The text-only variant sets `RAYON_NUM_THREADS=8` for each of the eight tokenizer workers. Reserve enough CPU cores and check the logs for a serial fallback. The 96-session launch leaves the rendered-prompt cache disabled in both modes. Keep the original launch for inputs that contain images, video or audio.

For the native fast tokenizer, SGLang can split long turns at word boundaries after accounting for raw added tokens. This path requires the exact NFC, o200k split and ByteLevel BPE settings. Normalized added tokens disable these word cuts. To compare with one Hugging Face encode per prompt, set `SGLANG_PARALLEL_PROMPT_ENCODE=0` before starting the server. That also bypasses the rendered-prompt cache.

Check for exact input ID agreement on the same rendered messages. Measure CPU encoding separately from server TTFT and track the p99 gap between streaming responses under load. A shorter tokenizer call alone cannot establish a change in model throughput.

### Reduce decode padding at 96 sessions

For a separate experiment, run the 96-session profile with extra graph sizes for both target verification and draft proposals.

```bash
bash benchmark/minimax_m31_agentx/launch_tp4.sh 96 "$MODEL" --extra-decode-graphs
```

A batch uses the smallest captured size that fits. For example, 73 requests normally replay a graph for 80. This variant selects 76. It retains all 43 default sizes through 192 and adds 17, 19, 21, 23, 36, 68, 76, 84, 92, 100 and 108. At 64, 72 and 80 sessions the extra graph list stops at twice the requested concurrency. The one-session profile already captures both possible batch sizes.

At 96 sessions check that both graph capture logs show 54 sizes and that memory use leaves room for prefill and KV. Compare with the original 96-session launch using the same tokenization mode and cache settings. Report padded rows, peak memory, capture time, and the full AgentX metrics. Extra shapes can increase initialization cost and memory use. Fewer padded rows do not guarantee faster kernels.

## Compare prefill graph sizes at a fixed prefix length

Use a fresh TP4 server with room for 64 distinct 98,304-token prefixes. For this test use the `common` array above, leave HiCache off, and vary `CAP`. The following reproduces the standard verifier comparison. Speed measurements use the InferenceX acceptance controls below. Remove those three controls before checking answers.

```bash
CAP=4096
export SGLANG_MINIMAX_M3_INDEXER_CP=1 TORCH_BLAS_PREFER_HIPBLASLT=0 RAYON_NUM_THREADS=8
export SGLANG_SIMULATE_ACC_LEN=2.88 SGLANG_SIMULATE_ACC_METHOD=match-expected
export SGLANG_SIMULATE_ACC_TOKEN_MODE=real-draft-token
unset SGLANG_ROCM_DSPARK_BATCH_SHARDED_VERIFY SGLANG_ROCM_VERIFY_SPLIT_SOFTMAX
python -m sglang.launch_server "${common[@]}" \
    --mem-fraction-static 0.89 --cuda-graph-max-bs-prefill "$CAP" \
    --speculative-dspark-block-size 3 --speculative-draft-kv-cache-dtype fp8_e4m3 \
    --cuda-graph-max-bs-decode 192 --max-running-requests 192 \
    --language-model-only --tokenizer-worker-num 8 \
    --schedule-policy shortest-prefill-first --prefill-decode-interval 1 \
    --cuda-graph-bs-decode {1..8} {10..16..2} {17..24} {26..32..2} {36..112..4} {120..192..8}
```

In another shell, run the [prefix sweep](prefix_sweep.py) once per server. It uses synthetic token IDs, logs timings as JSON lines and stops on a partial prefix hit or incomplete response.

```bash
python benchmark/minimax_m31_agentx/prefix_sweep.py --port 30000 > sweep.jsonl
```

Discard trial zero for each measurement. For prefill, group `ttft_ms` by the number of new tokens (`extra`). For decode, group `mid_itl_ms` by active requests (`rows`). The client times the middle half of each 384-token completion using cumulative token counts, then takes the median across streams.

In one paired MI355X screen with separate TP4 groups on a shared host, raising the cap from 2,048 to 8,192 increased graph memory from 6.60 to 11.02 GB per GPU. The larger graphs helped most just above the original cutoff. The table shows five-trial median TTFTs in milliseconds at selected lengths.

| New tokens | Cap 2,048 | Cap 8,192 |
| ---: | ---: | ---: |
| 2,112 | 120.54 | 84.45 |
| 2,634 | 120.48 | 94.17 |
| 3,182 | 119.19 | 104.41 |
| 3,930 | 119.94 | 115.05 |
| 4,490 | 124.07 | 125.76 |
| 5,206 | 136.93 | 124.15 |
| 7,928 | 155.08 | 159.33 |

Try 4,096 as an intermediate setting when memory is tight. Confirm the result with the mixed AgentX trace.

## Split sampled verification across TP4 ranks

For MiniMax M3.1 Flash on ROCm, enable this experiment on each rank with the same environment. The launcher already enables the required split softmax.

```bash
SGLANG_ROCM_DSPARK_BATCH_SHARDED_VERIFY=1 \
  bash benchmark/minimax_m31_agentx/launch_tp4.sh 96 "$MODEL"
```

Each rank exchanges its BF16 draft logits for the complete vocabulary of a subset of requests. It runs block verification for those requests and gathers accepted lengths and bonus tokens in batch order. All ranks advance the original two random draws and use rank zero's draws. The target logits still arrive on every rank.

The fast path covers unseeded top-p batches with no other filtering or logit edits, four equal vocabulary shards, and a fixed block size. It starts at 32 requests for three drafts or 16 requests for seven drafts. Other batches use the original verifier. Look for `DSpark sampled block verification split by request` in the server log. A greedy accuracy run alone does not exercise this path.

To compare against the original verifier on four allocated GPUs, run the probe from an environment with this branch installed.

```bash
python -m torch.distributed.run --standalone --nproc-per-node=4 \
  benchmark/minimax_m31_agentx/verify_tp4.py
```

The probe checks exact decisions, trim lengths and RNG advancement across three seeds per shape, then reports median GPU time using the slowest rank. Uneven batches exercise the padded exchange. Run the end-to-end comparison separately with identical served weights, cache policy and sampling parameters.

To measure rank-local graph replay, append `--local-graph` to the probe. This checks every batch from 32 through 64 requests against the original, including the serial fallback outside the capture range, and times the sharded path with and without graph replay. The benchmark includes input copies, both full-batch random draws and all three TP exchanges.

For the serving experiment set `SGLANG_ROCM_DSPARK_LOCAL_VERIFY_GRAPH=1` with batch sharding and split softmax enabled. On gfx950 the static TP4 three-draft path captures six graphs for 32–64 requests, sharing a scratch pool. Each graph preserves the original draft-softmax reduction order for its batch sizes. Look for `Captured 6 TP4 DSpark local verification graphs` at startup and `Replaying TP4 DSpark local verification graph` during sampled decode. Other layouts and nested captures use the existing path. Record reserved memory, graph dispatch, exact acceptance and paired end-to-end timings.

For a separate comparison, add `--overlap` to the probe command. It checks both sharded variants against the original and times the serial and concurrent variants in alternating order. Each measurement includes the wait for the slower of the two streams. The report includes six rounds per shape.

To test the same change in a server, keep batch sharding and split softmax on and set `SGLANG_ROCM_DSPARK_OVERLAP_VERIFY=1` on every rank. For 127–192 requests at three drafts, eager verification prepares the owned target rows on a second stream during the draft exchange and normalization. Graph capture keeps the serial path. Confirm `DSpark TP4 target top-p overlaps draft exchange and softmax` appears in the log. Compare the GPU timelines for the local target and draft probabilities, then check the paired AgentX latencies and memory usage before adopting it.

On four MI355X GPUs, the probe at `dadaee52` gave the following median times for the verifier alone. All 11 tested shapes matched the original decisions and RNG advancement on all three seeds. The speedup depends on how much time a real request spends in the verifier.

| Requests | Draft tokens | Replicated, ms | Split, ms | Time saved |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 3 | 0.8026 | 0.6571 | 18% |
| 33 | 3 | 0.8359 | 0.6731 | 19% |
| 64 | 3 | 1.4847 | 0.6612 | 55% |
| 96 | 3 | 2.2859 | 0.7287 | 68% |
| 192 | 3 | 4.5697 | 1.2817 | 72% |
| 16 | 7 | 0.8567 | 0.6490 | 24% |
| 64 | 7 | 3.2792 | 0.9556 | 71% |

With three drafts, an earlier sweep lost time at 16 and 17 requests and broke even near 24. Keep the minimum at 32 unless a new sweep demonstrates a benefit below it. A log line containing `DSpark sampled block verification split by request` confirms dispatch. For greedy and seeded requests, check the original path instead.

## Screen one change at a time

Change one variable in the server process before launch. Restart between arms, warm the same shapes and check the profile for the expected kernel. Both launch examples above leave these experiments off.

| Variable | Where to try it | What to check |
|---|---|---|
| `SGLANG_SMALLM_FP8_GEMM=1` | TP4 rowwise FP8 projections using AITER. Start with the standard attention front. | Look for `smallm_fp8_gemm` at 8 verify rows. The [shape table](https://github.com/sgl-project/sglang/pull/54983) covers selected row counts only. The plugin can fuse the entire projection, bypassing this call. |
| `SGLANG_MINIMAX_M3_AMD_FP8_PREFILL_INDEX=1` | Long prompt chunks on gfx950 with a packed NVFP4 index cache and one index head per rank. Requires the `prefill_top16` entry in `amd_kernels.indexer.indexer_nvfp4_d128_p128_top16`. | Check for `nvfp4_fp8mfma_index_score_prefill` in an extend trace. This rounds queries and keys to E4M3 for ranking and can change selected pages. Test long-context retrieval separately from short-answer accuracy. |
| `SGLANG_MINIMAX_M3_INDEXER_CP=1` | Many long sessions with the native TP4 verify backend and static DSpark verification. Leave the plugin and FP8 verify scoring off. | Check the startup log for the query gather and IPC candidate exchange. Check the profile at the active request count. Measure short contexts separately because communication can cost more than the saved scoring work. |

The prefill and verify FP8 options are independent. The prefill path requires a key length bound above 4,096 and at most 1,048,576, with at most 32,768 new rows in a chunk. For either option, verify the actual selected path at the graph capture sizes used in production.

### Route the low-batch plugin through the FP8 verify indexer

The one-session plugin normally scores its own pages on most layers. To try `SGLANG_MINIMAX_M3_AMD_FP8_INDEX=1` on those layers as well, apply [the optional adapter](mono-fp8.patch) to a fresh copy of [sgl-amd-mono](https://github.com/sgl-project/sgl-amd-mono/tree/2a9f8a8bffd154dc6e9e3c37f65cc73849449585). The patch modifies that Apache-2.0 plugin and its GPU test. It depends on the SGLang backend in this branch. Run the following from the SGLang repository root in the same environment as the one-session server.

```bash
adapter="$PWD/benchmark/minimax_m31_agentx/mono-fp8.patch"
plugin=$(mktemp -d)/sgl-amd-mono
git clone https://github.com/sgl-project/sgl-amd-mono.git "$plugin"
git -C "$plugin" fetch origin refs/pull/140/head
git -C "$plugin" checkout --detach 2a9f8a8bffd154dc6e9e3c37f65cc73849449585
git -C "$plugin" apply --check "$adapter"
git -C "$plugin" apply "$adapter"
export PYTHONPATH="$plugin${PYTHONPATH:+:$PYTHONPATH}"
python -m pytest -q "$plugin/test/kernels/test_minimax_m31_attention.py" -k front_matches_sglang
export SGLANG_MINIMAX_M3_AMD_FP8_INDEX=1
```

Start the one-session server in this shell. At 8 and 16 verify rows the plugin can now write the rotated index query directly in E4M3. Check for `minimax_m31_front_s8_e4m3` or `minimax_m31_front_s16_e4m3` in a GPU trace. The usual BF16 query and plugin indexer are still used when the backend has no FP8 verify indexer. Leave prefill scoring unchanged in the first comparison.

The GPU test checks the packed query against an explicit cast and replays a captured graph. This verifies the conversion only. Page selection can change when using the FP8 scores. Repeat retrieval and accuracy checks with real draft acceptance before evaluating speed.

## Measure scheduling under bursty load

The 96-session test can admit a burst of short prompts alongside a very long cache miss. Inspect time to first token for later arrivals and the longest gap between messages for requests already streaming. A single average across both groups can hide a long pause.

For a high-concurrency comparison, add the following to the environment **before** launching the 96-session server. Keep the optional monokernel and FP8 page scoring disabled for this test. The last setting changes the handling of requests without a tool schema, as described below. Use it only with clients that want literal text in that case.

```bash
export TORCH_BLAS_PREFER_HIPBLASLT=0
export SGLANG_ROCM_VERIFY_SPLIT_SOFTMAX=1
export SGLANG_MINIMAX_M3_TEXT_WITHOUT_TOOLS=1
export SGLANG_MINIMAX_M3_INDEXER_CP=1
```

Test the scheduling flags independently and together, restarting the server between arms.

| Server options in addition to the base launch | Effect |
|---|---|
| None | First come, first served |
| `--prefill-decode-interval 1` | Allow a decode round between prefill batches when requests are decoding |
| `--schedule-policy shortest-prefill-first` | Reserve space for smaller pending prefills as a long prompt resumes |
| Both | Test the effect on queueing and stream gaps together |

The [burst client](schedule_burst.py) uses SGLang's native streaming endpoint on a dedicated local test server. It sends 48 prompts of 2,048 tokens, one of 589,824 tokens 330 ms later, then 12 more short prompts at 2 seconds. Each generates 128 tokens. The prompts use seeded token IDs and bypass tokenization. Use the speed settings below for performance tests. The probe does not check answer quality.

```bash
python benchmark/minimax_m31_agentx/schedule_burst.py --port 30000 --trials 3 --flush-cache
```

`--flush-cache` clears the server cache before each trial. Without this flag the client varies the seed between trials. Discard warmup trial zero. Compare the per-group p90 first-token time, p90 maximum inter-message gap and p90 elapsed time in seconds. The long group contains one observation per trial. Check for delayed long prompts and validate the chosen policy separately with AgentX.

On MI355X with shortest-prefill-first and 32,768-token chunks, six decode rounds gave the following ranges over two measured trials. Keeping the rounds active for small batches protected the late arrivals. A threshold of 24 allowed consecutive chunks once earlier requests finished.

| Decode rounds | Minimum batch | Early p90 elapsed, s | Late p90 max gap, s | Long TTFT, s |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0 | 14.41–14.46 | 0.80 | 13.41 |
| 6 | 24 | 6.24–6.35 | 8.04–8.53 | 14.15–14.53 |
| 6 | 0 | 6.36–6.39 | 0.56 | 14.36–14.39 |

Use `--prefill-decode-interval 6` with the default minimum batch of zero to test the last row. Compare TTFT tails as well as streaming gaps. The extra rounds can delay the start of a new prompt.

## Stream text when no tools are declared

MiniMax M3 normally parses tool calls even when a request declares no tools. For a text-only client, set `SGLANG_MINIMAX_M3_TEXT_WITHOUT_TOOLS=1` before starting the server. This sends tool markup as literal content on those requests. In particular, an unclosed call can no longer hold back the rest of the stream. A request with tools at the top level or in a supported message still uses its configured tool policy. Reasoning parsing is independent. Leave the option unset when the client expects calls without a schema.

Keep this setting consistent across comparisons. Check the interval from the last recognized content to stream close. In addition to AgentX request latency, measure wall time from `request_start_ns` through `request_end_ns` on each successful profiling record. A response containing only a reasoning delimiter can legitimately have no visible text.

## Measure and validate

The [InferenceX reference recipes](https://github.com/SemiAnalysisAI/InferenceX/tree/ab357f7daa6ff2739ab24947caf2252125295584/inferencex-e2e/benchmarks/single_node/srt-slurm-recipes/minimaxm31flash/vllm/mi355x-fp4) use the [AMD Quark export](https://huggingface.co/amd/MiniMax-M3.1-Flash-Quark-MXFP4/tree/f5eedd7748646371ac11d123f2aae0abd92be63c). Record the weight revision, server flags, library builds and hardware for each run. A native versus Quark comparison includes differences in weights and quantization.

For the InferenceX speed protocol only, set the following **before** launching the server. Use 4.04 at draft length 7 or 2.88 at draft length 3, matching the pinned acceptance distribution. Leave all three variables unset for correctness tests.

```bash
export SGLANG_SIMULATE_ACC_LEN=4.04
export SGLANG_SIMULATE_ACC_METHOD=match-expected
export SGLANG_SIMULATE_ACC_TOKEN_MODE=real-draft-token
```

In a client shell with AgentX and the same `MODEL` path, set `C` to 1 or 96. A 900-second replay is useful for screening. Run the full 3,600 seconds on both engines with the same trace revision, seed and client, in alternating order. Keep raw artifacts in a private directory because they contain prompts and outputs.

```bash
C=1
umask 077
out=$(mktemp -d ./agentx.XXXXXX)
agentx profile --url http://127.0.0.1:30000 --endpoint /v1/chat/completions \
    --model MiniMaxAI/MiniMax-M3.1-Flash --tokenizer "$MODEL" --tokenizer-trust-remote-code \
    --public-dataset semianalysis_cc_traces_weka_062126 --random-seed 42 \
    --concurrency "$C" --benchmark-duration 3600 --export-level raw \
    --output-artifact-dir "$out" --server-metrics http://127.0.0.1:30000/metrics
```

Use the InferenceX AgentX result processor. Report input plus output and output-only tokens/s per serving GPU, reciprocal p90 full-response and streaming inter-token latencies in seconds, p90/p95/p99 TTFT and end-to-end latency, failed request counts, observed acceptance, and actual versus theoretical prefix reuse. Investigate empty streams, kernel retries, graph misses, and compilation during measurement before treating a change as a win.

For accuracy, repeat a temperature-zero baseline, then compare the same prompts with the candidate. Include short answers, tool-call formatting, and retrieval from several depths in contexts exceeding 128k tokens. Verify that the proposed configuration runs its intended kernels at the tested batch sizes.
