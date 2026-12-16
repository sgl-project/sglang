# MiniMax M3.1 Flash on AMD with AgentX

These are experimental TP4 launch settings for gfx950. They exercise two different parts of the latency and throughput curve. Use four visible GPUs with peer access and a local copy of the complete [native checkpoint](https://huggingface.co/MiniMaxAI/MiniMax-M3.1-Flash/tree/ce7f4df87d2e05262f5775f373dac4772f134041), including its `dspark` directory. Both launches use real draft acceptance by default.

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
    --tensor-parallel-size 4 --mem-fraction-static 0.8
    --reasoning-parser minimax-m3 --tool-call-parser minimax-m3
    --speculative-algorithm DSPARK --speculative-use-block-verification
    --chunked-prefill-size 32768 --cuda-graph-backend-prefill breakable
    --fp8-gemm-backend aiter --enable-metrics --watchdog-timeout 3600
)
```

### One active session

The low-batch path requires the optional `sgl_amd_mono` plugin with MiniMax M3.1 support. The packed head and index scorer require the `amd_kernels` APIs for `bf16_n50016_k6144` and `indexer_nvfp4_d128_p128_top16`. Check that the installed versions provide those modules before enabling them. For a reference run, leave the four optional SGLang settings below unset.

```bash
export SGLANG_MINIMAX_M3_AMD_LM_HEAD=1
export SGLANG_MINIMAX_M3_AMD_FP8_INDEX=1
export SGLANG_ROCM_VERIFY_SPLIT_SOFTMAX=1
export SGLANG_RENDERED_PROMPT_CACHE_TOKENS=1048576
export RAYON_NUM_THREADS=8
python -m sglang.launch_server "${common[@]}" \
    --speculative-dspark-block-size 7 --enable-amd-monokernel \
    --cuda-graph-max-bs-decode 2 --max-running-requests 2 \
    --language-model-only --tokenizer-worker-num 1 --cuda-graph-max-bs-prefill 2048
```

* The packed BF16 head costs about 586 MiB extra per rank. Both the target and draft use it when their shapes and implementations match.
* FP8 query and index-key rounding can change which pages enter attention. The main attention still reads packed NVFP4 KV. Compare answers on long inputs before adopting this mode.
* The split softmax changes reduction order. The small-batch fast paths leave unsupported shapes on standard kernels.
* The rendering cache retains plaintext prompt segments and token IDs across requests within a tokenizer. Its token budget applies per tokenizer and does not bound Python object overhead. Leave the setting at zero for workloads that require prompt isolation or immediate erasure.

### 96 active sessions

Use a fresh process for this configuration. A 240 GB HiCache budget **per TP rank** requires a host with sufficient free RAM and GPU-addressable host memory. Check the server log for the actual device and host token capacities. The test host has 2 TiB of system memory.

```bash
export HSA_USERPTR_FOR_PAGED_MEM=0
python -m sglang.launch_server "${common[@]}" \
    --speculative-dspark-block-size 3 --speculative-draft-kv-cache-dtype fp8_e4m3 \
    --cuda-graph-max-bs-decode 192 --max-running-requests 192 \
    --tokenizer-worker-num 8 --enable-hierarchical-cache \
    --hicache-size 240 --hicache-write-policy write_back
```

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
