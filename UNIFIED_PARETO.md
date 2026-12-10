# VR200 GLM-5.2 Full-FP8 Unified SGLang Branch (`unified/vr200-fp8-full-pareto`)

Single unified SGLang branch covering the entire **NVIDIA Vera Rubin (VR200 / SM107) GLM-5.2-NVFP4 Full-FP8 KV** Pareto frontier (`X = 208.9–1094.4 tok/s/user`), spanning:
- **High-throughput disagg (`DEP16` / `DEP32`)**: `7P/6P/5P/3P/2P/1P + DEP16` and `4P + DEP32` with Triton FP8 pagewise L2, NVLink L3 v2, Firefly SM107 Prefill MoE, Wave 2A/3A decode overlays, and `#54949` 4-tier `shortest-prefill-first` + `PPScheduleClock` PP4 relay.
- **Mid-latency disagg (`6×TP4 v7`)**: `1P + 6×TP4` with `#46210` `MEGAKERNEL_API_VERSION=2` runtime glue + companion `sgl_nvidia_mega` `v7` SM107 plugin.
- **Low-latency disagg (`3/4×TP8 c721s-rt`)**: `1P + 3/4×TP8` (`cap1–cap4`, `X = 441–800`) on `t98-topk1-sink` (`DraftTopk1Sink`, `SGLANG_TOPK_V2_SB_FLOOR`, chain top-p sampling, multimem AG).
- **Ultra-low-latency agg (`TP16 c=1`)**: `X = 1094.37 tok/s/user` (`IBPL a1a0e2a7`).

All topology-specific optimizations are gated cleanly behind explicit environment variables or CLI flags and remain **default-off**, preserving existing behavior on unmodified launch configs. Zero proprietary external top-k bridge files are included in this branch.

---

## 1. Full-FP8 VR200 Pareto Frontier (14 Points, `X = 209–1094 tok/s/user`)

Model: `GLM-5.2-NVFP4` · KV cache: `100% FP8_E4M3` (`--kv-cache-dtype fp8_e4m3`, `--hicache-host-kv-dtype auto`, zero NVFP4 KV) · Draft model: SA-compliant BF16 (`MXFP8=0`) · TCO normalization: `$3.61 / GPU-hr`.

| # | Topology & Recipe | GPUs | Conc | `X` (`p10` tok/s/u) | `Y` (tok/s/GPU) | `perf/$` (`M tok/$`) | TTFT `p50 / p90` | Validation / Ref |
|---:|---|---:|---:|---:|---:|---:|---:|---|
| 1 | `7P(PP4) + DEP16` W4A NVLink L3 v2 (`LRU+ttl570`, `K5 cap18`) | 44 | 1248 | **208.87** | **160,288** | **159.84 M** | `2.01s / 14.15s` | 1h 0-err (`hecate:1506434`) |
| 2 | `6P(PP4) + DEP16` W4A NVLink L3 v2 (`w4fast`, `K5 cap18`) | 40 | 1120 | **210.25** | **158,512** | **158.07 M** | `1.92s / 16.29s` | 1h 0-err (`rhea:246173`) |
| 3 | `5P(PP4) + DEP16` W3A (`e9 K5 cap15`, `K2 kvstore`, `DROP_WIDE_PT`) | 36 | 896 | **220.07** | **148,703** | **148.29 M** | `1.72s / 9.33s` | 1h 0-err (`rhea:241676`) |
| 4 | `3P(PP4) + DEP16` FA-next (`K5 cap7`, NVLink L3) | 28 | 576 | **232.92** | **117,258** | **116.93 M** | `2.41s / 13.54s` | 1h 0-err (`rhea:198723`) |
| 5 | `2P(PP4) + DEP16` W3A (`e9 K7 cap5`, `K2 kvstore`, `DROP_WIDE_PT`) | 24 | 384 | **258.60** | **100,724** | **100.44 M** | `1.72s / 5.05s` | 1h 0-err (`rhea:232077`) |
| 6 | `2P(PP4) + DEP16` W2A (`e9 K7 cap4`, DPC/LB/GC overlays) | 24 | 320 | **262.78** | **86,463** | **86.22 M** | `1.34s / 4.26s` | 1h 0-err (`rhea:224281`) |
| 7 | `2P(PP4) + DEP16` W2A (`e9 K7 cap3`, DPC/LB/GC overlays) | 24 | 288 | **274.58** | **75,720** | **75.51 M** | `2.30s / 8.09s` | 1h 0-err (`rhea:224283`) |
| 8 | `1P(PP4) + DEP16` W2A (`e9 K7 cap2`, DPC/LB/GC overlays) | 20 | 192 | **304.67** | **61,898** | **61.73 M** | `1.51s / 6.65s` | 1h 0-err (`rhea:224282`) |
| 9 | `1P(PP4) + 6×TP4 v7` (`5/1/6 cap4`, SM107 `v7` plugin) | 28 | 180 | **338.71** | **39,501** | **39.39 M** | `3.20s / 9.53s` | 1h 0-err (`rhea:228224`) |
| 10 | `1P(PP4) + 6×TP4 v7` (`5/1/6 cap3`, SM107 `v7` plugin) | 28 | 135 | **377.86** | **29,953** | **29.87 M** | `1.80s / 8.46s` | 1h 0-err (`rhea:241678`) |
| 11 | `1P(PP4) + 4×TP8 c721s-rt` (`cap4`, `t98-topk1-sink`) | 36 | 170 | **441.28** | **27,064** | **26.99 M** | `6.22s / 15.13s` | 1h 0-err (`rhea:197492` / `224455`) |
| 12 | `1P(PP4) + 3×TP8 c721s-rt` (`K3 cap3`, `t98` + `SB_FLOOR=4096`) | 28 | 96 | **500.75** | **21,105** | **21.05 M** | `6.22s / 14.31s` | 1h 0-err (`rhea:224454`) |
| 13 | `1P(PP4) + 3×TP8 c721s-rt` (`K3 cap2`, `t98` + `SB_FLOOR=4096`) | 28 | 70 | **623.85** | **17,364** | **17.32 M** | `4.49s / 12.84s` | 1h 0-err (`rhea:224456`) |
| 14 | `TP16 AGG c=1` (`shuw`, `sgl-nvidia-mega#19` SM107) | 16 | 1 | **1094.37** | **2,764** | **2.76 M** | `0.28s / 0.64s` | IBPL `a1a0e2a7` *(291s short run; see §5)* |

**Next-wave recipes supported natively by this unified branch:**
- **Wave 4D/4E (`4P+DEP16`, `4P+DEP32`, `6P+DEP16`)**: Firefly SM107 Prefill MoE (`SGLANG_PREFILL_FIREFLY_SM107=1`) + NVLink L3 v2 (`msgpack`, `--compact-keys`, `--touch-prefix --touch-gate evict`, 8 copy streams) + Wave 2A/3A decode overlays.
- **Wave 5A/5C (`6P/7P+DEP16`, `1P+3×TP8 cap1 c45`)**: `#54949` 4-tier `--schedule-policy shortest-prefill-first` with `PPScheduleClock` PP4 relay (`--shortest-prefill-small-bypass-tokens 12288 --shortest-prefill-age-cap-s 10.0 --shortest-prefill-hard-age-cap-s 20.0`).

---

## 2. Feature-Flag & Recipe Matrix by Topology

| Feature / Subsystem | Gate (Env Var or CLI Flag) | Default | `DEP16` / `DEP32` (W2–W5) | `6×TP4 v7` (W3B) | `3/4×TP8 c721s` (W2C/W5C) | `TP16 AGG c=1` |
|---|---|---:|:---:|:---:|:---:|:---:|
| **Triton FP8 pagewise L2 MLA pool** | `--kv-cache-dtype fp8_e4m3 --hicache-host-kv-dtype auto` | Auto on FP8 MLA | P | P | P | — |
| **PP4 Prefill overlap & piggyback** | `SGLANG_PP_PD_LOCAL_RESULT=1`, `SGLANG_PP_PREFILL_RELAY_BEFORE_D2H=1`, `SGLANG_PREFETCH_PP0_MISS_SHORTCUT=1`, `SGLANG_PREFETCH_VERDICT_RELAY=1` | `0` | P | P | P | — |
| **ZMQ replay-buffer drop** | Automatic when `replay_endpoint is None` (`kv_events.py`) | Enabled | P | P | P | — |
| **NVLink L3 v2 (`nixl_dram_l3.py`)** | `--rpc-codec auto --compact-keys --touch-prefix --touch-gate evict` + 8-stream VMM client | v1 compat | L3 + P | L3 + P | L3 + P | — |
| **Firefly SM107 Prefill MoE** | `SGLANG_PREFILL_FIREFLY_SM107=1`, `SGLANG_PREFILL_FIREFLY_FUSED_FINALIZE=1`, `SGLANG_PREFILL_FIREFLY_LOCALIZE=none` *(bundled `_firefly_vendor/firefly/` fallback when `SGLANG_FIREFLY_PATH` unset)* | `0` | P (W4D/4E/5A) | Optional P | Optional P | — |
| **#54949 4-tier SPF + PP4 Clock** | `--schedule-policy shortest-prefill-first --shortest-prefill-small-bypass-tokens 12288 --shortest-prefill-age-cap-s 10.0 --shortest-prefill-hard-age-cap-s 20.0` | `fcfs` | P (W5A) | Optional P | Optional P | — |
| **DPC total-request LB** | `SGLANG_DPC_LB_METRIC=total_requests` | `running_reqs` | D | — | — | — |
| **Late-binding dominant LB** | `--disaggregation-decode-late-binding`, `SGLANG_D_LATEBIND_DOMINANT=1` | `0` | D | — | — | — |
| **K3 non-blocking prealloc admit** | `SGLANG_EP32_K3_PDDEC_OVERLAP=1` | `0` | D | — | — | — |
| **Decode scheduler `p7b` GC policy** | `SGLANG_DECODE_SCHED_GC_POLICY=p7b` (`SGLANG_DECODE_SCHED_GC_RSS_GIB`, `_CHECK_SECS`) | off | D | Optional D | Optional D | — |
| **Drop wide page-table EAGLE** | `SGLANG_EP32_DROP_WIDE_PT_EAGLE=1` | `0` | D | — | — | — |
| **K2 fused FP8 MLA KV store** | `SGLANG_DEP16_K2_KVSTORE_FUSE=1` | `0` | D | — | — | — |
| **SM107 MegaMoE FC1 k-block wait / early PDL** | `SGLANG_OPT_FLASHINFER_MEGAMOE_SM107_FC1_KBLOCK_WAIT=1`, `_ACQUIRE_V8=1`, `SGLANG_OPT_FLASHINFER_MEGAMOE_EPILOGUE_EARLY_PDL=1` | `0` | D | — | — | — |
| **Verify Q-prep side stream** | `SGLANG_DSA_VERIFY_QPREP_SIDE_STREAM=1` | `0` | D | — | — | — |
| **NV Megakernel API v2 + T98 Top-1 Sink** | `--enable-nvidia-megakernel`, `SGLANG_SPEC_DRAFT_INPUT_NO_COPY=1`, `SGLANG_TOPK_V2_SB_FLOOR=4096`, `SGLANG_OPT_SPEC_CHAIN_TOPP_SAMPLING=1` | `0` | — | D (`v7`) | D (`c721s-rt`) | AGG (`pr19`) |

---

## 3. Shared-File Conflict Resolution Summary

Every overlapping file across `t98-topk1-sink`, FA-next Prefill (`p-fp8-nvl3`), FA-next Decode (`d-fp8-w3a-v1`), Wave 2A/3A, Wave 4, and Wave 5 was resolved without dropping any topology path:

| Shared File | Resolution & Feature Gate |
|---|---|
| `srt/environ.py` | Union of `t98-topk1-sink` + FA-next P + FA-next D env vars; deduplicated `SGLANG_DSA_P_RECORDS`; omitted external top-k flag. |
| `srt/layers/attention/dsa_backend.py` | Keeps both P NVFP4 scratch (`is_float4_e2m1fn_x2`, `_p_records_fused_q_write`) and D TRT-row/D576 (`d_nvfp4_trtrow`, `d576_inplace`, `_d_nvfp4_rope_quant_write`, `_d_nvfp4_dedup_gather`), plus Wave 3A `SGLANG_EP32_DROP_WIDE_PT_EAGLE=1`. |
| `srt/models/deepseek_common/attention_forward_methods/forward_mla.py` | Keeps P fused Q-RoPE (`_NVFP4_FUSED_Q_ROPE`, `_P_RECORDS_FUSED_Q`), D side-stream verify Q-prep (`SGLANG_DSA_VERIFY_QPREP_SIDE_STREAM=1`, calling `_verify_qprep_on_side_stream` directly without external top-k hooks), and Wave 3A K2 fused FP8 KV store (`SGLANG_DEP16_K2_KVSTORE_FUSE=1`). |
| `srt/managers/scheduler.py` | Keeps P `take_relay_extras`, D `late_binding.arrivals`, `t98` `arm_lazy_load_guard()`, Wave 2A `_apply_decode_sched_gc_policy` (`SGLANG_DECODE_SCHED_GC_POLICY=p7b`), and Wave 5 `#54949` `PPScheduleClock` / SPF scheduling (`--schedule-policy shortest-prefill-first`). |
| `srt/managers/scheduler_pp_mixin.py` | Keeps P `_pp_prefill_relay_before_d2h` guard alongside Wave 5 `PPScheduleClock` PP4 relay timestamps. |
| `srt/managers/schedule_policy.py` & `schedule_batch.py` | Base FA-next + Wave 5 4-tier SPF ordering (gated strictly by `--schedule-policy shortest-prefill-first`). |
| `srt/arg_groups/field_order.py` | Appends both D late-binding fields and Wave 5 SPF/chunk-share fields to `FIELD_ORDER`. |
| `srt/layers/moe/flashinfer_megamoe.py` | Preserves `t98-topk1-sink` + P dispatch alongside D `_install_sm107_fc1_kblock_wait` (`SGLANG_OPT_FLASHINFER_MEGAMOE_SM107_FC1_KBLOCK_WAIT=1`). |
| `srt/models/deepseek_v2.py` | Preserves `t98-topk1-sink` + P `_fold_shared` plus D model hooks. |
| `srt/disaggregation/{nvfp4_pd,common/conn,decode,mooncake/conn}.py` | Combines P converter negotiation (`_kv_transfer_converter`) with D `decode_peer_refusal`, `FP8ROPE_PREFILL_PAIRS`, `d576_enabled()` guard, and Wave 2A K3 non-blocking admission. |
| `srt/mem_cache/{memory_pool,kv_cache_configurator}.py` & `srt/model_executor/pool_configurator.py` | Registers `DSATRTRowNVFP4TokenToKVPool` and `DSAFp8RopeRecordTokenToKVPool` gated on `dsa_trtrow_d.enabled()` / `d576_enabled()` alongside P's `DSANVFP4TokenToKVPool` and FP8 MLA pools. |
| `srt/managers/overlap_utils.py` | Keeps both `t98` `_RELAY_NATIVE_BONUS` and D `RELAY_STATS` counter logging. |
| `kernels/ops/speculative/topk1.py`, `srt/runtime_context.py`, `srt/speculative/{eagle_worker_v2,eagle_utils,eagle_draft_extend_cuda_graph_runner}.py` | Preserves full `t98-topk1-sink` (`DraftTopk1Sink`, `#46210` API v2, replay-prep warmup) + FA-next P/D EAGLE extensions. |
| `srt/mem_cache/pool_host/mla.py` | Uses FA-next Triton FP8 pagewise L2 MLA host transfer pool (bit-identical to `overlays/fp8_host_kv/mla.py`). |

---

## 4. Companion `sgl_nvidia_mega` Plugin Notes

`sgl_nvidia_mega` is a separate plugin repository loaded when `--enable-nvidia-megakernel` is active (`TP4`, `TP8`, `TP16` low-latency points; NOT required for `DEP16`/`DEP32` FlashInfer MegaMoE points).

Both `docker/Dockerfile.cu134` and `docker/Dockerfile` pin the single unified plugin branch **`unified/vr200-fp8-mega`**:
- **`SGL_NVIDIA_MEGA_REPO`:** `https://gitlab-master.nvidia.com/kaiximatteoc/glm52-rubin-repro.git`
- **`SGL_NVIDIA_MEGA_COMMIT`:** `24e340b6f5fcc05fcfc06caa8e5cc24a8674f081`

### Upstream `sgl-project/sgl-nvidia-mega` `main` (`ae42f19`) vs `unified/vr200-fp8-mega` Delta

| VR200 SM107 Megakernel Stack | Upstream `main` (`ae42f19`) Status | What Is in `unified/vr200-fp8-mega` Delta |
|---|---|---|
| **`TP16 AGG c=1` (`X = 1094.37`, `shuw`)** | **Merged** via [`sgl-nvidia-mega#19`](https://github.com/sgl-project/sgl-nvidia-mega/pull/19) (`5aeb11a5`, `glm5_3/sm107` + `spec_step`, `SGLANG_NVIDIA_MEGAKERNEL_GLM_SM107_CUBINS`) | API v2/v4 dual compatibility in `glm5_3/sm107/verify_tail.py` and `spec_step/{hooks,lifted,runner}.py` (upstream `main` bumped to API v4 via `#136`/`#39`/`#144`; this branch runs API v2) |
| **`6×TP4 v7` SM107 (`X = 339–378`)** | **Not yet merged** — `main` has [`#75`](https://github.com/sgl-project/sgl-nvidia-mega/pull/75) (`targets.py` / `sm107/tp4.py` `RUBIN` 212 SMs), but [`#102`](https://github.com/sgl-project/sgl-nvidia-mega/pull/102) (`v7`, `2c0a9cd`) is still **OPEN** | Merged `#102` (`Nvfp4MoePacked`, `MlaUvProj16`, `MlaPrologue16`, `IndexerQProj16`, `GlmLLMnnvlFp32ZeroOneshot`, `indexer_split`, API 2/3/4 `spec.py`) + **7 surgical SM107 port fixes** (`ll/{moe,attention,hops,sparse_mla}.py` `(10, 7)` relaxation; `sm107/tp4.py` `lm_head` M=1-only TGV cap; `ll/gemm.py` opt-in `SGLANG_NVIDIA_MEGAKERNEL_GLM_RUBIN_ROUTER_SPLITK=1`; `ll/csrc/distributed/glm_ll_mnnvl_oneshot.cuh` nvcc 13.4 `.template with_dtype<fp32_t>()`) |
| **`3/4×TP8 c721s-rt` (`X = 441–800`)** | **Not yet merged** — `main` has [`#91`](https://github.com/sgl-project/sgl-nvidia-mega/pull/91) (TP8 PD decode), but lacks T90/T94/T96/T97/T98 optimizations | From `#102`: T90/T94/T97 kernels + T98 top-1 sink (`SGLANG_SPEC_DRAFT_TOPK1_SINK`, paired with SGLang's `SGLANG_SPEC_DRAFT_INPUT_NO_COPY=1` and `SGLANG_OPT_SPEC_CHAIN_TOPP_SAMPLING=1`). Ported from `t98-sink-rts1` (`e1b0f26`): opt-in VR200 2-die MoE locality (`SGLANG_NVIDIA_MEGAKERNEL_GLM_MOE_LOCALIZE=1`, `sm103/moe/{locality,_localize}.py`) |

---

## 5. `shuw` Ultra-Low-Latency Point (`a1a0e2a7`, `TP16 c=1`, `X = 1094.37`)

Queried from IBPL (`s_ibpl_job_id = a1a0e2a7-da7c-4460-9dd2-b597dcdf9f7b`, `s_study_id = glm52-nvfp4-tp16-vr200-agentx-enable-nvidia-megakernel-pr19-20261120`, created `2026-11-20`):

- **Metrics:** `X (p10) = 1094.37 tok/s/user`, `Y = 2764.19 tok/s/GPU` (`2.757 M tok/$` @ `$3.61`), `TTFT p50/p90 = 0.28s / 0.64s`, `TPOT p50 = 0.872 ms`, `concurrency = 1`, `16 GPUs` (`4 nodes`, `TP16 AGG`).
- **Engine finding:** Ran on **`lmsysorg/sglang:nightly-cu134` (upstream SGLang `27aedf7f9`)** — **NO SGLang engine features beyond `043cfc4d` / `t98-topk1-sink` were required**. All SM107 megakernel acceleration came from `sgl-nvidia-mega#19` (`f583f246`, merged to `main` as `5aeb11a5`).
- **Key launch flags:**
  ```bash
  --model-path /model --served-model-name nvidia/GLM-5.2-NVFP4 --trust-remote-code \
  --tensor-parallel-size 16 --nnodes 4 \
  --quantization modelopt_fp4 --kv-cache-dtype fp8_e4m3 --context-length 1048576 \
  --dsa-paged-mqa-logits-backend cutedsl --fp4-gemm-backend flashinfer_cutedsl \
  --bf16-gemm-backend cutedsl --dsa-decode-backend trtllm \
  --mem-fraction-static 0.85 --max-total-tokens 1048576 --max-running-requests 48 \
  --chunked-prefill-size 16384 --cuda-graph-max-bs-decode 48 \
  --speculative-algorithm EAGLE --speculative-num-steps 7 \
  --speculative-eagle-topk 1 --speculative-num-draft-tokens 8 \
  --moe-a2a-backend none --moe-runner-backend flashinfer_trtllm \
  --speculative-moe-a2a-backend none --speculative-moe-runner-backend flashinfer_trtllm \
  --flashinfer-allreduce-fusion-backend mnnvl --ep-num-redundant-experts 0 \
  --enable-nvidia-megakernel --scheduler-recv-interval 16 \
  --reasoning-parser glm45 --tool-call-parser glm47
  ```
- **Key env vars:** `SGLANG_DSA_FUSE_TOPK=0`, `SGLANG_NVIDIA_MEGAKERNEL_GLM_SM107_CUBINS=<cubin_dir>`.
- **Validity & verification caveats:** Tagged `AIPERF_SUBMISSION_VALIDITY:INVALID` (291.4s / 300s short run, not a full 1h benchmark) and used simulated acceptance (`SGLANG_SIMULATE_ACC_LEN=3.91`, `match-expected`, `real-draft-token`, observed `d_speculation_acceptance_rate=3.8949`, `spec_decode_verification:unverified`).

---

## 6. Container Build Instructions (CUDA 13.4 / VR200 ARM64)

Clone the branch and build with `docker/Dockerfile.cu134`:

```bash
git clone -b glm53-fp8kv-rubin https://gitlab-master.nvidia.com/dl/sglang/sglang.git
cd sglang

# NOTE: SGL_NVIDIA_MEGA_REPO points to internal GitLab (requires credentials inside Docker).
# Pass an authenticated HTTPS URL via --build-arg SGL_NVIDIA_MEGA_REPO, or build with
# ENABLE_SGL_NVIDIA_MEGA=0 and install /sgl-workspace/sgl-nvidia-mega separately.
DOCKER_BUILDKIT=1 docker build \
  -f docker/Dockerfile.cu134 \
  --build-arg BRANCH_TYPE=local \
  --build-arg BUILD_TYPE=all \
  --build-arg CUDA_VERSION=13.4.1 \
  --build-arg SGL_WHEELS_SOURCE=source \
  --build-arg INSTALL_AI_DYNAMO=1 \
  --build-arg ENABLE_SGL_NVIDIA_MEGA=1 \
  --build-arg SGL_NVIDIA_MEGA_REPO="https://oauth2:${GITLAB_TOKEN}@gitlab-master.nvidia.com/kaiximatteoc/glm52-rubin-repro.git" \
  --build-arg SGL_NVIDIA_MEGA_COMMIT="24e340b6f5fcc05fcfc06caa8e5cc24a8674f081" \
  -t sglang:glm53-fp8kv-rubin-cu134 \
  .
```

### Key Build & Runtime Notes
- **`msgspec` & `msgpack`:** Installed automatically via `python/pyproject.toml` (`BUILD_TYPE=all`); required by `sglang.kernels.plugin_kernels.nvidia.spec` (`msgspec`) and NVLink L3 v2 (`msgpack`, `--rpc-codec auto`).
- **AI Dynamo (`INSTALL_AI_DYNAMO=1`):** Installs the latest prerelease `ai-dynamo` from `https://pypi.nvidia.com/` (`pip install --pre --extra-index-url https://pypi.nvidia.com/ ai-dynamo`). Pass `--build-arg INSTALL_AI_DYNAMO=0` if you use an external router/Dynamo layer or want to pin a specific wheel afterwards.
- **CUDA 13.4 + PyTorch 2.15.0+cu134:** `docker/Dockerfile.cu134` defaults to `TORCH_VERSION=2.15.0+cu134`, `FLASHINFER_VERSION=0.7.3`, `SGL_NCCL_VERSION=2.30.7`, `SGL_WHEELS_SOURCE=source` (builds `sglang-kernel`, `sgl-deep-gemm`, `sgl-deep-ep` for `cu134` ARM64; set `SGL_WHEELS_SOURCE=pypi` if released `cu134` wheels are available).
- **SM107 cubins for `TP16 AGG c=1` (`glm5_3/sm107`):** `TP4 v7` and `TP8 c721s-rt` JIT-compile their CuTe DSL / CUDA kernels at runtime (no prebuilt cubins needed). Only `TP16 AGG c=1` (`glm5_3/sm107`) requires pointing `SGLANG_NVIDIA_MEGAKERNEL_GLM_SM107_CUBINS=<path-to-cubins>` at the precompiled SM107 cubin directory at launch time.
- **DEP16 / DEP32 only (no megakernel):** If you only run FlashInfer MegaMoE `DEP16`/`DEP32` points (`X = 209–305`), you can pass `--build-arg ENABLE_SGL_NVIDIA_MEGA=0` to skip cloning `sgl-nvidia-mega` entirely.
