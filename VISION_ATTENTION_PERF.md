# Vision tower, encoder server and EPD: performance results

Temporary file for review. Delete before merging.

Sources. Every number below is copied from one of these reports. The section of the report is given next to each table.

| Key | Report |
|---|---|
| R1 | `vision-attention-refactor.md`: the shared vision attention path and the DSv4.1 DeepGEMM / CUDA-kernel merge |
| R1-old | `VISION_ATTENTION_PERF.md` on `vision-attention-refactor` (`ddc858aa62`), the previous version of this file |
| R2 | `epd-deepinfer-align.md`: EPD fixes, VELB, failover |
| R3 | `vision-encoder-stack.md`: refactor + EPD stacked on main, DSv4.1 encoder serving |
| R4 | `vision-encoder-pipeline.md`: nvJPEG / GPU preprocessing, pipelined encoder server, framework survey |

The DeepSeek-V4.1-Flash end-to-end EPD saturation sweep is still running. Its results will be added when it finishes.

## 1. What the branch contains

`vision-encoder-pipeline` = main `79969d18d0` + 23 commits in three stacked series. All commits are authored and
committed by Brayden Zhong, with no trailers.

| # | SHA | Commit | Series |
|---|---|---|---|
| 1 | `82aa8b248b` | [Refactor] vision: Rotate q and k in place on the packed QKV output in VisionAttention | vision attention refactor (R1) |
| 2 | `7ea24ff43b` | [Refactor] deepseek-v4.1: Run the vision tower on the shared vision attention path | |
| 3 | `6bad1f445b` | [Refactor] qwen3-vl: Run the vision tower on the shared vision attention path | |
| 4 | `3199dd3eca` | [Refactor] glm-ocr: Run the GLM-OCR and GLM-5.3 vision towers on the shared vision attention path | |
| 5 | `dbade2371e` | [Refactor] kimi-k3: Run the vision tower's attention through VisionAttention | |
| 6 | `e7965ee37c` | [Cleanup] vision: Delete the complex RoPE precompile hook Kimi K3 no longer calls | |
| 7 | `42fae74e0e` | [Perf] [NVIDIA] deepseek-v4.1: Run the vision tower linears through DeepGEMM fused kernels on SM10x | |
| 8 | `be94efab53` | [Perf] [NVIDIA] deepseek-v4.1: Run the unfused vision tower's norms and SwiGLU as CUDA kernels | |
| 9 | `306884fe77` | [Perf] [NVIDIA] deepseek-v4.1: Run the aligner once per pack and assemble image spans without host syncs | |
| 10 | `03750e1ba4` | [Fix] qwen3.5: Page PD decode like its prefill | EPD (R2) |
| 11 | `681aebc171` | [Fix] encoder: Preprocess images where colocated serving does | |
| 12 | `eb09c43869` | [Fix] encoder: Answer health checks at once while encoding | |
| 13 | `d3e30ab0c7` | [Fix] encoder: Agree on waiting requests within the DP rank | |
| 14 | `b5f67f2a53` | [Feat] DeepSeek-V4.1: Support EPD disaggregation | |
| 15 | `868b12ec65` | [Feat] encoder: Balance media across encoders and fail over dead ones | |
| 16 | `14abe70ab6` | [Feat] encoder: Dispatch DP workers by in-flight pixels | |
| 17 | `7e5a6b2711` | [Feat] encoder: Cache embeddings per image | |
| 18 | `17db45486e` | [Docs] EPD: Document encoder balancing, failover, the per-image cache and DeepSeek-V4.1 | |
| 19 | `24e65f0c24` | [Fix] multimodal: Copy nvJPEG output out of nvImageCodec before releasing it | encoder pipeline (R4) |
| 20 | `1d44aeb8fc` | [Perf] [NVIDIA] deepseek-v4.1: Decode JPEGs with nvJPEG and resize them on the GPU | |
| 21 | `4fc7fcf3de` | [Perf] encoder: Overlap batches and run the model forward off the event loop | |
| 22 | `0c5b41df05` | [Perf] [NVIDIA] deepseek-v4.1: Copy image inputs to the GPU without blocking | |
| 23 | `109b32b61f` | [Docs] EPD: Document encoder batch overlap and DeepSeek-V4.1 GPU preprocessing | |

- Commits 1-9 are `vision-attention-refactor` (`c2c995d8ac`) without its temporary docs commit. Commits 10-18 are
  `epd-deepinfer-align` as it was on origin at `86f3049ec4`. Both were cherry-picked onto `79969d18d0` with no textual
  conflicts (R3 §1).
- The tower code here is bitwise equal to `vision-attention-refactor` on both DeepGEMM wheels, in-process and through the
  encoder server (R3 §8).

What the branch does not contain:

- `2895e697c2` [Feat] qwen4: Support EPD disaggregation. It is on `epd-deepinfer-align` only. Main cannot load released
  Qwen4 checkpoints until #55182 lands (R2 §7.1).
- The encoder-only / language-only role refactor. It is still in progress and will be added later.

## 2. Setup and bench code

| Item | Value |
|---|---|
| GPU | B300 (SM103). Each job checks the SM clock under light load first and aborts below 1900 MHz. Every number comes from a card at 2032 MHz. GPU 3 is excluded (R1 §9.8, R3, R4). |
| Software | torch 2.15.0+cu134, flashinfer 0.7.7, multimodal attention backend fa4 (R3 §2) |
| DeepGEMM, pinned | `sgl-deep-gemm==0.2.9`, what SGLang ships. It has no `deep_gemm.experimental`, so DSv4.1 runs the CUDA RMSNorm / SiLU-and-mul path. |
| DeepGEMM, fork | local build of DeepGEMM-sgl `865435b`, branch `export-experimental`, which exports `deep_gemm.experimental`. DSv4.1 then runs the DeepGEMM fused linears. Not published (R3 §2). |
| Model | `deepseek-ai/DeepSeek-V4.1-Flash`, `Qwen/Qwen3.8-27B`, `zai-org/GLM-5.3-Flash`, Kimi K3 / K3.1-Pro (vision shards only) |
| Images | MMMU-Pro standard (10 options) test images. Sent as PNG (as shipped), as JPEG q95 re-encodes, or resized to 1920x1080 JPEG q95 ("1080p", 8,418 patches per image for DSv4.1) (R3 §2, R4 §4) |

### 2.1 Tower timing (R1 §5.2, §9.2)

```python
import statistics
from flashinfer.testing.utils import bench_gpu_time_with_cupti

def bench_ms(fn):
    return statistics.median(
        bench_gpu_time_with_cupti(fn, dry_run_iters=5, repeat_iters=30,
                                  use_cuda_graph=True, cold_l2_cache=True)
    )

inp = tower.prepare(pixel_values, grid_thw)   # host prep (RoPE tables, cu_seqlens, packing), outside the graph
t_ms = bench_ms(lambda: tower.hoisted(inp))   # output checked bitwise equal to the public forward
```

- DeepGEMM `experimental` kernels keep per-stream state. The harness runs one eager call on
  `torch.cuda.graph.default_capture_stream` before capture.
- DSv4.1 in-process "served" numbers (R3 §2.2) use the wall clock of the real
  `DeepseekV4ForCausalLM.get_image_feature(model, items)` + `torch.cuda.synchronize()`, eager, with CPU items. The CUPTI
  eager span of main's per-image loop is up to 8x its wall clock, so the wall clock is the eager number to use.

### 2.2 Encoder serving harness (R3 §2.1, R4 §4)

An `--encoder-only` server, and a client that acts as a language-only prefill. Each request is `POST /encode` with one
image. The encoder pushes the embedding to the client's ZMQ PULL socket (`zmq_to_scheduler`), and the HTTP reply returns
after the push. The loop is closed: each worker sends its next image when its last one returns. Each concurrency level
(1, 2, 4, 8, 16, 32, 64; 4 to 128 for DP2) runs for 15 s. 16 single requests (saved for parity) and one warmup pass over all
256 images come first. Peak is the level with the most images/s. Results are the mean of two rounds run in opposite arm
order. GPU busy is the mean of `nvidia-smi dmon` "sm" over the peak level. The per-image cache is off unless stated.

```bash
# server, per arm
env OMP_NUM_THREADS=8 PYTHONPATH=/tmp/rom/nvimg:<tree>/python [SGLANG_ENCODER_IMAGE_PROCESSOR_USE_GPU=0|1] \
    SGLANG_ENCODER_PIPELINE_DEPTH=3 \
  python -m sglang.launch_server --model-path deepseek-ai/DeepSeek-V4.1-Flash --trust-remote-code --encoder-only \
    --host 127.0.0.1 --port $P --encoder-transfer-backend zmq_to_scheduler [--dp-size 2] [--enable-prefix-mm-cache]
# client
python h/enc_client.py --url http://127.0.0.1:$P --set <mmmu|mmmujpg|1080p> --parity <arm>_parity.pt
python h/enc_client.py --url http://127.0.0.1:$P --set <set> --out <arm>.json --no-early-stop --conc 1,2,4,8,16,32,64
```

```python
async def one(session, url, sink_port, data_url, lat, fails):
    rid = f"bench-{uuid.uuid4().hex}"
    body = {"req_id": rid, "num_parts": 1, "part_idx": 0, "modality": "IMAGE", "mm_items": [data_url],
            "prefill_host": "127.0.0.1", "embedding_port": [sink_port]}
    t0 = time.perf_counter()
    async with session.post(f"{url}/encode", json=body) as r:
        await r.read()
    lat.append(time.perf_counter() - t0)
```

### 2.3 Accuracy and EPD serving commands

```bash
# DSv4.1 colocated MMMU-Pro (R4 §8)
python -m sglang.launch_server --model-path deepseek-ai/DeepSeek-V4.1-Flash --trust-remote-code --tp 2 --ep-size 2 \
  --attn-dp-size 2 --mem-fraction-static 0.8 --engram-config '{"placement": "cpu", "replication": "per_node"}' \
  --disable-flashinfer-autotune --reasoning-parser auto --port $P
/root/sgl-eval-venv/bin/sgl-eval run mmmu_pro --base-url http://127.0.0.1:$P/v1 --num-examples 200 --num-threads 64 \
  --max-tokens 32768 --load-preset-from-model-id deepseek-ai/DeepSeek-V4.1-Flash --temperature 0 --out-dir <dir>

# Qwen3.8-27B EPD MMMU-Pro (R2 §5.1)
/root/sgl-eval-venv/bin/sgl-eval run mmmu_pro --base-url http://127.0.0.1:<port>/v1 --num-examples 200 --num-threads 32 \
  --max-tokens 4096 --temperature 0 --chat-template-kwarg enable_thinking=false

# Qwen3.8-27B EPD TTFT (R2 §5.2)
python -m sglang.benchmark.serving --backend sglang-oai-chat --base-url <url> --model Qwen/Qwen3.8-27B \
  --dataset-name image --image-count 6 --random-image-count --image-resolution 1080p --image-content random \
  --random-input-len 128 --random-output-len 256 --num-prompts 96 --request-rate <r> --seed 1 --warmup-requests 4
```

sgl-eval is 0.1.3, the version pinned in `python/pyproject.toml`. Before each parity pass and each rate, the harness sends
`POST /flush_cache`.

## 3. Vision tower time, main vs branch

GPU time (CUPTI, CUDA graph, cold L2) in ms, first 1 / 4 / 16 MMMU-Pro images. Main is `e2819c2a2f` from R1 §5.2 (job 4422).
Branch is `c2c995d8ac`, the same tower code as this branch, from R1 §9.2 / §9.3: mean of two rounds on GPUs 4 and 5.
Table from R1-old.

| Model | Wheel | 1 image | 4 images | 16 images |
|---|---|---|---|---|
| DeepSeek V4.1 Flash | pinned | 6.58 → 2.42 (2.7×) | 32.17 → 10.73 (3.0×) | 163.9 → 64.95 (2.5×) |
| DeepSeek V4.1 Flash | fork | 6.58 → 2.45 (2.7×) | 32.17 → 9.88 (3.3×) | 163.9 → 60.59 (2.7×) |
| Qwen3.8-27B | either | 1.61 → 1.44 (−10%) | 8.51 → 7.13 (−16%) | 104.5 → 94.3 (−10%) |
| GLM-5.3-Flash | either | 1.48 → 1.23 (−17%) | 10.51 → 9.51 (−10%) | 130.6 → 122.6 (−6%) |
| Kimi K3 / K3.1-Pro | either | 1.55 → 1.35 (−13%) | 8.39 → 8.05 (−4%) | 77.2 → 75.2 (−3%) |

- Patches at 1 / 4 / 16 images (R1 §5.2): DSv4.1 1560 / 8358 / 42769, Qwen 288 / 5176 / 37392, GLM 400 / 6844 / 49048, Kimi
  324 / 6544 / 39016.
- Qwen, GLM and Kimi do not use DeepGEMM in the tower. Their numbers are within 1.3% across wheels (R1 §9.3).
- Launches between the QKV GEMM and attention, per layer: DSv4.1 21 → 1, Qwen 3 → 1, GLM 5 → 1, Kimi 1 → 1 (R1 TL;DR).
  DSv4.1 host syncs in `get_image_feature` at 16 images: 80 → 0 (R1 §9.5).

DSv4.1 in-process on the newer main `79969d18d0` against this branch's tower code (R3 §5, job 4594), images/s. "graph"
is CUPTI with a CUDA graph. "served" is the eager wall clock of `get_image_feature`, round 1 / round 2.

| Tree, wheel | MMMU graph b1 / b4 / b16 / b64 | MMMU served b64 | 1080p graph b64 | 1080p served b64 |
|---|---|---|---|---|
| main, pinned | 152 / 125 / 98 / 96 | 67 / 74 | 33 | 32 / 32 |
| branch, pinned | 414 / 377 / 248 / 245 | 236 / 236 | 61 | 59 / 59 |
| branch, fork | 410 / 408 / 265 / 265 | 254 / 253 | 64 | 62 / 62 |

## 4. DSv4.1 encoder server: main → stack → pipeline

Each tree is an `--encoder-only` server on 1 B300, TP1, with the pinned sgl-deep-gemm 0.2.9. The trees are:

- "main": main `79969d18d0` plus `b5f67f2a53`. Main rejects `--encoder-only` for V4.1, and that commit adds only the V4.1
  encoder build and loader (R3 §2).
- "stack": commits 1-18.
- "pipeline": all 23 commits.

The main and the first stack column come from R3 (jobs 4608 / 4609, host load 9-16). The other columns come from R4 (job 4686,
host load 50-300). Within one job, the arms are directly comparable.

| Preprocessing mode | main | stack | pipeline |
|---|---|---|---|
| CPU: PIL decode + Rust resize / patchify | default | default | `SGLANG_ENCODER_IMAGE_PROCESSOR_USE_GPU=0` |
| JPEG: nvJPEG + GPU resize for JPEG, CPU for other formats | - | - | default (CUDA with nvImageCodec importable) |
| All: PIL decode + GPU resize for every format (nvJPEG for JPEG on pipeline) | `=1` | `=1` | `=1` |

### 4.1 Peak, 1 GPU

Peak images/s (patches/s), with GPU busy % at the peak.

| Set | main, default (R3) | main, `=1` (R3) | stack, default (R3) | stack, `=1` (R3) | stack, default (R4) | stack, `=1` (R4) | pipeline, default (R4) | pipeline, `=1` (R4) |
|---|---|---|---|---|---|---|---|---|
| MMMU-Pro PNG | 53.8 (128k), 60% | 59.2 (140k), 61% | 110.9 (263k), 30% | 127.6 (302k), 48% | 106.5 (252k), 36% | 128.1 (303k), 42% | **211.8** (500k), 63% | **233.6** (551k), 79% |
| MMMU-Pro JPEG q95 | - | - | - | - | 140.8 (333k), 50% | 182.7 (432k), 59% | **264.4** (624k), 93% | same as default |
| 1080p JPEG q95 | 23.0 (194k), 73% | 25.8 (217k), 82% | 35.9 (302k), 58% | 43.0 (362k), 69% | 34.4 (289k), 55% | 40.0 (337k), 71% | **57.0** (480k), 92% | same as default |

- Pipeline vs stack in the same job (R4 §0): 1.99x MMMU PNG (2.19x with `=1`), 1.88x MMMU JPEG, 1.66x 1080p.
- Stack vs main in the same job (R3 §0): 2.06x MMMU PNG default, 2.16x with `=1`, 1.56x 1080p default, 1.67x with `=1`.
- Against the in-process tower: the pipeline server reaches 96% (MMMU JPEG) and 97% (1080p) of the in-process
  `get_image_feature` patches/s, and 93% / 94% of its CUDA-graph rate. 1080p is GPU-bound (R4 §0).
- In-process tower ceiling, stack pinned (R3 §0): 236 img/s served / 245 graph at batch 64 MMMU, 59 / 61 at 1080p.

Request latency p50 / p99 at the peak:

| Set | main, default (R3) | main, `=1` (R3) | stack, default (R3) | stack, `=1` (R3) | stack, default (R4) | pipeline, default (R4) |
|---|---|---|---|---|---|---|
| MMMU-Pro PNG | 1200 / 1459 ms (conc 64) | 240 / 522 ms (conc 16) | 580 / 775 ms (conc 64) | 247 / 439 ms (conc 32) | | |
| MMMU-Pro JPEG | | | | | 213 / 376 ms (conc 32) | 57 / 107 ms (conc 16) |
| 1080p | 85 / 131 ms | 157 / 241 ms (conc 4) | 111 / 169 ms | 96 / 144 ms (conc 4) | | |

Matched concurrency, R4 §4.2 (mean of two rounds; img/s, p50 / p99 ms):

| Set | Arm | conc 1 p50 | conc 4 | conc 16 | conc 32 |
|---|---|---|---|---|---|
| MMMU PNG | stack | 10 | 71, 39 / 292 | 106, 122 / 353 | 106, 292 / 524 |
| MMMU PNG | pipeline, default | 9 | 125, 27 / 176 | 200, 69 / 230 | 181, 123 / 3152 * |
| MMMU PNG | pipeline, `=1` | 9 | 126, 27 / 168 | 216, 63 / 216 | 234, 114 / 310 |
| MMMU JPEG | stack | 8 | 120, 29 / 94 | 136, 106 / 260 | 138, 220 / 741 |
| MMMU JPEG | pipeline, default | 7 | 149, 26 / 47 | 264, 57 / 106 | 264, 114 / 183 |
| 1080p | stack | 37 | 31, 131 / 219 | 32, 475 / 899 | 34, 933 / 1214 |
| 1080p | pipeline, default | 23 | 56, 71 / 94 | 57, 280 / 366 | 55, 558 / 1231 * |

\* One round hit a host stall at that level. Stalls of this kind hit every tree, the unchanged stack included (R4 §4.2).

### 4.2 Peak, 2 GPUs (`--dp-size 2`)

| Arm | MMMU PNG img/s (per GPU), GPU busy | 1080p img/s (per GPU), GPU busy | Source |
|---|---|---|---|
| main, default | 109.6 (54.8) | - | R3 §7, job 4622 |
| stack, fork, default | 220.7 (110.4) | - | R3 §7, job 4622 |
| stack, pinned, default | 220.8 (110.4), 32% | 69.4 (34.7), 57% | R4 §5, job 4730 |
| pipeline, default | **429.0** (214.5), 70%; 1.94x | **114.1** (57.1), 100%; 1.64x | R4 §5, job 4730 |
| pipeline, `=1` | **481.5** (240.8), 81%; 2.18x | - | R4 §5, job 4730 |

- Scaling is linear: per GPU, the pipeline matches its single-GPU runs (R4 §5). R4 does not report patches/s for DP2.
- Each DP worker decodes on its own GPU. The hardware JPEG engine is 3.8% busy on GPU 0 and 3.9% on GPU 1 (R4 §5).
- Embeddings under `--dp-size 2` are bitwise equal to the single-GPU runs (16/16, every arm) (R4 §5).

### 4.3 Where the gain comes from

main → stack, MMMU-Pro PNG, 1 GPU (R3 §4, mean of two rounds):

| Step | img/s | Change |
|---|---|---|
| main, default (CPU preprocessing) | 53.8 | |
| main, `=1` | 59.2 | +10% |
| + tower kernels (shared VisionAttention path, fa4, CUDA norms / SwiGLU, DeepGEMM fused linears; fork, `=1`) | 128.4 | **+117%** |
| + packing, aligner once per pack, no host syncs (stack, fork) | 130.6 | +1.7% (inside the round-to-round spread) |
| stack, fork, CPU preprocessing instead | 111.0 | GPU preprocessing is +18% |
| stack, pinned wheel instead of fork (`=1` / default) | 127.6 / 110.9 | −2% / 0% |

In-process, the same steps are larger. At batch 64 MMMU, served: main 67-74 → kern pinned 224 → kern fork 240 → stack fork
254 img/s (R3 §4). Fused linears are +7% and packing is +5-6%.

stack → pipeline, R4 §0 / §4.1 (job 4686):

| Arm | MMMU PNG | MMMU JPEG | 1080p |
|---|---|---|---|
| stack (default) | 106.5 | 140.8 | 34.4 |
| + GPU preprocessing only (commits 19-20) | 112.0 | 209.9 | 51.0 |
| + pipelining only (commits 21-22, CPU path) | 213.7 | 256.1 | 58.2 |
| both (pipeline default) | 211.8 | 264.4 | 57.0 |
| both, `=1` | 233.6 | - | - |

- Pipelining is most of the gain. Stack GPU busy at the peak was 30-48%, because the batch worker ran decode, patchify,
  tower and `.cpu()` one batch at a time, with the forward on the event loop (R3 §6).
- GPU preprocessing alone gives +5% (PNG, which still takes the CPU path), +49% (JPEG) and +48% (1080p). With pipelining it
  mostly buys latency: MMMU JPEG p50 / p99 go from 116 / 235 ms (pipelined CPU path, conc 32) to 57 / 107 ms (conc 16), and
  GPU busy from 80% to 93% (R4 §0).
- Commit 22 (pinned, non-blocking H2D) removed a blocking copy that held 12% of py-spy samples at the PNG peak (R4 §2.4).
- Pipeline depth (exploratory, one round, R4 §4.4): depth 2 / 3 / 4 gives MMMU PNG `=1` 204.5 / 246.5 / 243.1 and MMMU JPEG
  271.4 / 279.2 / 265.8. Depth 3 is the default.
- What bounds MMMU PNG now: PIL PNG decode takes 37% of samples (R4 §4.3). nvImageCodec has no GPU PNG decoder. More load
  workers did not help.

Per-image cache hits (`--enable-prefix-mm-cache`, all 256 images cached by the warmup pass; R3 §3.3, stack only; not
re-measured on the pipeline):

| Arm | Peak img/s (conc) | GPU busy |
|---|---|---|
| stack, fork, `=1`, cache hit | 187.9 (16) | 0% |
| stack, fork, default, cache hit | 136.7 (32) | 0% |
| main, `=1`, cache "hit" | 116.5 (2), 55 from conc 4 on | 3% |

Main keys its cache by the whole part and skips fused batches, so it stops hitting once requests are batched (R3 §3.3).

### 4.4 Qwen3.8-27B encoder check (R4 §6, §5.1)

`--encoder-only`, 1 B300, its default preprocessing (fast HF image processor on the GPU, which the pipeline does not change),
depth 3, job 4718:

| Arm | MMMU PNG img/s | GPU busy | p50 / p99 at peak | 1080p img/s | GPU busy | p50 / p99 at peak |
|---|---|---|---|---|---|---|
| stack | 121.5 | 41% | 545 / 823 ms (conc 64) | 39.6 | 72% | 50 / 80 ms (conc 2) |
| pipeline | **181.7** (+50%) | 61% | 137 / 735 ms (conc 32) | **52.3** (+32%) | 92% | 610 / 704 ms (conc 32) |

- Embeddings are bitwise equal to the stack's (16/16, both sets, both rounds).
- With `--tp 2`, the scheduler runs at depth 1. Peak is 127.2 (stack) → 137.2 img/s (pipeline), with 0 errors and bitwise-equal
  embeddings (one round, job 4730).

## 5. EPD

### 5.1 Bugs on main fixed by commits 10-18 (R2 §2, §4)

| # | Bug on main | Commit here |
|---|---|---|
| B1 | Qwen3.5-family PD decode crashes on the first request: page size 1 on prefill vs 64 on decode | `03750e1ba4` |
| B2 | EPD greedy output differs from colocated serving by default (encoder preprocesses elsewhere) | `681aebc171` |
| B3 | A dead encoder fails every request with a part on it until 3 missed 10 s health probes evict it; 18 requests got 502 | `868b12ec65` |
| B4 | Those 502s trip sgl-router's breaker on the only prefill; the next 78 requests (text too) got 503 | `868b12ec65` |
| B5 | DeepSeek-V4.1 rejected by `--encoder-only` / `--language-only`; the language-only loader would skip `e_score_correction_bias_vl` | `b5f67f2a53` |
| B8 | `--enable-prefix-mm-cache` keys a whole part and skips fused batches, so it rarely hits | `7e5a6b2711` |
| B9 | Encoder DP workers picked by pending-future count, not by work | `14abe70ab6` |
| B10 | Encoder-only reads the whole checkpoint (476 GB for V4.1-Flash) for about 1 GB of vision weights | `b5f67f2a53` (V4.1 only; loads 2 of 48 shards) |
| B11 | `/health` waits for the encode lock; a long encode makes the prefill evict a working encoder (18/24 requests then 503) | `eb09c43869` |
| B12 | EPD language-only with DP attention crashes on the first image request (`Tried to allocate 224.00 GiB`) | `d3e30ab0c7` |

Open (R2 §2): B6, an encoder with a different `--mm-process-config` is accepted silently. B7, P/D alone is not bitwise
equal to colocated serving on Qwen3.8 (17/24, 3/8), which is on the language side.

Which build the EPD numbers below come from (R2 §5.3, §7.5). The Qwen3.8 parity, failover, TTFT and first MMMU-Pro runs
(R2 §5.1, §5.2) used `epd-deepinfer-align`'s first series `1344804b98`, which had the same VELB, failover, preprocessing and
cache code as the final series. Job 4616 (R2 §7.5) re-ran parity, failover and MMMU-Pro on the final series, rebased on main
`291fbfccf2`. The DSv4.1 runs (§5.6) used the final code. None of this was re-run on this branch's head.

### 5.2 Greedy parity, Qwen3.8-27B (R2 §5.1, §7.5)

Real MMMU-Pro images: 24 prompts with 1-2 images, and 8 prompts with 5 images. The cache is flushed before each pass.

| A vs B | identical (24 / 8) |
|---|---|
| colocated vs 2 encoders + language-only, default settings | **24/24, 8/8** (main: matched only with `SGLANG_ENCODER_IMAGE_PROCESSOR_USE_GPU=1`) |
| P/D only (local ViT) vs E(x2)+P+D | **24/24, 8/8** |
| colocated vs P/D only | 17/24, 3/8 (same on main: B7) |
| colocated vs E(x2)+P+D | 17/24, 3/8 (main: 10/24, 1/8) |

The final rebased series (job 4616) gives the same results.

### 5.3 Failover and load, Qwen3.8-27B, E(x2)+P+D behind sgl-router (R2 §5.1)

| Test | main | branch |
|---|---|---|
| 96 requests, ≥ 3 images each, conc 32 | 96/96 | 96/96 (p50 3.2 s, p99 5.9 s); encode calls 78 / 78 |
| SIGKILL one encoder 3 s in (96 requests, ≥ 4 images, conc 16) | 18 × 502, then every request failed (B4) | **96/96**; 7 in-flight parts moved; dead encoder evicted the same second |
| 16 requests right after the kill | 16/16 failed (`no_prefill_workers_available`) | 16/16 OK |
| both encoders down | n/a | images: 2 × 503, then 6 served by the local ViT fallback; text 8/8 OK |
| restart both encoders | rejoined | re-added after 25 s; 32/32 OK |

### 5.4 TTFT, Qwen3.8-27B (R2 §5.2, job 4581)

Random 1080p images, 1-6 per request (about 7k prompt tokens), 96 prompts, and `--mem-fraction-static 0.8`. All rates are
below saturation, so achieved throughput equals the offered rate. Mean / p99 TTFT:

| Config (GPUs) | 0.5 req/s | 1 req/s | 2 req/s | TPOT mean at 0.5 / 1 / 2 |
|---|---|---|---|---|
| colocated (1) | 738 / 1793 ms | 944 / 2484 ms | 1926 / 4874 ms | 17 / 30 / 88 ms |
| 1 encoder + language-only (2) | 696 / 1803 ms | 819 / 2018 ms | 1377 / 3621 ms | 16 / 26 / 64 ms |
| 2 encoders + language-only (3) | 612 / 1685 ms | 743 / 2034 ms | 1313 / 3553 ms | 16 / 26 / 65 ms |
| P/D, local ViT (2) | 775 / 2007 ms | 1007 / 2580 ms | 2046 / 5090 ms | 11 / 12 / 13 ms |
| 1 encoder + P + D (3) | 751 / 1930 ms | 908 / 2197 ms | 1554 / 3950 ms | 11 / 12 / 13 ms |

At 2 req/s, moving the ViT off the language GPU cuts mean TTFT by 29% (colocated → 1E) and by 24% (P/D → 1E+P+D).

### 5.5 MMMU-Pro, Qwen3.8-27B EPD (R2 §5.1, §7.5)

Settings: 200 examples, temperature 0, thinking off, max 4096 tokens.

| Arm | First series (job 4579) | Final series (job 4616) |
|---|---|---|
| colocated | 0.610 | 0.62 |
| E(x2)+P+D | 0.620 | 0.63 |

### 5.6 DeepSeek-V4.1-Flash, DeepInfer layout (R2 §5.3, final code)

The language server runs `--tp 2 --ep-size 2`, with `--engram-config '{"placement": "cpu", "replication": "per_node"}'`.
Each encoder is `--encoder-only` on one GPU: it loads 2 of 48 shards, uses about 2.2 GB, and is ready in 15-20 s.

| Run | Requests OK | Greedy parity vs colocated (24 / 8) |
|---|---|---|
| colocated, second server start (same GPUs, same flags) | 24/24, 8/8 | 16/24, 0/8 (V4.1 is not reproducible across restarts) |
| TP2 encoder + language-only, TP attention | 24/24, 8/8 | 16/24, 0/8 |
| 2 TP1 encoders + language-only, DP attention #DP = #EP = 2 | 24/24, 8/8 | 0/24 (reference uses TP attention; not comparable) |

- DeepInfer layout (2 TP1 encoders, DP attention): 64 requests with ≥ 3 images at conc 16 gave 64/64, with encode calls 74 / 79.
  SIGKILL of one encoder 3 s into a 64-request run (≥ 4 images) gave **64/64 completed**, 4 parts moved and 0 health evictions.
- Encoder and colocated patch inputs are bitwise equal on 4 real MMMU images.
- Encoder embeddings vs colocated serving, on this branch: bitwise equal in every preprocessing mode (R4 §7, section 6.3 below).
- Not run: sgl-eval on V4.1 EPD. **The DSv4.1 end-to-end EPD saturation sweep is pending.**

## 6. Accuracy

### 6.1 Tower parity vs an fp32 oracle (relative L2)

The oracle is the branch tower in float32 with SDPA and unfused torch RoPE (R1 §5.1). Images are the first 1 / 4 / 16
MMMU-Pro images.

| Tower | Branch vs main | Main vs fp32 | Branch vs fp32 |
|---|---|---|---|
| Qwen3.8-27B | **bitwise identical** | 1.93e-2 / 2.10e-2 / 2.04e-2 | same |
| GLM-5.3-Flash | 3.6e-2 / 5.1e-2 / 7.2e-2 | 8.48e-2 / 1.00e-1 / 1.61e-1 | 8.23e-2 / 9.97e-2 / 1.60e-1 |
| Kimi K3 | 2.4e-2 / 4.7e-2 / 3.5e-2 | 2.35e-2 / 5.55e-2 / 3.96e-2 | 2.13e-2 / 4.42e-2 / 3.71e-2 |
| DeepSeek V4.1, pinned (R1 §9.4) | - | 1.57e-2 / 2.24e-2 / 2.51e-2 | 1.58e-2 / 2.00e-2 / 2.45e-2 |
| DeepSeek V4.1, fork (R1 §9.4) | - | same | 1.75e-2 / 1.95e-2 / 2.30e-2 |

- Qwen, GLM and Kimi with the DeepGEMM merge are bitwise identical to the pre-merge branch on both wheels (R1 §9.4).
- Kimi K3.1-Pro tower, branch vs main: 2.5e-2 / 3.7e-2 / 3.2e-2 (R1 §5.1).
- DSv4.1 on main `79969d18d0`, tower + aligner, MMMU (R3 §8): main vs fp32 is 0.0251, stack pinned 0.0245, stack fork 0.0236.
  Stack vs main is 1.8-2.9%.
- DSv4.1 packing makes an image's output depend on its pack (1.25% relative L2, batch of 16 vs alone). Packing is off
  under `--enable-deterministic-inference` (R3 §8).

### 6.2 MMMU-Pro (sgl-eval 0.1.3, 200 examples)

Tower refactor, colocated, sampled (model presets), max 32768 tokens, two runs per arm (R1 §5.4). The branch here is the
refactor before the DeepGEMM merge (`bf7fd4153d` content). One run's standard deviation is about 2.8 points.

| Model | main `e2819c2a2f` | branch |
|---|---|---|
| Qwen3.8-27B, TP1 | 81.5 / 78.0 (79.75) | 77.0 / 78.0 (77.5) |
| GLM-5.3-Flash, TP2 BF16 | 81.5 / 82.5 (82.0) | 83.5 / 77.0 (80.25) |
| DeepSeek V4.1 Flash, CI recipe | 78.0 / 77.0 (77.5) | 76.5 / 80.0 (78.25) |

DSv4.1 preprocessing modes on this branch, colocated TP2 / EP2 / attention DP 2, temperature 0 (R4 §8). JPEG = the same
images re-encoded as JPEG q95, so that nvJPEG is exercised.

| Arm | Runs | Mean % |
|---|---|---|
| CPU path, PNG | 67.5, 68.0 | 67.75 |
| CPU path, JPEG | 68.5, 69.5 | 69.00 |
| default (nvJPEG + GPU resize), JPEG | 72.5, 68.5, 67.5 | 69.50 |
| `=1` (GPU resize of PNG), PNG | 68.0, 68.0 | 68.00 |

- Two runs of the same arm disagree on 24-31 of 200 questions, and runs of different arms on 21-34. Every arm is within noise.
- About 19% of answers hit the 32k cap in every arm.

Qwen3.8 EPD MMMU-Pro: §5.5.

### 6.3 GPU preprocessing vs PIL / CPU path (R4 §3, §7; job 4650)

Decode only, first 64 MMMU-Pro images re-encoded as JPEG:

| Set | Decoder | Max abs diff (levels) | Pixels differing, mean / worst image |
|---|---|---|---|
| 1080p q95 | nvImageCodec `nvjpeg_fancy` (chosen) | 1 | 0.0014% / 0.05% |
| 1080p q95 | torchvision `decode_jpeg(device="cuda")` | 56 | 6.0% / 60% |
| own size q95 | `nvjpeg_fancy` | 1 | 0.0016% / 0.05% |
| own size q95 | torchvision | 71 | 10.5% / 65% |
| own size q75 | `nvjpeg_fancy` | 1 | 0.0021% / 0.07% |
| own size q75 | torchvision | 82 | 9.7% / 62% |
| own size q95, 4:4:4 | both | 0 | 0 |

ViT input patches and DSv4.1 tower output vs the CPU path:

| Set | GPU path | Patches: max abs (levels) / elements differing | Tower: rel-L2 mean / max, min cosine |
|---|---|---|---|
| MMMU PNG | PIL + GPU resize (`=1`) | 0.016 (2) / 1.25% | 1.51% / 2.25%, 0.99968 |
| MMMU JPEG q95 | `nvjpeg_fancy` + GPU resize (default) | 0.016 (2) / 1.25% | 1.58% / 3.50%, 0.99932 |
| MMMU JPEG q95 | torchvision nvJPEG + GPU resize (rejected) | 0.51 (65) / 11.8% | 5.33% / 23.0%, 0.973 |
| 1080p q95 | `nvjpeg_fancy` + GPU resize (default) | 0.023 (3) / 0.70% | 1.88% / 3.46%, 0.99946 |
| noise floor: CPU patches, 1.25% of elements moved one level at random | | | 3.4-4.8% / 7.3-8.7%, 0.996-0.997 |

Cost per image (host wall clock; `materialize_image_gpu` by CUPTI):

| Image | CPU path total | nvJPEG decode | `materialize_image_gpu` | GPU path total |
|---|---|---|---|---|
| 1920x1080 JPEG | 8.42 ms | 1.20 ms | 0.41 ms | 1.65 ms |
| 276x269 JPEG | 0.99 ms | 0.31 ms | 0.08 ms | 0.45 ms |
| 1920x2560 JPEG | 27.46 ms | 4.76 ms | 0.58 ms | 4.84 ms |

Encoder embedding parity (R4 §7, first 16 images per set):

- Pipelined vs unpipelined, same preprocessing mode: bitwise equal (16/16, every set). Pipelining changes no output.
- Encoder vs colocated serving: bitwise equal in every mode (CPU, default, `=1`). Both sides share `gpu_preprocessing_mode()`.
- New default vs the stack's default: bitwise for PNG (unchanged path); 1.9-2.2% relative L2 for JPEG and 1080p.
- nvImageCodec release bug (commit 19): before the fix, dropping the decoded tensor with work queued gave an illegal address
  on B300. The regression test fails 3/3 before the fix and passes 3/3 after (R4 §2.1).

## 7. What other frameworks do (R4 §1)

Read only, nothing run. DeepInfer `68f0edb`, vLLM `ca91696c6b`, TensorRT-LLM `2bcdb919ea`, TokenSpeed `f1caf1f42`.

| Engine | JPEG decode | Resize / normalize / patchify | Host work vs GPU encode | Encoder batching |
|---|---|---|---|---|
| DeepInfer | PIL, CPU, forked worker process | PIL resize on CPU; pad + normalize + patchify on GPU (TileLang) | worker processes; prefill scheduled once pixels are ready; H2D on a copy stream | all images in the prefill chunk, one varlen ViT call |
| vLLM | PIL or torchcodec, CPU, 8-thread pool | V4.1: CPU resize / patchify, normalize on GPU | API-server processes separate from EngineCore; 2 batches in flight, event-guarded pinned buffers | scheduler packs items up to the encoder budget; optional encoder CUDA graphs |
| TensorRT-LLM | PIL or torchvision, CPU | V4.1: all CPU | frontend processes; encoder executor keeps 2 batches in flight on its own stream | greedy batches up to 16384 tokens; V4.1 not supported for encoder disaggregation |
| TokenSpeed | in its Rust gateway, decoder unknown | engine receives normalized patches | shm → pinned → async H2D; forward thread; encode server polls a CUDA event | token-budget packing (V4.1 16384) |
| SGLang stack | PIL, CPU | Rust CPU; opt-in GPU resize | one batch at a time, forward on the event loop | up to 8 requests, packed varlen ViT |
| SGLang pipeline | nvJPEG (nvImageCodec, fancy upsampling) for JPEG | V4.1 JPEG: GPU resize / pad / normalize / patchify | forward thread, pinned D2H with an event, 3 batches in flight | unchanged |

None of the four engines decodes images with nvJPEG, nvImageCodec or DALI. All four keep host preprocessing off the
thread that drives the GPU, and keep about two batches in flight. DeepInfer's release has no VE server. Its deployment
doc describes one VE per GPU, with each image routed to the GPU that has the fewest outstanding patches (R4 §1, R2 §1).

## 8. Caveats

- **nvImageCodec is not in the image.** `nvidia-nvimgcodec-cu13` (0.10.1.12) was pip-installed into `/tmp/rom/nvimg` and put
  on `PYTHONPATH`. It is not a dependency of `sglang`. Without it, the mode is `cpu` and the pipeline's JPEG gains do not
  apply. torchvision's nvJPEG is not an acceptable fallback (§6.3) (R4 §9).
- **Host load noise.** The box ran other users' jobs throughout. Load was 50-300 on 240 cores for R4's serving jobs and
  8-16 for R3's. Single concurrency levels stalled for seconds in every tree. Peaks (max over 7 levels, 2 rounds) hold up;
  p99 cells marked * do not. The stack measured 110.9 img/s on the quiet host (R3) and 106.5 on the busy one (R4). One
  exploratory pipeline arm collapsed to 24-58 img/s and did not reproduce in two reruns (237, 233) (R4 §9).
- **Kimi K3 / K3.1 are not validated end to end.** Only the vision shards are on the box. Kimi is validated at tower level
  (parity, latency, graph runner) (R1 §8).
- **The fork DeepGEMM wheel is not published.** The DSv4.1 fused-linear numbers need a local build of DeepGEMM-sgl
  `865435b`. The pinned 0.2.9 wheel gets everything else. The fork adds 7-8% to the tower from 4 images up and 0-2% at
  serving level (R1 §9.2, R3 §9).
- **GPU 3 is excluded.** It has been stuck at its 1095 MHz base clock since a cancelled ncu job, and timings there were 1.6x
  slow. No number in this file comes from it (R1 §9.8).
- **Main baselines differ by section.** Tower times (§3) use main `e2819c2a2f`. The DSv4.1 in-process and serving baselines
  (§3, §4) use main `79969d18d0`; the serving baseline also adds the one commit that lets V4.1 run `--encoder-only`.
- **EPD validation ran on `epd-deepinfer-align` (main `291fbfccf2`), not on this head.** DSv4.1 colocated greedy output is
  not reproducible across restarts, so bitwise EPD parity cannot be shown for V4.1 (R2 §5.3).
- **Serving workload.** Each request carries one image, and the client runs on the same host (R3 §9, R4 §9).
- Overlap is single-rank only. TP followers and the global embedding cache keep depth 1. With Mooncake `keep_on_gpu`, the
  overlap is partial and was not measured (R4 §9).
