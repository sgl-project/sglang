# Vision attention refactor: performance results

Temporary file for review. Delete before merging.

## Setup

- **Hardware:** B300 (SM103), one GPU per run. Every run was checked to reach full clocks (2032 MHz).
- **Inputs:** real checkpoint weights and the first 1, 4 and 16 MMMU-Pro images.
- **Timing:** median of `flashinfer.testing.utils.bench_gpu_time_with_cupti(fn, use_cuda_graph=True, cold_l2_cache=True)`. Host-side preparation (position ids, cos/sin tables, `cu_seqlens`) happens before capture, so the numbers are GPU time for the tower forward. The prepared forward's output is bitwise equal to the public forward.
- **Wheels:**
  - **pinned:** `sgl-deep-gemm==0.2.9`, what SGLang ships today.
  - **fork:** a DeepGEMM build that exports `deep_gemm.experimental`, from sgl-project/DeepGEMM branch `export-experimental`.

```python
import statistics
from flashinfer.testing.utils import bench_gpu_time_with_cupti

def bench_ms(fn):
    return statistics.median(
        bench_gpu_time_with_cupti(fn, use_cuda_graph=True, cold_l2_cache=True)
    )

inp = tower.prepare(pixel_values, grid_thw)   # host prep, outside the graph
t_ms = bench_ms(lambda: tower.hoisted(inp))
```

## Tower GPU time, main vs this branch (ms)

| Model | Wheel | 1 image | 4 images | 16 images |
|---|---|---|---|---|
| DeepSeek V4.1 Flash | pinned | 6.58 → 2.42 (2.7×) | 32.17 → 10.73 (3.0×) | 163.9 → 64.95 (2.5×) |
| DeepSeek V4.1 Flash | fork | 6.58 → 2.45 (2.7×) | 32.17 → 9.88 (3.3×) | 163.9 → 60.59 (2.7×) |
| Qwen3.8-27B | either | 1.61 → 1.44 (−10%) | 8.51 → 7.13 (−16%) | 104.5 → 94.3 (−10%) |
| GLM-5.3-Flash | either | 1.48 → 1.23 (−17%) | 10.51 → 9.51 (−10%) | 130.6 → 122.6 (−6%) |
| Kimi K3 / K3.1-Pro | either | 1.55 → 1.35 (−13%) | 8.39 → 8.05 (−4%) | 77.2 → 75.2 (−3%) |

- **Where the main numbers come from:** the earlier refactor validation run, on the same GPU type and harness.
- **Branch numbers:** the median of two rounds on two GPUs.
- **Wheel dependence:** Qwen, GLM and Kimi don't use DeepGEMM in the tower, so their numbers are the same on both wheels.

## What changed per tower

| Model | Launches between QKV GEMM and attention, per layer | Images per tower call | Other changes |
|---|---|---|---|
| DeepSeek V4.1 | 21 → 1 | one at a time → packed | DeepGEMM fused linears (fork wheel); single-launch norms and SwiGLU (pinned wheel); aligner once per pack; host syncs in `get_image_feature` 80 → 0 at 16 images |
| Qwen3.8 | 3 → 1 | packed (unchanged) | |
| GLM-5.3 | 3 → 1 | packed (unchanged) | |
| Kimi K3 | 1 → 1 | packed (unchanged) | Private attention stack deleted (about 370 lines); on H100 and B200 the attention moves from a per-image SDPA loop to FA3 or FA4 |

DeepSeek V4.1 kernel launches per image: 877 → 214 with the fork wheel, 310 with the pinned wheel.

## Accuracy

- **Tower parity:**
  - Qwen, GLM and Kimi outputs are bitwise identical to the refactor-only tree.
  - Qwen is also bitwise identical to main.
  - DeepSeek V4.1 is as close to an fp32 copy of the tower as main is, or closer (relative L2 about 2.5e-2 at 16 images for both).
- **MMMU-Pro** (sgl-eval 0.1.3, 200 examples, two sampled runs per arm). The scores are within run-to-run noise of about ±4 points.

| Model | main | branch |
|---|---|---|
| Qwen3.8-27B | 81.5 / 78.0 | 77.0 / 78.0 |
| GLM-5.3-Flash | 81.5 / 82.5 | 83.5 / 77.0 |
| DeepSeek V4.1 Flash | 78.0 / 77.0 | 76.5 / 80.0 |

- **Kimi K3:** checked at tower level only. The full checkpoint is not on the test box.

## Remaining time per tower

- **DeepSeek V4.1, fork wheel, one image:**

  | Op | Share of tower time |
  |---|---|
  | FA4 attention | 26% |
  | Three DeepGEMM fused GEMMs | 51% |
  | QKV GEMM | 12% |
  | RoPE | 6% |
  | Everything else | 5% |

  At 16 images, attention is 52%.
- **Qwen and GLM:** FA4 is about 59% and near its bound for these shapes. The rest is the MLP, LayerNorms, unfused residual adds, and GLM's CPU position-id loop.
- **Kimi:** the MLP, and position-embedding interpolation (about 7%).

## Encoder CUDA graph estimate (not implemented)

Share of a single eager tower call spent in launch gaps:

| Model | 1 image | 4 or 16 images |
|---|---|---|
| DeepSeek V4.1 | 28% | 0–3% |
| Qwen3.8 | 56% | 0–3% |
| GLM-5.3 | 75% | 0–3% |
| Kimi K3 | 69% | 0–3% (already graphed) |

A graph would save about 2–6 ms per single-image request. It would need token-count bucketing and padding across the four towers.
