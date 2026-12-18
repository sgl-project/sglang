# Ergo AgentX on VR: release rv2

`ergo-rel-rv2` is the code for the second VR release. Every rv2 release point below runs from this branch's
image and `agg-variants.yaml` in this directory, with no overlays or mounts.

## What the branch holds

| Part | Content |
|---|---|
| Base | `nvidia/ergo-optimization` b8d2b216b9 = the PR #2019 image source: ergo-rel-vy 182cf847d8, a license-only commit, and the image build (DeepGEMM d66c3ad + patches 0001-0004 in `/dg`) |
| Decode-step commits | 182cf847d8..0a842dbf0b of `vramd-kern-wf` (19 commits). Each one adds a knob and every knob is default off. The CC 20, 24, 28, 48, 64 (`c64_s3g`) and 80 points turn on the S3G set. Python tree = that branch tip + the license commit's comment/header changes, nothing else |
| DeepGEMM 0005 | `docker/ergo/deepgemm/dg-0.2.9/0005-mega-moe-small-m-gc-evict-ld0.patch`: small-M bits 9, 6, 13 (evict-first weights), 12 (`comm_ld0`), plus `DG_MEGA_MOE_EVICT_FIRST_MAX_TOKENS` and `DG_MEGA_MOE_SMALL_M_BLOCK_M`, all default off. Same code as the measured DeepGEMM fb9733a; only comments differ (internal names removed). Also on GitLab `liqiangl/DeepGEMM` branch `ergo-rv2-0005` |
| Host-KV NUMA hook | `docker/ergo/l1_interleave/sitecustomize.py`, installed at `/opt/ergo/l1_interleave` and first on the image's default `PYTHONPATH`. It does nothing unless `HOSTMEM_L1_INTERLEAVE` is set. Its code is byte-identical to the hook the CC 64 / 80 / 96 / 160 points ran with |

## Points

M tok/$ = tok/s/GPU x 3600 / $3.61 per GPU-hour / 1e6. x = P90 interactivity (tok/s/user). All points use the official
Ergo precision policy (BF16 Q, FP8 global KV, BF16 SWA and draft KV).

| CC | Override | x | tok/s/GPU | M tok/$ | TTFT p90 (s) | E2E p90 (s) | Measured on | Code used | Gate |
|---|---|---|---|---|---|---|---|---|---|
| 2 | `override_tep4_c2` | 607.7 | 7,710 | 7.69 | 0.73 | 8.42 | Rhea 311943 | vy afeb23c7a7 (no rv2-only code) | gated |
| 20 | `override_tp8_hicache_c20` | 480.4 | 19,733 | 19.68 | 0.28 | 4.69 | Hecate 1659959 | S3G + C1 | gated (gate_kc_rv2) |
| 24 | `override_tp8_hicache_c24` | 450.6 | 24,663 | 24.59 | 0.31 | 4.97 | Hecate 1659213 | S3G + C1 | gated (gate_kc_rv2) |
| 28 | `override_tp8_hicache_c28` | 399.3 | 28,174 | 28.10 | 0.22 | 5.14 | Hecate 1659960 | S3G + C1 | gated (gate_kc_rv2) |
| 48 | `override_tp8_hicache_c48` | 343.8 | 47,200 | 47.07 | 0.44 | 6.55 | Hecate 1659214 | S3G + C1 | gated (gate_kc_rv2) |
| 64 | `override_tp8_hicache_c64` | 230.3 | 62,620 | 62.45 | 0.49 | 8.73 | Hecate 1653746 | vy 182cf847d8 + l1_interleave | gated; superseded by `c64_s3g` |
| 64 | `override_tp8_hicache_c64_s3g` | 235.1 | 62,997 | 62.82 | 0.47 | 8.38 | Hecate 1660186 | S3G + C1 + l1_interleave | gated (gate_kc_rv2) |
| 74 | `override_tp8_hicache_c74` | 212.2 | 68,453 | 68.26 | 0.71 | 10.11 | Hecate 1661324 | S3G + C1 + l1_interleave (run on the rv2 image) | gated (gate_kc_rv2) |
| 80 | `override_tp8_hicache_c80` | 195.6 | 72,713 | 72.51 | 0.83 | 10.67 | Hecate 1660191 | S3G + C1 + l1_interleave | gated (gate_kc_rv2) |
| 96 | `override_tp8_hicache_c96` | 168.2 | 80,247 | 80.03 | 1.19 | 12.34 | Hecate 1656004 | vy 182cf847d8 + l1_interleave | gated |
| 96 | `override_tp8_hicache_c96_m96` | 166.0 | 80,226 | 80.00 | 0.74 | 12.56 | Hecate 1653742 | vy 182cf847d8, Tier-1 set | gated (gate_b6t1) |
| 160 | `override_tp8_hicache_c160` | 102.5 | 111,361 | 111.05 | 3.28 | 21.54 | Hecate 342016 (jhinkle-1) | vy 182cf847d8 + l1_interleave | gated |
| 168 | `override_tp8_hicache_c168_t1` | 92.5 | 115,352 | 115.03 | 2.88 | 22.30 | Hecate 344112 (jhinkle-1) | vy 182cf847d8 + l1_interleave, Tier-1 set | gated (Q3-Q5 gates) |

Release set (8 points): CC 2, 20, 24, 48, 64 (`c64_s3g`), 74, 96 (`c96_m96`) and 168 (`c168_t1`). The other overrides
(CC 28, 64 `c64`, 80, 96 `c96`, 160) stay in the file as reproducible alternates.
Tier-1 set = GC-MoE LL 160 (`SGLANG_OPT_ERGO_GCMOE` 160, fence mode 2), NVLink logits / draft-vocab gather sized to 672
verify rows, `SGLANG_OPT_DSPARK_COMMIT_PROJ_GREEN` (24 SMs) and `SGLANG_OPT_RELEASE_PREFILL_SWA`. The vy runs mounted
DeepGEMM 83e3554 at `/dg`; its tree equals sgl-deep-gemm d66c3ad + patches 0001-0004, which this image carries (0005's
bits stay off unless `SGLANG_OPT_ERGO_MEGA_MOE_SMALL_M` sets them; these points use 19).

S3G = sglang 182cf847d8..d1bc61c645 knobs (the measured runs used overlay d1bc61c645; it differs from this branch's
python only by license/docs text and the default-off `SGLANG_OPT_ERGO_QKV_GEMM_EPILOGUE_MAX_M`, unset in every point).
C1 = DeepGEMM 0005 small-M bits 12819 + `DG_MEGA_MOE_EVICT_FIRST_MAX_TOKENS` 256 + `DG_MEGA_MOE_SMALL_M_BLOCK_M` 32.
gate_kc_rv2 = the S3G + C1 stack on the rv2 image (CC 48 server, real AL): GSM8K 1273/1319 = 0.9651 (threshold 0.965),
real AL 4.0745 vs golden 4.07, precision policy check PASS. A GSM8K-only repeat on the same image and server
gave 1276/1319 = 0.9674; pooled 2549/2638 = 0.9663.

How each override was made: the point's srt-slurm lock (what ran), minus keys that only describe the cluster or the
harness, laid over PR #2019's current base. The removed keys are cache directories, `PYTHONPATH`, sbatch
deadline/exclude, node guard setup scripts, served model name, draft path, and `SGLANG_SIMULATE_ACC_*`. A check merges
base + override and compares the result with each lock: env and args are equal for all ten overrides. The CC 2
override sets `stream-interval: 1` because the current base sets 20 and the measured CC 2 server used SGLang's default.

## Running a point

1. Build the image from `docker/Dockerfile`. Then pin its digest in the InferenceMAX entry; it replaces the PR #2019
   image `lmsysorg/sglang:ergo-optimization-b8d2b21`.
2. Copy the overrides into `ergo/sglang/vr200-fp4/agentx/agg-variants.yaml`. Its base is the same as this file's.
3. Add search-space entries:

```yaml
      - spec-decoding: draft_model
        kv-offloading: none
        conc-list: [2]
        srt-recipe: agg-variants.yaml:override_tep4_c2
        worker: { num-worker: 1, gpus-per-worker: 4, tp: 4, ep: 4, dp-attn: false }
      - spec-decoding: draft_model
        kv-offloading: dram
        conc-list: [20]
        srt-recipe: agg-variants.yaml:override_tp8_hicache_c20
        worker: { num-worker: 1, gpus-per-worker: 8, tp: 8, ep: 8, dp-attn: false }
      - spec-decoding: draft_model
        kv-offloading: dram
        conc-list: [24]
        srt-recipe: agg-variants.yaml:override_tp8_hicache_c24
        worker: { num-worker: 1, gpus-per-worker: 8, tp: 8, ep: 8, dp-attn: false }
      - spec-decoding: draft_model
        kv-offloading: dram
        conc-list: [28]
        srt-recipe: agg-variants.yaml:override_tp8_hicache_c28
        worker: { num-worker: 1, gpus-per-worker: 8, tp: 8, ep: 8, dp-attn: false }
      - spec-decoding: draft_model
        kv-offloading: dram
        conc-list: [48]
        srt-recipe: agg-variants.yaml:override_tp8_hicache_c48
        worker: { num-worker: 1, gpus-per-worker: 8, tp: 8, ep: 8, dp-attn: false }
      - spec-decoding: draft_model
        kv-offloading: dram
        conc-list: [64]
        srt-recipe: agg-variants.yaml:override_tp8_hicache_c64_s3g
        worker: { num-worker: 1, gpus-per-worker: 8, tp: 8, ep: 8, dp-attn: false }
      - spec-decoding: draft_model
        kv-offloading: dram
        conc-list: [80]
        srt-recipe: agg-variants.yaml:override_tp8_hicache_c80
        worker: { num-worker: 1, gpus-per-worker: 8, tp: 8, ep: 8, dp-attn: false }
      - spec-decoding: draft_model
        kv-offloading: dram
        conc-list: [96]
        srt-recipe: agg-variants.yaml:override_tp8_hicache_c96
        worker: { num-worker: 1, gpus-per-worker: 8, tp: 8, ep: 8, dp-attn: false }
      - spec-decoding: draft_model
        kv-offloading: dram
        conc-list: [160]
        srt-recipe: agg-variants.yaml:override_tp8_hicache_c160
        worker: { num-worker: 1, gpus-per-worker: 8, tp: 8, ep: 8, dp-attn: false }
      - spec-decoding: draft_model
        kv-offloading: dram
        conc-list: [74]
        srt-recipe: agg-variants.yaml:override_tp8_hicache_c74
        worker: { num-worker: 1, gpus-per-worker: 8, tp: 8, ep: 8, dp-attn: false }
      - spec-decoding: draft_model
        kv-offloading: dram
        conc-list: [96]
        srt-recipe: agg-variants.yaml:override_tp8_hicache_c96_m96
        worker: { num-worker: 1, gpus-per-worker: 8, tp: 8, ep: 8, dp-attn: false }
      - spec-decoding: draft_model
        kv-offloading: dram
        conc-list: [168]
        srt-recipe: agg-variants.yaml:override_tp8_hicache_c168_t1
        worker: { num-worker: 1, gpus-per-worker: 8, tp: 8, ep: 8, dp-attn: false }
```

The InferenceX synthetic-acceptance wrapper sets the forced acceptance length. Most points were measured at golden AL
4.07; CC 96 (`c96_m96`), 160 and 168 (block 6) were measured at 3.96.

## Status

- Gates: CC 2, 64 (`c64`), 96 and 160 passed their gates on the code they ran. The S3G + C1 points (CC 20, 24, 28, 48,
  64 `c64_s3g`, 74, 80) are covered by gate_kc_rv2, run on the rv2 image itself. CC 96 `c96_m96` (block 6 + Tier-1) is
  covered by gate_b6t1 (GSM8K 1281/1319 = 0.9712, real AL 3.986 vs golden 3.96); CC 168 `c168_t1` by the Q3-Q5 gates
  (GSM8K 0.9727).
- Reruns on the rv2 image (registry digest sha256:75eefb17..., recipes from this file, no overlays or mounts), change
  vs the measured point. The first six used f692da6273's file, the last five 84fba8a111's (same image):

  | CC | Override | x | tok/s/GPU | TTFT p90 | E2E p90 |
  |---|---|---|---|---|---|
  | 2 | `c2` | 601.9 (-1.0 %) | 7,638 (-0.9 %) | 1.10 s (+51 %) | 9.04 s (+7.4 %) |
  | 2 | `c2` (repeat) | 606.9 (-0.1 %) | 7,525 (-2.4 %) | 0.755 s (+3.6 %) | 8.58 s (+2.0 %) |
  | 20 | `c20` | 478.4 (-0.4 %) | 19,636 (-0.5 %) | 0.281 s (-1.3 %) | 4.65 s (-0.9 %) |
  | 24 | `c24` | 441.0 (-2.1 %) | 24,599 (-0.3 %) | 0.34 s (+7 %) | 5.00 s (+0.7 %) |
  | 28 | `c28` | 398.2 (-0.3 %) | 28,131 (-0.2 %) | 0.226 s (+2.3 %) | 5.18 s (+0.7 %) |
  | 48 | `c48` | 339.3 (-1.3 %) | 47,121 (-0.2 %) | 0.43 s (-2 %) | 6.55 s (0.0 %) |
  | 48 | `c48` (2nd run) | 343.2 (-0.2 %) | 47,113 (-0.2 %) | 0.448 s (+2.6 %) | not read |
  | 64 | `c64` | 223.9 (-2.8 %) | 62,345 (-0.4 %) | 0.53 s (+9 %) | 9.20 s (+5.4 %) |
  | 64 | `c64_s3g` | 234.9 (-0.1 %) | 62,886 (-0.2 %) | 0.463 s (-2.1 %) | 8.44 s (+0.7 %) |
  | 80 | `c80` (R) | 194.0 (-0.8 %) | 72,603 (-0.2 %) | 0.866 s (+4.1 %) | 10.75 s (+0.8 %) |
  | 96 | `c96` | 166.8 (-0.8 %) | 80,176 (-0.1 %) | 1.32 s (+11 %) | 12.60 s (+2.1 %) |
  | 160 | `c160` | 104.5 (+2.0 %) | 112,016 (+0.6 %) | 3.14 s (-4 %) | 20.98 s (-2.6 %) |

  Every override reproduces tok/s/GPU within 2.4 % and x within 2.8 %. (R) = the run finished its window but its result
  export hit a file-quota error; numbers recomputed from its per-request records with the official aggregation (method
  checked against two exported runs to 0.001 %). The first CC 2 rerun's TTFT p90 is arrival-collision variance at MRR 1
  (11-13 % of requests wait for the other conversation; TTFT p90 of the requests that do not wait is 0.27 s in every
  run), as the repeat shows.
- The three points added after the reruns above:
  - CC 74 `c74`: measured on the rv2 image itself (alias ergo-vr-rv2-f692da6273-reg = registry digest
    sha256:75eefb17..., Hecate 1661324) with no code mounts and no `PYTHONPATH`; base + override equals its lock, so that
    run is its reproduction (no rerun).
  - CC 96 `c96_m96`: rerun on the rv2 image pending (Rhea job 363651).
  - CC 168 `c168_t1`: rerun on the rv2 image pending (Rhea job 363652).

  Checks run for `c96_m96` and `c168_t1`, which were measured on vy 182cf847d8 (12-18):
  - Base + override env/args equal each point's lock (checked for all 13 overrides).
  - Every SGLang and DeepGEMM env key in both locks is read by this branch's python or DeepGEMM 0001-0005, except
    `SGLANG_OPT_ERGO_ROUTER_EARLY_TRIGGER` and `SGLANG_DSPARK_DRAFT_KV_WINDOW`, which neither vy 182cf847d8 nor this
    branch reads (the `c160` and `c80` overrides carry them too).
  - DeepGEMM: the measured runs mounted 83e3554 at `/dg`; its tree (cc0d7029e287) equals d66c3ad + this branch's
    patches 0001-0004 applied with `git am`. The image adds 0005, whose bits these points leave off (MegaMoE small-M 19,
    no `DG_MEGA_MOE_*` keys).
  - Every knob rv2 adds to `environ.py` defaults to off (False / 0), except `SGLANG_OPT_ERGO_QKV_GEMM_EPILOGUE_MAX_M`
    (16), whose default keeps the previous epilogue table. No rv2 commit reads the environment anywhere else. The
    l1_interleave hook returns at once when `HOSTMEM_L1_INTERLEAVE` is unset (`c96_m96` leaves it unset).
  - Siblings on the rv2 image: `c96` (the same vy Tier-1 set: GC-MoE 160, `COMMIT_PROJ_GREEN` 24 SMs,
    `RELEASE_PREFILL_SWA`, 672-row gathers; only MRR / PDI / chunk / host pool differ) reran at tok/s/GPU -0.1 %
    (x -0.8 %), and `c160` at +0.6 % (x +2.0 %), in the table above.
  - The Tier-1 keys also run on the rv2 image in `c74` and in gate_kc_rv2's server (the CC 48 keys).
