# CI performance guards and baselines

## Metric and failure contracts

Every generated testcase must report finite, positive E2E, including cases with
`run_perf_check=False`. Missing request records, absent performance logs and
missing/invalid E2E fail CI. `run_perf_check=False` disables stage/step and
memory checks, not the request's E2E threshold guard. Baseline generation still
requires valid E2E but skips baseline comparisons. Explicit GT generation skips
validation.

A performance failure stops the testcase's remaining repeated requests and
subsequent checks for that attempt. Each CI job shares at most three pytest
retries across parametrized cases and standalone files. Only failed items
rerun. The first run of each file or group does not consume a retry.
Exhausting the budget still fails CI; missing metrics and exceeded thresholds
are never treated as passing. Consistency failures remain non-retryable.
Retryable infrastructure failures use the same budget.
Valid failed measurements are recorded
before threshold validation; realtime chunk and memory guards remain enabled
according to their existing configuration.

## B200 runner baselines

`b200.json` keeps the existing Verda references as its defaults. Its
`runner_overrides` map applies metric overrides by the GitHub `RUNNER_NAME`
prefix. DeepInfra runners (`b200-di*`) use separate E2E references for the two
cases below; unknown runners keep the defaults. Loading, stage/step and memory
references, other cases, and the 25% E2E tolerance are unchanged.

| Case | Default E2E (ms) | DeepInfra E2E (ms) |
| --- | ---: | ---: |
| `flux1_modelopt_nvfp4_t2i` | 836.71 | 1334.16 |
| `qwen_image_2512_modelopt_nvfp4_t2i` | 9650.06 | 16126.87 |

The pool mismatch was observed in [B200 CI job 103856482654](https://github.com/sgl-project/sglang/actions/runs/34805428031/job/103856482654).
The DeepInfra references are the medians of three unprofiled, warmed requests
using the CI case configuration at commit
`9b7e11f32b88d4c1bfd9cf44550a30a702dd9df8`:
Flux: 1367.47, 1327.48, 1334.16 ms; Qwen: 16126.87, 16806.36, 15240.80 ms.
The matching Verda measurements were 811.26, 771.97, 783.31 ms and
9169.16, 9045.49, 9071.78 ms, respectively. These calibrate the runner pools;
they do not establish a model-level root cause for the difference.

When refreshing a pool-specific reference, update its `runner_overrides` entry,
not the shared `scenarios` entry. The baseline generation script writes shared
scenarios; use a separate `--out` file when collecting pool-specific candidates.

### Cirrascale historical CI reference

`b200-cirrascale1-0123` has separate E2E references of 1574.32 ms for
`flux1_modelopt_nvfp4_t2i` and 17742.04 ms for
`qwen_image_2512_modelopt_nvfp4_t2i`. The measured Cirrascale 3 and Cirrascale 4
runners below also have separate references, and `b200-cirrascale1-4567` reuses
the `1-0123` references. Cirrascale 2 joins the pool below. Other Cirrascale
runners retain the defaults until calibrated.

The Cirrascale 1, 3 and 4 hosts match on CPU, memory, kernel, driver, VBIOS,
power limit and GPU settings, and their per-step denoise timings agree, so these
are samples of one pool. Runners in this pool share pool references instead of
per-runner minimums.

Historical jobs on `1-0123`, all using driver 580.126.20, already recorded
the slower timings before this PR's changes, with unchanged B200 case definitions:

| PR / CI job | Flux1 E2E (ms) | Qwen2512 E2E (ms) |
| --- | ---: | ---: |
| [#39021](https://github.com/sgl-project/sglang/actions/runs/34594936520/job/103248571918) | 1772.69 | 17836.93 |
| [#38782](https://github.com/sgl-project/sglang/actions/runs/34595934993/job/103251774792) | 2617.81 | 17742.04 |
| [#39022](https://github.com/sgl-project/sglang/actions/runs/34670636885/job/103506632867) | 1574.32 | 38392.34 |
| [#39291](https://github.com/sgl-project/sglang/actions/runs/34750152864/job/103707842024) | 3942.31 | 19846.93 |

Use the minimum observed E2E for each case, not the noisy maximum or a median
inflated by slow runs. The existing 25% tolerance yields limits of 1967.90 ms
and 22177.55 ms. Large transient slowdowns must still fail and use the bounded
failed-item retry policy. Historical green jobs did not enforce the new E2E
guard; their recorded timings, not their green status, support these references.
This does not identify the underlying host/GPU contention mechanism. Loading,
other metrics, other cases, and other runner references remain unchanged.

### Cirrascale 1-4567 historical CI references

The table above covers `1-0123` only. `b200-cirrascale1-4567` records the
following, with per-step denoise times in parentheses:

| Scheduled CI job | Guarded | Flux1 E2E (ms) | Qwen2512 E2E (ms) |
| --- | --- | ---: | ---: |
| [Scheduled run 147481](https://github.com/sgl-project/sglang/actions/runs/33623166945/job/100224824072) | no | 2724.78 (198.8) | 17680.41 (345.2) |
| [Scheduled run 150509](https://github.com/sgl-project/sglang/actions/runs/34115218765/job/101720507304) | no | 3131.84 (264.1) | 18510.99 (353.9) |
| [Scheduled run 151465](https://github.com/sgl-project/sglang/actions/runs/34289320660/job/102278182901) | no | 3263.42 (226.8) | 17541.47 (343.3) |
| [Scheduled run 159386](https://github.com/sgl-project/sglang/actions/runs/35507027720/job/106068520455) | no | 2965.27 (238.5) | 18190.91 (356.2) |
| [Scheduled run 166143](https://github.com/sgl-project/sglang/actions/runs/36939300008/job/110626917110) | yes | 1382.58 (96.1) | 17866.72 (346.4) |

The guarded row is the minimum of seven attempts. Qwen2512 matches the `1-0123`
reference in every job, and Flux1 in the guarded job.

### Cirrascale 3 historical CI references

Match `b200-cirrascale3-0123` and `b200-cirrascale3-4567` separately; other
runners reuse them only under the pool rule above. Their two NVFP4 case
definitions, sampling configuration and model implementations are unchanged in
the historical comparisons below. These are warmed request timings, not model
download or load times. The independent PRs did not include this PR's E2E guard
changes.

| PR / CI job | Runner suffix | Flux1 E2E (ms) | Qwen2512 E2E (ms) |
| --- | --- | ---: | ---: |
| [#40265](https://github.com/sgl-project/sglang/actions/runs/35437052621/job/105881489389) | `3-0123` | 1470.24 | 35377.30 |
| [#39206, earlier head](https://github.com/sgl-project/sglang/actions/runs/35433818034/job/105873136034) | `3-0123` | 1471.59 | 17894.49 |
| [#40293](https://github.com/sgl-project/sglang/actions/runs/35433914839/job/105879952157) | `3-4567` | 1547.77 | 17346.65 |
| [#39983](https://github.com/sgl-project/sglang/actions/runs/35448201646/job/105999591501) | `3-4567` | 1471.19 | 18294.78 |
| [#40374](https://github.com/sgl-project/sglang/actions/runs/35465121078/job/105956031846) | `3-4567` | 1500.43 | 18433.93 |

The earlier #39206 row uses the minimum of its seven attempts, not their noisy
maximum. Apply the same minimum-observed rule per runner across these records:
1470.24 / 17894.49 ms for `3-0123`, and 1471.19 / 17346.65 ms for `3-4567`.
Keep the 25% tolerance and all other metrics unchanged. In particular, the
35-second historical Qwen outlier still fails; it is not a new reference.
These records establish a pre-existing runner-specific mismatch with the Verda
reference, not the underlying cause of contention or a claim that all runs pass.

### Cirrascale 4 historical CI references

Match `b200-cirrascale4-0123` and `b200-cirrascale4-4567` separately, as for
Cirrascale 3. Without an override both fell back to the Verda defaults, and all
nine `multimodal-gen-test-1-b200` jobs they ran in the scheduled PR Test Base
runs from 2026-09-21 to 2026-10-02 failed on these two cases.

| Scheduled CI job | Runner suffix | Flux1 E2E (ms) | Qwen2512 E2E (ms) |
| --- | --- | ---: | ---: |
| [Scheduled run 161447](https://github.com/sgl-project/sglang/actions/runs/35853030052/job/107178181060) | `4-0123` | 1411.71 | 17338.23 |
| [Scheduled run 163197](https://github.com/sgl-project/sglang/actions/runs/36278567509/job/108505988531) | `4-0123` | 1390.18 | 17367.66 |
| [Scheduled run 161023, attempt 2](https://github.com/sgl-project/sglang/actions/runs/35796057792/job/107010103099) | `4-4567` | 1446.10 | 17501.32 |
| [Scheduled run 163409](https://github.com/sgl-project/sglang/actions/runs/36314828013/job/108607491880) | `4-4567` | 1400.67 | 16861.20 |
| [Scheduled run 164463](https://github.com/sgl-project/sglang/actions/runs/36560152577/job/109378949066) | `4-4567` | 1448.28 | 17671.62 |
| [Scheduled run 165914](https://github.com/sgl-project/sglang/actions/runs/36853712190/job/110341259661) | `4-4567` | 1453.55 | 17824.04 |
| [Scheduled run 166397](https://github.com/sgl-project/sglang/actions/runs/36999593636/job/110814117153) | `4-0123` | 1448.82 | 17986.85 |
| [Scheduled run 166397, attempt 2](https://github.com/sgl-project/sglang/actions/runs/36999593636/job/110861969434) | `4-0123` | 1443.20 | 17770.64 |
| [Scheduled run 166590](https://github.com/sgl-project/sglang/actions/runs/37076235439/job/111066773459) | `4-4567` | 1477.44 | 19243.87 |

Each row is the minimum of the job's seven retried attempts, at most 6% below
the Cirrascale 3 references. Under the pool rule above each half reuses its
Cirrascale 3 counterpart: 1470.24 / 17894.49 ms for `4-0123`, and 1471.19 /
17346.65 ms for `4-4567`.

### Cirrascale 2 historical CI reference

`b200-cirrascale2` is one runner over all eight GPUs, with no `-0123`/`-4567`
suffix, so it matches the `b200-cirrascale2` prefix. It runs the same B200 and
driver (580.126.20) as Cirrascale 4, and its per-step denoise timings agree:

| CI job | Flux1 E2E (ms) | Flux1 step (ms) | Qwen2512 E2E (ms) | Qwen2512 step (ms) |
| --- | ---: | ---: | ---: | ---: |
| [PR #46926, `cirrascale2`](https://github.com/sgl-project/sglang/actions/runs/41712145442/job/126183089454) | 1169–1196 | 80.7–82.9 | 16136–16967 | 317.5–334.0 |
| [Scheduled, `cirrascale4-4567`](https://github.com/sgl-project/sglang/actions/runs/41624885463/job/125879877166) | 1194.61 | 82.9 | 17071.79 | 336.1 |

The `cirrascale2` row covers all seven attempts. Without an override, every one
failed both E2E guards against the Verda defaults (1045.89 / 12062.58 ms
limits). Under the pool rule above it reuses the `4-4567` references: 1471.19 /
17346.65 ms.

## H100 runner baselines

`h100.json` keeps its references as the defaults. Since 2026-11-02 the
`multimodal-gen-test-1-gpu` jobs run on the `h100-computable-d-*` and
`h100-computable-e-*` hosts instead of `h100-novita-*`. Those hosts start
servers and load weights more slowly, so the loading guard fails there for most
cases, on `main` as well as on PRs. Its `runner_overrides` give each of the two
pools its own loading and E2E references, keyed `h100-computable-d-` and
`h100-computable-e-` so that a future `h100-computable-dx` pool does not match.
Other runners keep the defaults.
Memory references and all tolerances are unchanged. Stage/step references keep
their defaults except for `ltx_2_3_hq_pipeline` on both pools and the
`computable-d` denoise references, all described below.

Scheduled PR Test Base runs, 2026-10-18 to 2026-11-06 (127 jobs; one `computable-d` job was still running):

| Pool | Jobs passed | Load / reference (median) | E2E / reference (median) |
| --- | ---: | ---: | ---: |
| `h100-novita` (to 11-02) | 98 / 100 | 1.03 | 0.97 |
| `h100-computable-e` | 8 / 15 | 1.34 | 0.98 |
| `h100-computable-d` | 0 / 11 | 1.67 | 1.06 |

The slowdown covers the whole server startup, not particular models. Median
time from `Starting server...` to the scheduler binding is 10 s on `novita`,
11 s on `computable-e` and 14 s on `computable-d`. From `Loading pipeline
modules...` to `All workers are ready` it is 13 s, 19 s and 21 s. Denoise steps
are not uniformly slower; the LTX HQ exception is described below.

### Calibration

Sources are the `multimodal-gen-test-1-gpu` jobs of scheduled runs
[41542824410](https://github.com/sgl-project/sglang/actions/runs/41542824410),
[41624885463](https://github.com/sgl-project/sglang/actions/runs/41624885463),
[41736410757](https://github.com/sgl-project/sglang/actions/runs/41736410757),
[41818760693](https://github.com/sgl-project/sglang/actions/runs/41818760693),
[41931046936](https://github.com/sgl-project/sglang/actions/runs/41931046936),
[42016279283](https://github.com/sgl-project/sglang/actions/runs/42016279283),
[42127018428](https://github.com/sgl-project/sglang/actions/runs/42127018428),
[42207797310](https://github.com/sgl-project/sglang/actions/runs/42207797310) and
[42309543238](https://github.com/sgl-project/sglang/actions/runs/42309543238):
27 jobs on 14 runners. Each case was measured in at least two jobs on each pool.

For each pool and case, the reference is the minimum `load_time_ms` or `e2e_ms`
over all attempts, the same minimum-observed rule used above. A reference is
only raised, and only when that minimum is more than 5% above the default, so
cases the pool runs normally keep the default guard. This gives 51 loading and
14 E2E overrides for `computable-d`, and 46 loading and 4 E2E overrides for
`computable-e`.

Leaving out one scheduled run at a time, calibrating on the rest and checking
the left-out jobs against the loading and E2E guards (with in-job retries): 11
of 12 `computable-d` jobs and 15 of 15 `computable-e` jobs pass, against 0 of
12 and 8 of 15 with the defaults.

`ltx_2_3_hq_pipeline` also gets per-pool denoise references (average, median,
steps 0-14 and `LTX2AVDenoisingStage`) by the same rule, from the same runs.
Its denoise is slower on both pools (minimum average 1183 ms on `computable-d`
and 996 ms on `computable-e`, against the 914 ms default), so after the E2E
override every `computable-d` attempt failed the denoise guard instead. Checked
against all guards on the 2026-11-07 to 11-09 PR runs, which are not in the
calibration set, 10 of 10 `computable-d` and 11 of 11 `computable-e` jobs pass,
against 0 of 10 and 10 of 11 without these references. Override maps such as
`stages_ms` and `denoise_step_ms` merge into the defaults, so unlisted stages
and steps keep their default references.

These references describe observed timings on each runner pool. Calibration
across different runs and source revisions does not by itself establish a host
cause or rule out a code regression. In particular, passing the adjusted LTX HQ
guard is not evidence that its denoise slowdown has been explained or fixed;
that requires controlled same-environment comparisons. On these pools a loading
regression must exceed the host's own minimum by 40% before it fails. When the
hosts are fixed or leave the pool, remove their entries.

### `computable-d` denoise references

`computable-d` also denoises more slowly than the other H100 pools. Median
over cases of `avg_denoise` / reference, per `multimodal-gen-test-1-gpu` job
(at least three cases), sampled from PR Test runs 2026-10-25 to 2026-11-18:

| Pool | Jobs | Denoise / reference (median) |
| --- | ---: | ---: |
| `h100-novita-host1`, `host3` (to 11-01) | 69 | 0.97 |
| `h100-novita-temp` | 16 | 0.97 |
| `h100-computable-e` | 107 | 0.97 |
| `h100-computable-d` | 54 | 1.09 |

On the same days and revisions every `computable-d` runner is slower (per-runner
medians 1.06 to 1.20), and the other pools stay at 0.97 throughout, so this is
treated as a pool property, as for loading above.

`computable-d` gets denoise references (average, median, sampled steps and
stages) and one more E2E reference by the same minimum-observed rule, from 64
`computable-d` jobs from 2026-11-02 to 2026-11-19 on eight runners. A reference is
raised only when the minimum is more than 5% above the current one and at least
one attempt exceeded the current limit, so metrics that never failed keep their
references. This raises 6 average, 7 median, 25 step, 24 stage and 1 E2E
reference across 18 cases.

Calibrating on the jobs before 2026-11-16 and checking the 18 later jobs against
all guards (any passing attempt counts, as with the retry policy): 16 of 18 pass,
against 8 of 18 with the current references. Leaving out one day at a time,
54 of 64 pass, against 30 of 64. Six of the ten that still fail ran on
`h100-computable-d-gpu-0`, the slowest runner, whose jobs denoise a median 11%
to 23% above the pool's minimum; the minimum rule leaves those runs failing
rather than widening the pool's references to cover them.

### Hunyuan3D shape denoising on `computable-e`

For `hunyuan3d_shape_gen`, the fastest measured 50-step shape denoising stage
across 84 single-H100 jobs on this pool (November 3–15, 2026) was
[1990.09 ms](https://github.com/sgl-project/sglang/actions/runs/41990846147/job/127122908135).
The existing 25% tolerance gives this stage a 2487.61 ms limit. The average,
median and sampled steps also guard the denoising loop. On 31 later jobs (November 16–20),
replaying the logged performance checks increased first-attempt passes from
3 to 16, and jobs with a passing attempt from 19 to 31.

### FastHunyuan VAE decode at `quality="exact"`

`fast_hunyuan_video` has a consistency golden, so its request runs at
`quality="exact"`. Since #50806, the Hunyuan VAE decoder runs the fused
GroupNorm+SiLU kernel only while its `VaeFastPathGate` is on, and the gate is off
at `exact`, because the fused kernel is not bit-identical to eager
`GroupNorm` → `SiLU`. `DecodingStage` went from about 3.5 s to about 5.3 s on
every H100 pool, while denoising did not change (#53413).

The shared E2E and `DecodingStage` references follow the calibration policy in
the file metadata: the maximum over 9 measurements in 7 `computable-e` jobs from
November 21–26, 2026, plus 5%. The maximum E2E was
[11273.92 ms](https://github.com/sgl-project/sglang/actions/runs/45330088512/job/138229283688),
giving 11837.62 ms. The maximum decode was
[5314.89 ms](https://github.com/sgl-project/sglang/actions/runs/45788354474/job/139809952138),
giving 5580.63 ms. Replaying the logged checks of 8 `computable-d` jobs from
November 20–26 raises the jobs with a passing attempt from 2 to 8. All 7
`computable-e` jobs pass under both the old and the new references. No
`runner_overrides` entry is needed.

## Initial loading references

The initial H100 loading references cover 28 cases with at least three distinct
CI runs whose maximum/minimum startup-time ratio is at most 1.25. Each reference
is the minimum measured `load_time_ms`, rounded to two decimals; repeated requests
sharing one server do not count as separate startups. These are process-start to
all-workers-ready measurements, excluding warmup, not checkpoint-I/O-only times.

Sources are PR Test Base runs [34750203901](https://github.com/sgl-project/sglang/actions/runs/34750203901),
[34751664379](https://github.com/sgl-project/sglang/actions/runs/34751664379),
[34753876622](https://github.com/sgl-project/sglang/actions/runs/34753876622), and
[34755864886](https://github.com/sgl-project/sglang/actions/runs/34755864886).
Only saved valid loading measurements are used; this does not claim those runs
passed all other checks. No E2E reference or tolerance is raised. Cross-run
stability is a conservative selection criterion, not proof of an optimal load
time. The first batches left variable cases uncalibrated; the best-observed
references below now give those cases a loading guard without claiming stable
runtime. B200 and 5090 references are not inferred from H100 or development H200
measurements.

The six RTX 5090 loading references use the same selection rule, from runs
[34753876622](https://github.com/sgl-project/sglang/actions/runs/34753876622),
[34755864886](https://github.com/sgl-project/sglang/actions/runs/34755864886), and
[34764411082](https://github.com/sgl-project/sglang/actions/runs/34764411082).
Their per-case maximum/minimum ratios range from 1.048 to 1.203. The last run's
six recorded requests passed E2E validation and failed the then-missing loading
baseline check; subsequent checks and MiniMax's second request did not run.
The existing MiniMax wall-clock tolerance override is unchanged.

The same three runs also provide initial two-H100 loading references for
`ltx_2.3_one_stage_ti2v`, `ltx_2.3_two_stage_t2v_2gpus`,
`wan2_1_t2v_1.3b_cfg_parallel`, and `zimage_image_t2i_2_gpus`.
Seven partition-0 cases also meet this criterion: `flux2_modelopt_fp8_tp2_t2i`,
`flux_image_t2i_2_gpus`, `ideogram4_fp8_tp2_t2i`, `qwen_image_t2i_2_gpus`,
`wan2_2_i2v_a14b_2gpu`, `wan2_2_t2v_a14b_lora_2gpu`, and
`wan2_2_t2v_a14b_teacache_2gpu`. All eleven cases meet the same three-run
stability criterion. Existing loading references are not raised when a later
run exceeds their limits.

Five more two-H100 references use runs
[34755864886](https://github.com/sgl-project/sglang/actions/runs/34755864886),
[34764411082](https://github.com/sgl-project/sglang/actions/runs/34764411082), and
[34766506722](https://github.com/sgl-project/sglang/actions/runs/34766506722):
`flux_2_image_t2i_2_gpus`, `fsdp-inference`, `mova_360p_tp2`,
`wan2_1_i2v_14b_720P_2gpu`, and `zimage_image_t2i_2_gpus_non_square`.
Their maximum/minimum loading ratios range from 1.093 to 1.205. Each reference
is the minimum observed loading time rounded to two decimal places; the same
existing tolerances apply. These are initial references, not claims that the
full testcases or all later checks passed.

Seven further H100 references use that same recent three-run window:
`flux_image_t2i`, `flux_2_ti2i`, `joyai_image_edit_ti2i`,
`qwen_image_edit_2509_ti2i`, `qwen_image_layered_i2i`,
`minimax_h3_t2va_2gpu_h100`, and `qwen_image_edit_modelopt_fp8_ti2i`.
Their maximum/minimum ratios in this window range from 1.006 to 1.250
(the largest unrounded ratio is 1.249565). Earlier historical runs vary more;
these references do not claim stability across the entire history. Each value
is the minimum in the stated window, rounded to two decimals. Existing loading
references, E2E references, and tolerances are unchanged.

Four additional single-H100 references follow the same minimum-of-three rule.
`flux_2_image_t2i_upscaling_4x` uses runs 34764411082, 34766506722, and
[34770008768](https://github.com/sgl-project/sglang/actions/runs/34770008768).
`flux_2_t2i_customized_vae_path`, `flux_2_ti2i_multi_image_cache_dit`, and
`zimage_image_t2i` use runs 34766506722, 34770008768, and
[34771349145](https://github.com/sgl-project/sglang/actions/runs/34771349145).
Their maximum/minimum ratios range from 1.090 to 1.224. These are initial
loading references only; earlier variable runs remain diagnostic evidence,
and no existing performance reference or tolerance is increased.

`qwen_image_edit_ti2i` and `lingbot_world_realtime_plastic_beach` use runs
34764411082, 34766506722, and 34771349145. Their minimum loading times are
36793.38 ms and 31600.49 ms, respectively, with maximum/minimum ratios of
1.1745 and 1.1256. The realtime case uses the same process-start-to-ready
loading boundary, excluding warmup; its request E2E reference is unchanged.

### Best-observed references for variable cases

The remaining 16 H100 and five B200 cases use the fastest valid startup in
the saved reports from runs 34755864886, 34764411082, 34766506722,
34770008768, and 34771349145, where available. Each value is rounded to two
decimals. H100 cases have three to five distinct startups; B200 cases have
two. These are initial measured references, not claims of stability or proof
that every historical run passed. Requiring all noisy samples to converge
before establishing a guard would leave these cases without a quantified limit.

No existing reference or tolerance is increased. Samples above the resulting
limit still fail, and their infrastructure/code diagnosis remains separate.
In particular, LTX HQ retains the observed 116.531 s startup as its reference,
not the later 187-208 s startups. Downloads in H200 development measurements
are not used to establish either GPU pool's loading references.

| Source run | GPU | Cases supplying the minimum |
| --- | --- | --- |
| 34755864886 | H100 | `fast_hunyuan_video`, `joy_echo_t2v_2gpu`, `wan2_1_i2v_14b_480P_2gpu`, `wan2_1_t2v_14b_2gpu`, `wan2_2_t2v_a14b_2gpu` |
| 34764411082 | H100 | `lingbot_video_moe_t2v`, `ltx_2_3_hq_pipeline`, `qwen_image_t2i_2_gpus_extra_high`, `wan22_modelopt_fp8_t2v` |
| 34766506722 | H100 | `ltx_2_3_two_stage_ti2v_2gpus`, `ltx_2_5_diffusion_decoder_2gpus`, `ltx_2_two_stage_t2v`, `minimax_h3_ref2va_video_audio_2gpu_h100`, `sana_wm_ti2v`, `wan2_1_i2v_14b_lora_2gpu`, `wan2_1_t2v_1_3b_cache_dit_sp_only_2gpu` |
| 34755864886 | B200 | `flux1_modelopt_nvfp4_t2i`, `flux2_modelopt_nvfp4_t2i` |
| 34764411082 | B200 | `ideogram4_nvfp4_t2i`, `qwen_image_2512_modelopt_nvfp4_t2i`, `wan22_modelopt_nvfp4_t2v` |
