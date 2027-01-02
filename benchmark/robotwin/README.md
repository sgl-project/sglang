# RoboTwin 2.0 closed-loop evaluation

Measures task success of an SGLang action policy in the [RoboTwin 2.0](https://github.com/RoboTwin-Platform/RoboTwin) simulator, and gates a server option (precision, denoising steps, batching) against a baseline on the same episodes. The server is the one from the [LingBot-VLA-2.0 cookbook](../../docs/cookbook/diffusion/LingBot-VLA/LingBot-VLA-2.0.mdx); the client speaks the RoboTwin WebSocket protocol that `robbyant/lingbot-vla-v2-6b-robotwin` serves at `/`.

- `setup_env.sh` builds the simulator environment at the RoboTwin commit Robbyant's evaluation pins.
- `eval_robotwin.py` runs the episodes against a running server and records one line per episode.
- `compare.py` pairs two runs and prints the success-rate difference with a confidence interval and a pass/fail verdict.
- `episodes/demo_clean.json` pins the episodes: for each of the 50 tasks, the first 20 scene seeds that RoboTwin's scripted expert solves, and one instruction per seed.

## What is held fixed

Two runs of `eval_robotwin.py` differ only in what the server does:

- **Scene.** The official evaluator takes scene seeds from `100000 * (1 + seed)` upwards and keeps those its scripted expert solves. The episode file stores that list, so a run does not repeat the expert check. Three tasks read state the expert leaves behind in their success check; the runner restores it from the scene.
- **Instruction.** RoboTwin samples the instruction from Python's unseeded `random` module, so the official evaluator gives a different instruction on every run. The episode file stores one per episode.
- **Initial noise.** The client sends the flow-matching noise with each request, generated from `(--noise-seed, task, scene seed, chunk index)`.
- **Process layout.** One simulator process per task, as in the official evaluator.

A run stops with an error when a simulator process reports GPU out-of-memory or a denoiser failure, because the simulator otherwise continues with degraded frames.

## Set up

Install the simulator next to, not inside, the SGLang environment (it needs Python 3.10 and its own PyTorch build):

```bash
bash benchmark/robotwin/setup_env.sh ~/robotwin
```

The script downloads about 14 GB of assets and compiles cuRobo, which needs `nvcc` from the CUDA toolkit of the simulator's PyTorch build (`CUDA_HOME`). On RTX 50 and Blackwell GPUs add `ROBOTWIN_OIDN=2.3.3`; SAPIEN's bundled denoiser does not support them.

## Run

Start the server as the cookbook describes. FP32 is the precision of Robbyant's release validation.

```bash
sglang serve robbyant/lingbot-vla-v2-6b-robotwin --port 30000 --dit-precision fp32
```

Evaluate with the simulator's Python. The run directory is resumable: rerun the same command after an interruption.

```bash
~/robotwin/venv/bin/python benchmark/robotwin/eval_robotwin.py \
  --robotwin-root ~/robotwin/RoboTwin --output runs/fp32 --episodes 20 --workers 8
```

| Option | Meaning |
| --- | --- |
| `--episodes` | Episodes per task, taken from the start of the pinned list. |
| `--tasks` | Comma-separated subset of the 50 tasks. |
| `--num-inference-steps` | Denoising steps sent with each request (default: the server's, 10). |
| `--noise-seed` | Changes the initial noise of every request. |
| `--workers` | Simulator processes. Each grows to about 7.5 GB of GPU memory, next to the server's 25 GB in FP32. |
| `--episode-file` | Another pinned list. Missing episodes are scanned with the scripted expert and added to the file. |

To qualify an option, run it into a second directory and compare:

```bash
~/robotwin/venv/bin/python benchmark/robotwin/eval_robotwin.py \
  --robotwin-root ~/robotwin/RoboTwin --output runs/steps5 --episodes 20 --workers 8 \
  --num-inference-steps 5
python benchmark/robotwin/compare.py --baseline runs/fp32 --candidate runs/steps5
```

`compare.py` matches episodes by task and scene seed, resamples episodes within each task for a 95% bootstrap interval of the success-rate difference, and reports the exact McNemar test on the episodes whose outcome changed. The gate passes when the interval's lower bound is above `-margin` (`--margin-pp`, default 3). Several run pairs can be pooled: `--baseline a1 a2 --candidate b1 b2`.

## Results

`robbyant/lingbot-vla-v2-6b-robotwin` (revision `0451855`) on SGLang `f8e8eb8`, `demo_clean`, 50 tasks × 20 episodes = 1,000 episodes per run. One RTX PRO 6000 Blackwell (96 GB, driver 580.82.07) ran the server (PyTorch 2.14.1+cu130, no FlashAttention) and 8 simulator processes, 10 next to the BF16 server. A run took 25 to 33 minutes.

| Server and request | Success | Difference to the baseline (95% CI) | Episodes lost / gained | McNemar p | Gate (3 pp) |
| --- | --- | --- | --- | --- | --- |
| FP32, 10 steps (baseline) | 92.5% | | | | |
| FP32, 5 steps | 93.4% | +0.9 pp (−0.4 to +2.2) | 19 / 28 | 0.24 | pass |
| FP32, 3 steps | 92.8% | +0.3 pp (−1.3 to +1.9) | 32 / 35 | 0.81 | pass |
| FP32, 10 steps, `--batching-max-size 4` | 93.0% | +0.5 pp (−0.6 to +1.6) | 14 / 19 | 0.49 | pass |
| BF16, 10 steps | 87.6% | −4.9 pp (−6.8 to −3.1) | 73 / 24 | 6 × 10⁻⁷ | fail |

Robbyant reports 93.52% for this checkpoint on `demo_clean` with 100 episodes per task.

The BF16 drop repeats with other noise. With `--noise-seed 1`, FP32 reached 93.0% and BF16 89.9%: −3.1 pp (−4.8 to −1.4), 57 lost and 26 gained, p = 9 × 10⁻⁴. Both noise seeds pooled give −4.0 pp (−5.2 to −2.8) over 2,000 pairs. For scale, changing only the noise seed of the FP32 baseline changed 59 episodes, 27 lost and 32 gained: +0.5 pp (−1.0 to +2.0).

Two checks of the runner itself, both by outcome and step count of each episode:

- **Repeatability.** 512 baseline episodes were run again in other runs with different worker counts, and 100 BF16 episodes in an environment built from scratch by `setup_env.sh`. All were identical.
- **Official loop.** The first two episodes of every task were run through Robbyant's unmodified `eval_policy` loop, given the same instruction and noise. 95 of them could be compared, all identical. On 4 pinned seeds its expert check failed and it moved to the next seed, and one record was lost when the check script crashed.

## Limits

- The results come from one machine. Whether single episodes come out the same on another GPU or denoiser version was not tested; compare runs made on the same machine.
- With `--batching-max-size` above 1, which requests share a batch depends on when they arrive. Repeatability of such a run was not checked.
- The expert check carries planner state from seed to seed, so it does not accept exactly the same seeds in every process. The pinned list is one sequential scan from seed 100000.
- Only `demo_clean` is pinned and tested. SGLang has no FP8 mode for this checkpoint.
