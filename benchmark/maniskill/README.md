# ManiSkill closed-loop evaluation of Pi0.5

Measures task success of a Pi0.5 policy served by SGLang on ManiSkill, and gates a server option (FP8 projections, prompt token buckets, denoising steps, batching) against the default on the same episodes. The setup follows the [RoboTwin evaluation](../robotwin/README.md) and uses its `compare.py`.

- Checkpoint: [`RLinf/RLinf-Pi05-ManiSkill-25Main-SFT`](https://huggingface.co/RLinf/RLinf-Pi05-ManiSkill-25Main-SFT), a Pi0.5 fine-tune published in OpenPI's PyTorch format.
- Task and protocol: [RLinf](https://github.com/RLinf/RLinf)'s `PutOnPlateInScene25Main-v3` (a WidowX arm puts one of 16 objects on a plate) with RLinf's evaluation settings for this checkpoint. An episode is 80 control steps, the policy predicts 8 actions in 4 denoising steps and the first 5 are executed, and an episode counts as a success if the object was on the plate at any step.
- `setup_env.sh` builds the simulator environment with RLinf's installer and prepares a checkpoint directory SGLang can serve.
- `eval_maniskill.py` runs the episodes against a running server. `episodes/put_on_plate.json` pins 2,000 episode ids; the first 320 are the ones RLinf's evaluation draws.

## What is held fixed

- **Scene.** An episode id fixes the object, its pose, the plate position and the background.
- **Initial noise.** The client sends the flow-matching noise with each request, generated from `(--noise-seed, episode id, chunk index)`. RLinf's own evaluation draws it from an unseeded generator, so two of its runs differ.
- **Batches.** Episodes run in fixed batches of `--envs` parallel environments on the GPU simulator, in the order of the pinned list.
- **Inputs.** The client applies the checkpoint's OpenPI transforms, which the server does not: OpenPI's image resize to 224 × 224, the prompt tokens without the robot state, and quantile unnormalization of the actions.

## Set up

```bash
bash benchmark/maniskill/setup_env.sh ~/maniskill
```

The script clones RLinf at a pinned commit, runs its installer into `~/maniskill/venv`, downloads the task assets and the checkpoint, and writes `~/maniskill/pi05_maniskill_sft` with the `config.json` and tokenizer SGLang needs next to the weights.

## Run

Start the server on the prepared checkpoint. Without flags it runs OpenPI's mixed precision (BF16 with selected FP32 weights).

```bash
sglang serve ~/maniskill/pi05_maniskill_sft --port 30000
```

Evaluate from the simulator environment. The run directory is resumable.

```bash
source ~/maniskill/env.sh
python benchmark/maniskill/eval_maniskill.py --checkpoint ~/maniskill/pi05_maniskill_sft \
  --output runs/bf16 --episodes 2000
```

| Option | Meaning |
| --- | --- |
| `--episodes`, `--offset` | Number of episodes and the first one, from the pinned list. |
| `--envs` | Parallel environments per batch (default 40). Keep it equal in runs you compare. |
| `--num-inference-steps` | Denoising steps sent with each request (default: the checkpoint's 4). |
| `--noise-seed` | Changes the initial noise of every request. |

Server options go into the file passed as `--pipeline-config-path`. Pi0.5 does not read `--dit-precision`; FP32 is `{"materialize_dtype": "fp32"}` there.

To qualify an option, restart the server with it, evaluate into a second directory and compare:

```bash
echo '{"fp8_components": ["paligemma", "vision", "projector"]}' > fp8.json
sglang serve ~/maniskill/pi05_maniskill_sft --port 30000 --pipeline-config-path fp8.json
python benchmark/maniskill/eval_maniskill.py --checkpoint ~/maniskill/pi05_maniskill_sft \
  --output runs/fp8 --episodes 2000
python benchmark/robotwin/compare.py --baseline runs/bf16 --candidate runs/fp8
```

`compare.py` matches episodes by object and episode id, resamples episodes within each object for a 95% bootstrap interval of the success-rate difference, and reports the exact McNemar test on the episodes whose outcome changed. The gate passes when the interval's lower bound is above `-margin` (`--margin-pp`, default 3).

A run can be split into ranges of the list, one process each with its own `--offset` and directory. Pass the directories in the same order on both sides. On one GPU this saves no time: alone, a process ran a batch of 40 episodes in 69 s, five in parallel took 340 s each.

```bash
for i in 0 1 2 3 4; do
  python benchmark/maniskill/eval_maniskill.py --checkpoint ~/maniskill/pi05_maniskill_sft \
    --output runs/fp8/range$i --episodes 400 --offset $((400 * i)) &
done; wait
python benchmark/robotwin/compare.py --baseline runs/bf16/range{0..4} --candidate runs/fp8/range{0..4}
```

## Results

`RLinf/RLinf-Pi05-ManiSkill-25Main-SFT` (revision `eb0e2c9`) on SGLang `f8e8eb8`, 2,000 pinned episodes per run as five parallel ranges of 400. One RTX PRO 6000 Blackwell (96 GB, driver 580.82.07) ran the servers (PyTorch 2.14.1+cu130, no FlashAttention) and the simulator. Each range had its own server process, except FP32 (two processes) and `--batching-max-size 8` (one, so that requests of all ranges are batched together). A run took about an hour, the FP32 run 100 minutes. The baseline is the default server: BF16 mixed precision, 4 denoising steps.

| Server and request | Success | Difference to the baseline (95% CI) | Episodes lost / gained | McNemar p | Gate (3 pp) |
| --- | --- | --- | --- | --- | --- |
| Default (baseline) | 57.7% | | | | |
| `fp8_components` on the prefix (`paligemma`, `vision`, `projector`) | 59.1% | +1.4 pp (−0.1 to +2.9) | 112 / 140 | 0.089 | pass |
| `prompt_token_buckets` `[32, 64, 128, 200]` | 57.1% | −0.6 pp (−1.8 to +0.7) | 87 / 75 | 0.39 | pass |
| `--batching-max-size 8` | 57.9% | +0.1 pp (−1.1 to +1.5) | 91 / 94 | 0.88 | pass |
| `materialize_dtype` `fp32` | 57.3% | −0.4 pp (−1.8 to +1.0) | 103 / 95 | 0.62 | pass |
| 3 steps | 51.9% | −5.8 pp (−7.7 to −3.8) | 266 / 151 | 2 × 10⁻⁸ | fail |
| 2 steps | 53.4% | −4.3 pp (−6.5 to −2.1) | 306 / 220 | 2 × 10⁻⁴ | fail |
| 1 step | 35.9% | −21.8 pp (−24.0 to −19.4) | 567 / 132 | 5 × 10⁻⁶⁵ | fail |

- FP8 projections, prompt token buckets, batching and FP32 stay within the margin. FP32 does not improve on the default mixed precision. Every prompt of this task has 6 to 9 tokens, so the buckets pad all of them to 32.
- Fewer than the checkpoint's 4 denoising steps cost task success. Three and two steps do not differ from each other: −1.5 pp (−3.4 to +0.5).
- Success depends on the object, from 16% (kitchen shovel) to 85% (carrot) in the baseline.
- For scale, changing only the noise seed of the baseline (`--noise-seed 1`) changed 650 episodes, 326 lost and 324 gained: −0.1 pp (−2.6 to +2.4).

### Checks against RLinf

- **Same episodes, same noise.** RLinf's own PyTorch model, with its transforms and action post-processing, was run in this environment in place of the server. On the 320 episodes RLinf's evaluation draws it succeeded on 58.4%, SGLang on 56.2%: −2.2 pp (−5.6 to +1.2), 287 outcomes identical.
- **Policy.** SGLang's actions for the inputs RLinf's model received (images, tokens, noise) differ from RLinf's by 0.002 to 0.003 on average, at a mean action magnitude of 0.44.
- **Simulator.** Replaying the actions RLinf's evaluation executed gives the same success flag at every step. Prompt tokens and unnormalized actions are identical.
- RLinf's unmodified evaluation, which draws its own noise, reached 60.0% and 61.6% on those episodes. Its documentation lists 40.1% for this checkpoint. The cause of that gap was not found.

### Repeatability

- **Server.** The same request returns the same bits when sent one at a time, as 40 concurrent requests, and after a server restart.
- **Same process history.** Two processes that ran the same three batches in the same order produced identical camera frames, actions and outcomes at every step (120 episodes). An 80-episode rerun of the baseline was also identical.
- **Different process history.** The simulator does not reset completely: an episode is affected by what its process ran before. A process started at the second of those batches saw different frames in 24 of its 40 episodes, and one outcome changed. The baseline was resumed once, at episode 240 of each range, and the FP8 run at episode 120. An uninterrupted second baseline run differed from the first in 4 of 2,000 episodes (1,153 against 1,154 successes), and using it as the baseline moves no difference in the table by more than 0.1 pp.
- **Sensitivity.** Small numeric changes flip single episodes without moving the rate. Running OpenPI's resize on the GPU instead of the CPU changes a few pixels by one level; it changed 18 of 240 outcomes, with 131 against 135 successes.

## Limits

- The results come from one machine and one checkpoint on one task.
- Runs are comparable episode by episode when each range was run from its first episode in one process. Resuming a run changes a few episodes (see Repeatability).
- With `--batching-max-size` above 1, which requests share a batch depends on when they arrive. Repeatability of such a run was not checked.
- At a success rate near 58%, the interval of a 2,000-episode comparison was ±1.2 to ±2.5 pp, wider the more episodes changed. A few hundred episodes cannot resolve a 3 pp margin.
- Not tested: `int8_components`, FP8 on the `action_expert`, and several GPUs.
