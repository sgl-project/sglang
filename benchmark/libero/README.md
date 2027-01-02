# LIBERO closed-loop evaluation for Pi0.5

Task success on [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO) for a running SGLang Pi0.5 action
server. Use it to check that an option which changes action numerics (FP8, `prompt_token_buckets`, fewer
`num_inference_steps`, a new kernel) keeps task success, by comparing against `main` on the same episodes and
noise seeds.

## Setup

LIBERO needs Python 3.8, so the simulator and client run in their own environment, separate from the server's:

```bash
LIBERO_HOME=~/libero_eval bash benchmark/libero/setup_env.sh
source ~/libero_eval/activate.sh
```

The script installs LIBERO (pinned commit) and OpenPI's client with OpenPI's version pins. It also downloads the
PaliGemma tokenizer and OpenPI's `pi05_libero` normalization stats. Rendering uses EGL (`MUJOCO_GL=egl`); set
`MUJOCO_EGL_DEVICE_ID` to choose the GPU.

## Run

Start the server in the SGLang environment:

```bash
sglang serve lerobot/pi05_libero_base --model-type diffusion --port 30000 --batching-max-size 1
```

`--batching-max-size 1` keeps each request on the single-request path, so results don't depend on how
concurrent workers happen to be batched.

Run one suite with one noise seed (4 simulator workers):

```bash
python benchmark/libero/eval_libero.py --suite libero_10 --noise-seed 0 \
    --url http://127.0.0.1:30000 --num-workers 4 --out-dir results/main_s0
```

Each worker appends one JSON line per episode, and an interrupted run resumes where it stopped. Use
`--tasks 0-1 --episodes 0-1` for a quick smoke test.

By default the client builds the prompt the way OpenPI's `pi05_libero` was trained (task text only, without
state tokens) and sends it as tokens. `--prompt-format server` uses the server's own prompt instead.

`--num-inference-steps N` sets the denoise steps per request (the server's default is 10). `--action-horizon`
must match the chunk the server predicts, which comes from the checkpoint's `chunk_size`: 50 for
`lerobot/pi05_libero_base`, although OpenPI trains `pi05_libero` with an action horizon of 10 (see #54801).

## Compare two configs

Run both configs on the same suite and noise seeds. Use three seeds per side: a single LIBERO-10 run is too noisy,
and `main` against itself moved by up to 1.8 pp between seeds.

```bash
python benchmark/libero/compare.py \
    --base results/main_s0 results/main_s1 results/main_s2 \
    --cand results/new_s0 results/new_s1 results/new_s2
```

It pairs episodes by (seed, task, episode) and prints the success difference with a bootstrap 95 % CI, and an
exact McNemar test. It then applies the gate: the candidate passes if the CI lower bound is at least
-2 x the baseline's standard deviation across seeds.

## Reference results

RTX A6000, server `main` at `28053272d9`, `lerobot/pi05_libero_base`, default prompt format, 500 episodes per
suite and seed:

| Suite | `main` success | Noise seeds |
| --- | --- | --- |
| LIBERO-10 | 88.3 % (88.4 / 86.8 / 88.6 / 88.2 / 89.4 / 88.6) | 0-5 |
| LIBERO-Spatial | 97.8 % | 0 |
| LIBERO-Object | 97.0 % | 0 |
| LIBERO-Goal | 95.8 % | 0 |

All results here are at action horizon 50. With a local copy of the checkpoint whose `chunk_size` is set to 10,
LIBERO-10 is 91.4 % over seeds 0-2 (87.9 % for `main` on the same seeds).

Episode outcomes reproduce across runs and worker counts, except for about 1 episode in 40 where the simulator
itself is nondeterministic. That noise is the same for both sides of a comparison.

With 4 workers on a single GPU shared by the server and the simulators, one run takes about an hour for LIBERO-10
and 30-45 minutes for the other suites.
