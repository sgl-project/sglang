"""Closed-loop LIBERO evaluation of an SGLang Pi0.5 action server.

Runs in the LIBERO environment from setup_env.sh (Python 3.8), not in the SGLang one, and talks to a running
server over the action HTTP API. The client follows OpenPI's examples/libero/main.py (180-degree camera flip,
resize_with_pad to 224, 8-d state, replan every 5 steps, 10 settle steps, per-suite step limits) and applies
OpenPI's pi05_libero transforms on the client, because the server does not normalize:
  - prompt: with --prompt-format openpi (default) the client sends OpenPI-format tokens (BOS + task + "\\n").
    `pi05_libero` was trained without state tokens; --prompt-format server uses the server's own prompt instead.
  - state: quantile-normalized with OpenPI's norm stats.
  - actions: quantile-unnormalized, first 7 dims.

Runs are reproducible and paired across configs: noise comes from (noise_seed, task, episode), and every episode
gets a fresh environment and its own seeds, so an episode's outcome does not depend on which episodes ran before.

  python eval_libero.py --suite libero_10 --noise-seed 0 --url http://127.0.0.1:30000 \\
      --num-workers 4 --out-dir results/main_s0
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import os
import pathlib
import random
import subprocess
import sys
import time

import msgpack
import numpy as np
import requests

MAX_STEPS = {
    "libero_spatial": 220,
    "libero_object": 280,
    "libero_goal": 300,
    "libero_10": 520,
    "libero_90": 400,
}
DUMMY_ACTION = [0.0] * 6 + [-1.0]
ENV_RES, RESIZE, REPLAN, WAIT, ENV_SEED, MAX_TOKEN_LEN = 256, 224, 5, 10, 7, 200


def _pack(obj):
    if isinstance(obj, np.ndarray):
        return {
            b"__ndarray__": True,
            b"data": obj.tobytes(),
            b"dtype": obj.dtype.str,
            b"shape": obj.shape,
        }
    if isinstance(obj, np.generic):
        return {b"__npgeneric__": True, b"data": obj.item(), b"dtype": obj.dtype.str}
    return obj


def _unpack(obj):
    if obj.get("__ndarray__") or obj.get(b"__ndarray__"):

        def get(key):
            return obj.get(key, obj.get(key.encode()))

        return np.ndarray(
            buffer=get("data"), dtype=np.dtype(get("dtype")), shape=get("shape")
        )
    return obj


class OpenPITransforms:
    def __init__(self, norm_stats_path: pathlib.Path, tokenizer_path: pathlib.Path):
        import sentencepiece

        stats = json.loads(norm_stats_path.read_text())["norm_stats"]
        self.s_q01 = np.asarray(stats["state"]["q01"])
        self.s_q99 = np.asarray(stats["state"]["q99"])
        self.a_q01 = np.asarray(stats["actions"]["q01"])
        self.a_q99 = np.asarray(stats["actions"]["q99"])
        self.sp = sentencepiece.SentencePieceProcessor(
            model_proto=tokenizer_path.read_bytes()
        )

    def tokens(self, prompt: str):
        cleaned = prompt.strip().replace("_", " ").replace("\n", " ")
        toks = [self.sp.bos_id()] + self.sp.encode(cleaned) + self.sp.encode("\n")
        n = len(toks)
        mask = [True] * min(n, MAX_TOKEN_LEN) + [False] * max(0, MAX_TOKEN_LEN - n)
        toks = (toks + [0] * MAX_TOKEN_LEN)[:MAX_TOKEN_LEN]
        return np.asarray(toks, dtype=np.int64), np.asarray(mask, dtype=bool)

    def norm_state(self, state: np.ndarray) -> np.ndarray:
        q01, q99 = self.s_q01[: state.shape[-1]], self.s_q99[: state.shape[-1]]
        return ((state - q01) / (q99 - q01 + 1e-6) * 2.0 - 1.0).astype(np.float32)

    def unnorm_actions(self, actions: np.ndarray) -> np.ndarray:
        d = self.a_q01.shape[-1]
        return (actions[..., :d] + 1.0) / 2.0 * (
            self.a_q99 - self.a_q01 + 1e-6
        ) + self.a_q01


def resize_with_pad(img: np.ndarray) -> np.ndarray:
    from openpi_client import image_tools

    return image_tools.convert_to_uint8(
        image_tools.resize_with_pad(img, RESIZE, RESIZE)
    )


def quat2axisangle(quat) -> np.ndarray:
    quat = np.array(quat, dtype=np.float64)
    quat[3] = min(max(quat[3], -1.0), 1.0)
    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        return np.zeros(3)
    return (quat[:3] * 2.0 * math.acos(quat[3])) / den


def parse_range(spec: str, n: int):
    if spec == "all":
        return list(range(n))
    out = []
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out += list(range(int(a), int(b or a) + 1))
    return [i for i in out if i < n]


class Policy:
    def __init__(self, url, transforms, prompt_format, action_horizon, num_steps=None):
        self.url = url.rstrip("/")
        self.tf, self.fmt, self.horizon = transforms, prompt_format, action_horizon
        self.params = {"action_horizon": action_horizon}
        if num_steps is not None:
            self.params["num_inference_steps"] = num_steps
        self.session = requests.Session()
        self.latency_ms = []

    def infer(self, img, wrist, state, prompt, noise) -> np.ndarray:
        obs = {
            "images": {"image": img, "image2": wrist},
            "state": self.tf.norm_state(state),
            "noise": noise,
        }
        if self.fmt == "openpi":
            obs["tokens"], obs["token_masks"] = self.tf.tokens(prompt)
        payload = {
            "input": {"task": prompt, "observation": obs},
            "parameters": self.params,
            "runtime": {
                "return_timing": False,
                "response_format": "raw",
                "output_format": "numpy",
                "prefix_cache": False,
            },
        }
        t0 = time.perf_counter()
        r = self.session.post(
            f"{self.url}/v1/actions/generations",
            data=msgpack.packb(payload, default=_pack, use_bin_type=True),
            headers={
                "Content-Type": "application/msgpack",
                "Accept": "application/msgpack",
            },
            timeout=120,
        )
        r.raise_for_status()
        self.latency_ms.append((time.perf_counter() - t0) * 1e3)
        out = msgpack.unpackb(r.content, object_hook=_unpack, raw=False)
        actions = np.asarray(out["actions"], dtype=np.float32)
        return self.tf.unnorm_actions(actions.reshape(self.horizon, -1))


def run_episode(env, init_state, policy, prompt, max_steps, rng, episode_seed):
    # Seed per episode (OpenPI seeds once per task) so outcomes don't depend on earlier episodes.
    env.seed(ENV_SEED)
    # LIBERO/robosuite placement samplers draw from the global RNGs.
    np.random.seed(episode_seed)
    random.seed(episode_seed)
    env.reset()
    obs = env.set_init_state(init_state)
    plan = collections.deque()
    t, done, calls = 0, False, 0
    while t < max_steps + WAIT:
        if t < WAIT:
            obs, _, done, _ = env.step(DUMMY_ACTION)
            t += 1
            continue
        if not plan:
            img = resize_with_pad(
                np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
            )
            wrist = resize_with_pad(
                np.ascontiguousarray(obs["robot0_eye_in_hand_image"][::-1, ::-1])
            )
            state = np.concatenate(
                (
                    obs["robot0_eef_pos"],
                    quat2axisangle(obs["robot0_eef_quat"]),
                    obs["robot0_gripper_qpos"],
                )
            ).astype(np.float32)
            noise = rng.standard_normal((policy.horizon, 32)).astype(np.float32)
            plan.extend(policy.infer(img, wrist, state, prompt, noise)[:REPLAN])
            calls += 1
        obs, _, done, _ = env.step(plan.popleft().tolist())
        if done:
            break
        t += 1
    return dict(success=bool(done), steps=t, calls=calls)


def run_worker(args) -> None:
    from libero.libero import benchmark, get_libero_path
    from libero.libero.envs import OffScreenRenderEnv

    assets = pathlib.Path(args.assets)
    tf = OpenPITransforms(
        assets / "pi05_libero_norm_stats.json", assets / "paligemma_tokenizer.model"
    )
    policy = Policy(
        args.url, tf, args.prompt_format, args.action_horizon, args.num_inference_steps
    )
    suite = benchmark.get_benchmark_dict()[args.suite]()
    out = (
        pathlib.Path(args.out_dir)
        / f"{args.suite}_s{args.noise_seed}_w{args.worker}.jsonl"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():  # resume
        for line in out.read_text().splitlines():
            r = json.loads(line)
            done.add((r["task"], r["episode"]))
    for task_id in parse_range(args.tasks, suite.n_tasks):
        task = suite.get_task(task_id)
        init_states = suite.get_task_init_states(task_id)
        bddl = (
            pathlib.Path(get_libero_path("bddl_files"))
            / task.problem_folder
            / task.bddl_file
        )
        for ep in parse_range(args.episodes, len(init_states)):
            if ep % args.num_workers != args.worker or (task_id, ep) in done:
                continue
            # A fresh env per episode: reset() keeps MuJoCo warm-start state across episodes.
            env = OffScreenRenderEnv(
                bddl_file_name=str(bddl), camera_heights=ENV_RES, camera_widths=ENV_RES
            )
            rng = np.random.default_rng([args.noise_seed, task_id, ep])
            t0 = time.time()
            try:
                r = run_episode(
                    env,
                    init_states[ep],
                    policy,
                    task.language,
                    MAX_STEPS[args.suite],
                    rng,
                    episode_seed=ENV_SEED * 100003 + task_id * 1009 + ep,
                )
                err = None
            except Exception as e:  # noqa: BLE001  (OpenPI also counts exceptions as failures)
                r, err = dict(success=False, steps=-1, calls=-1), repr(e)[:300]
            finally:
                env.close()
            rec = dict(
                suite=args.suite,
                task=task_id,
                episode=ep,
                noise_seed=args.noise_seed,
                prompt_format=args.prompt_format,
                wall_s=round(time.time() - t0, 2),
                error=err,
                **r,
            )
            with out.open("a") as f:
                f.write(json.dumps(rec) + "\n")
            print(json.dumps(rec), flush=True)
    if policy.latency_ms:
        print(
            f"worker {args.worker}: request p50 {np.median(policy.latency_ms):.1f} ms",
            flush=True,
        )


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--suite", default="libero_10", choices=sorted(MAX_STEPS))
    ap.add_argument("--tasks", default="all", help="e.g. 'all', '0-4', '0,3'")
    ap.add_argument("--episodes", default="all", help="e.g. 'all', '0-9'")
    ap.add_argument("--noise-seed", type=int, default=0)
    ap.add_argument("--url", default="http://127.0.0.1:30000")
    ap.add_argument("--prompt-format", choices=("openpi", "server"), default="openpi")
    ap.add_argument("--action-horizon", type=int, default=50)
    ap.add_argument(
        "--num-inference-steps",
        type=int,
        default=None,
        help="denoise steps per call (default: the server's, 10)",
    )
    ap.add_argument(
        "--num-workers", type=int, default=1, help="parallel simulator processes"
    )
    ap.add_argument("--worker", type=int, default=None, help=argparse.SUPPRESS)
    ap.add_argument("--assets", default=os.environ.get("LIBERO_ASSETS", "assets"))
    ap.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    if args.worker is not None:
        run_worker(args)
        return
    procs = [
        subprocess.Popen([sys.executable, __file__, *sys.argv[1:], "--worker", str(k)])
        for k in range(args.num_workers)
    ]
    codes = [p.wait() for p in procs]
    if any(codes):
        sys.exit(f"worker exit codes: {codes}")
    recs = [
        json.loads(line)
        for f in pathlib.Path(args.out_dir).glob(
            f"{args.suite}_s{args.noise_seed}_w*.jsonl"
        )
        for line in f.read_text().splitlines()
    ]
    n_ok = sum(r["success"] for r in recs)
    n_err = sum(bool(r["error"]) for r in recs)
    print(
        f"{args.suite} noise_seed={args.noise_seed}: {n_ok}/{len(recs)} success ({100 * n_ok / max(len(recs), 1):.1f} %), {n_err} errors"
    )


if __name__ == "__main__":
    main()
