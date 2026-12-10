# SPDX-License-Identifier: Apache-2.0
"""Closed-loop ManiSkill task success of a Pi0.5 policy served by SGLang.

Evaluates `RLinf/RLinf-Pi05-ManiSkill-25Main-SFT` on RLinf's
`PutOnPlateInScene25Main-v3` task with RLinf's evaluation protocol: 80 control
steps, a new action chunk every 5 steps, success if the object was on the plate
at any step. Run it with the simulator's Python (see setup_env.sh). Episodes
come from a pinned list and the client sends the initial flow-matching noise,
so two server configurations run identical episodes with identical noise.
"""

import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import msgpack
import numpy as np
import requests

ENV_ID = "PutOnPlateInScene25Main-v3"
DEFAULT_EPISODES = Path(__file__).resolve().parent / "episodes" / "put_on_plate.json"
EPISODE_STEPS = 80
# RLinf executes the first 5 actions of each predicted chunk.
EXECUTED_ACTIONS = 5
MAX_TOKEN_LEN = 200
IMAGE_SIZE = 224


def _pack_numpy(obj):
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


def _unpack_numpy(obj):
    if b"__ndarray__" in obj:
        return np.ndarray(
            buffer=obj[b"data"], dtype=np.dtype(obj[b"dtype"]), shape=obj[b"shape"]
        )
    return obj


# ===== OpenPI transforms of the `pi05_maniskill` training config =====


class _Transforms:
    """Client-side prompt tokens and action unnormalization; the server does neither."""

    def __init__(self, *, norm_stats: Path, tokenizer: Path):
        import sentencepiece

        actions = json.loads(norm_stats.read_text())["norm_stats"]["actions"]
        self._q01 = np.asarray(actions["q01"], dtype=np.float64)
        self._q99 = np.asarray(actions["q99"], dtype=np.float64)
        self._tokenizer = sentencepiece.SentencePieceProcessor(
            model_proto=tokenizer.read_bytes()
        )

    def tokens(self, instruction: str) -> tuple[np.ndarray, np.ndarray]:
        # The checkpoint was trained without the state in the prompt
        # (`discrete_state_input=False`): BOS, the instruction, a newline.
        cleaned = instruction.strip().replace("_", " ").replace("\n", " ")
        ids = self._tokenizer.encode(cleaned, add_bos=True)
        ids += self._tokenizer.encode("\n")
        ids = ids[:MAX_TOKEN_LEN]
        tokens = np.zeros(MAX_TOKEN_LEN, dtype=np.int64)
        tokens[: len(ids)] = ids
        return tokens, np.arange(MAX_TOKEN_LEN) < len(ids)

    def env_actions(self, normalized: np.ndarray) -> np.ndarray:
        """[horizon, >=7] model output to the first executed [5, 7] environment actions."""
        dim = self._q01.shape[0]
        actions = normalized[:EXECUTED_ACTIONS, :dim].astype(np.float64)
        actions = (actions + 1.0) / 2.0 * (self._q99 - self._q01 + 1e-6) + self._q01
        # RLinf's `widowx_bridge` setup: open (+1) above 0.5, closed (-1) otherwise.
        actions[:, 6] = np.where(actions[:, 6] > 0.5, 1.0, -1.0)
        return actions.astype(np.float32)


def _resize_images(images: np.ndarray) -> np.ndarray:
    # OpenPI's own resize (antialiased linear, black padding); plain bilinear
    # gives the policy different pixels than it was trained and validated on.
    from openpi.shared import image_tools

    return np.asarray(image_tools.resize_with_pad(images, IMAGE_SIZE, IMAGE_SIZE))


# ===== Policy server =====


class _Policy:
    def __init__(self, *, url: str, num_inference_steps: int | None, threads: int):
        self._url = url.rstrip("/")
        self._session = requests.Session()
        adapter = requests.adapters.HTTPAdapter(pool_maxsize=threads)
        self._session.mount("http://", adapter)
        self._pool = ThreadPoolExecutor(max_workers=threads)
        self.metadata = self._session.get(
            f"{self._url}/v1/actions/metadata", timeout=30
        ).json()
        self._camera = self.metadata["input"]["image_keys"][0]
        self._state_dim = self.metadata["input"]["state_dim"]
        self._horizon = self.metadata["output"]["action_horizon"]
        self.noise_shape = (self._horizon, self.metadata["output"]["padded_action_dim"])
        self._parameters = {}
        if num_inference_steps is not None:
            self._parameters["num_inference_steps"] = num_inference_steps

    def _infer(self, image, tokens, token_mask, noise) -> np.ndarray:
        payload = {
            "input": {
                "task": "",
                "observation": {
                    "images": {self._camera: image},
                    # Pi0.5 does not read the continuous state.
                    "state": np.zeros(self._state_dim, dtype=np.float32),
                    "tokens": tokens,
                    "token_masks": token_mask,
                    "noise": noise,
                },
            },
            "parameters": self._parameters,
            "runtime": {
                "return_timing": False,
                "response_format": "raw",
                "output_format": "numpy",
                "prefix_cache": False,
            },
        }
        response = self._session.post(
            f"{self._url}/v1/actions/generations",
            data=msgpack.packb(payload, default=_pack_numpy, use_bin_type=True),
            headers={
                "Content-Type": "application/msgpack",
                "Accept": "application/msgpack",
            },
            timeout=600,
        )
        response.raise_for_status()
        output = msgpack.unpackb(response.content, object_hook=_unpack_numpy, raw=False)
        return np.asarray(output["actions"], dtype=np.float32).reshape(
            self._horizon, -1
        )

    def infer_batch(self, *, images, tokens, token_masks, noises) -> list[np.ndarray]:
        """One request per environment, sent concurrently."""
        return list(self._pool.map(self._infer, images, tokens, token_masks, noises))


# ===== Simulation =====


def _make_env(num_envs: int):
    import gymnasium as gym

    # Registers the task with ManiSkill.
    import rlinf.envs.sim.maniskill.tasks.put_on_in_scene_multi  # noqa: F401

    return gym.make(
        id=ENV_ID,
        num_envs=num_envs,
        obs_mode="rgb+segmentation",
        sim_backend="gpu",
        sim_config={"sim_freq": 500, "control_freq": 5},
        max_episode_steps=EPISODE_STEPS,
        sensor_configs={"shader_pack": "default"},
        render_mode="all",
        obj_set="train",
        use_multiple_plates=False,
    )


def _initial_noise(*, noise_seed: int, episode_id: int, chunk: int, shape):
    entropy = [noise_seed, episode_id, chunk]
    return np.random.default_rng(entropy).standard_normal(shape, dtype=np.float32)


def _run_batch(env, policy, transforms, *, episode_ids: list[int], noise_seed: int):
    """Run one fixed batch of episodes in parallel environments."""
    import torch

    observation, _ = env.reset(
        seed=0, options={"episode_id": torch.tensor(episode_ids, device=env.device)}
    )
    instructions = env.unwrapped.get_language_instruction()
    prompts = [transforms.tokens(instruction) for instruction in instructions]
    success_once = np.zeros(len(episode_ids), dtype=bool)
    success = success_once
    for chunk in range(EPISODE_STEPS // EXECUTED_ACTIONS):
        frames = observation["sensor_data"]["3rd_view_camera"]["rgb"]
        images = _resize_images(frames.to(torch.uint8).cpu().numpy())
        outputs = policy.infer_batch(
            images=list(images),
            tokens=[tokens for tokens, _ in prompts],
            token_masks=[mask for _, mask in prompts],
            noises=[
                _initial_noise(
                    noise_seed=noise_seed,
                    episode_id=episode_id,
                    chunk=chunk,
                    shape=policy.noise_shape,
                )
                for episode_id in episode_ids
            ],
        )
        actions = np.stack([transforms.env_actions(output) for output in outputs])
        for step in range(EXECUTED_ACTIONS):
            observation, _, _, _, info = env.step(
                torch.from_numpy(actions[:, step]).to(env.device)
            )
            success = info["success"].cpu().numpy().astype(bool)
            success_once |= success
    return [
        {
            # The object is the stratum compare.py resamples within.
            "task": instruction.removeprefix("put ").rsplit(" on ", 1)[0],
            "seed": episode_id,
            "instruction": instruction,
            "success": bool(once),
            "success_at_end": bool(at_end),
        }
        for episode_id, instruction, once, at_end in zip(
            episode_ids, instructions, success_once, success, strict=True
        )
    ]


# ===== Orchestration =====


def _check_run_config(output: Path, config: dict) -> None:
    path = output / "run.json"
    if path.is_file() and json.loads(path.read_text()) != config:
        raise SystemExit(
            f"{output} holds results of another configuration:\n"
            f"  recorded: {path.read_text()}\n  current:  {json.dumps(config)}"
        )
    path.write_text(json.dumps(config, indent=1) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="Prepared checkpoint dir")
    parser.add_argument("--output", required=True, help="Run directory (resumable)")
    parser.add_argument("--url", default="http://127.0.0.1:30000")
    parser.add_argument("--episodes", type=int, default=320)
    parser.add_argument(
        "--offset", type=int, default=0, help="First episode of the pinned list"
    )
    parser.add_argument(
        "--envs", type=int, default=40, help="Parallel environments per batch"
    )
    parser.add_argument(
        "--noise-seed", type=int, default=0, help="Seeds the per-request initial noise"
    )
    parser.add_argument(
        "--num-inference-steps", type=int, help="Denoising steps (default: server's)"
    )
    parser.add_argument("--episode-file", type=Path, default=DEFAULT_EPISODES)
    args = parser.parse_args()
    if args.episodes % args.envs:
        parser.error("--episodes must be a multiple of --envs")
    # OpenPI's resize is JAX; on the GPU it would reserve most of the memory
    # the simulator and the policy server need.
    os.environ.setdefault("JAX_PLATFORMS", "cpu")

    checkpoint = Path(args.checkpoint)
    transforms = _Transforms(
        norm_stats=checkpoint / "norm_stats.json",
        tokenizer=checkpoint / "tokenizer" / "tokenizer.model",
    )
    policy = _Policy(
        url=args.url, num_inference_steps=args.num_inference_steps, threads=args.envs
    )
    episode_ids = json.loads(args.episode_file.read_text())["episode_ids"]
    if args.offset + args.episodes > len(episode_ids):
        parser.error(f"{args.episode_file} pins {len(episode_ids)} episodes")
    episode_ids = episode_ids[args.offset : args.offset + args.episodes]
    output = Path(args.output)
    (output / "results").mkdir(parents=True, exist_ok=True)
    _check_run_config(
        output,
        {
            "model": policy.metadata["model"],
            "dtype": policy.metadata["runtime"]["materialize_dtype"],
            "num_inference_steps": args.num_inference_steps
            or policy.metadata["defaults"]["num_inference_steps"],
            "noise_seed": args.noise_seed,
            "offset": args.offset,
            # GPU physics steps a batch together, so the batch size is part of the protocol.
            "envs": args.envs,
        },
    )
    results = output / "results" / "episodes.jsonl"
    done = len(results.read_text().splitlines()) if results.is_file() else 0
    env = _make_env(args.envs)
    successes = sum(
        json.loads(line)["success"]
        for line in (results.read_text().splitlines() if done else [])
    )
    for start in range(done, args.episodes, args.envs):
        began = time.perf_counter()
        records = _run_batch(
            env,
            policy,
            transforms,
            episode_ids=episode_ids[start : start + args.envs],
            noise_seed=args.noise_seed,
        )
        with open(results, "a", encoding="utf-8") as f:
            f.writelines(json.dumps(record) + "\n" for record in records)
            f.flush()
            os.fsync(f.fileno())
        successes += sum(record["success"] for record in records)
        finished = start + args.envs
        print(
            f"{finished} / {args.episodes} episodes, success {successes} "
            f"({100 * successes / finished:.1f}%), batch {time.perf_counter() - began:.0f} s",
            flush=True,
        )
    env.close()
    print(
        f"overall {successes} / {args.episodes} = {100 * successes / args.episodes:.1f}%"
    )


if __name__ == "__main__":
    main()
