# SPDX-License-Identifier: Apache-2.0
"""Closed-loop RoboTwin 2.0 task success against a running SGLang action server.

Run it with the simulator's Python (see setup_env.sh), not the server's. Every
run replays the same pinned episodes (scene seed and instruction) and sends the
initial flow-matching noise with each request, so two server configurations are
compared on identical episodes and noise. Results are appended per episode and
an interrupted run resumes where it stopped.
"""

import argparse
import importlib
import json
import multiprocessing
import os
import random
import signal
import subprocess
import sys
import time
import traceback
import zlib
from pathlib import Path

import numpy as np

DEFAULT_EPISODES = Path(__file__).resolve().parent / "episodes" / "demo_clean.json"
INSTRUCTION_TYPE = "unseen"
_FATAL_LOG_MARKERS = {
    b"out of memory": "the GPU ran out of memory, rerun with fewer --workers",
    b"oidn error": "the ray-tracing denoiser failed (see ROBOTWIN_OIDN in setup_env.sh)",
}


# ===== Wire format (OpenPI msgpack-numpy, as the official simulator client) =====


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
    if b"__npgeneric__" in obj:
        return np.dtype(obj[b"dtype"]).type(obj[b"data"])
    return obj


class _PolicyClient:
    """One connection to the server's RoboTwin websocket (`/`)."""

    def __init__(self, url: str, timeout_s: float):
        import msgpack
        from websockets.sync.client import connect

        self._msgpack = msgpack
        self._timeout_s = timeout_s
        self._ws = connect(
            url.rstrip("/") + "/",
            compression=None,
            max_size=None,
            open_timeout=timeout_s,
            # timeout_s bounds every reply, so no keepalive pings are needed.
            ping_interval=None,
        )
        self.metadata = self._unpack(self._ws.recv(timeout=timeout_s))

    def _unpack(self, frame):
        # The server reports a policy error as a text frame.
        if isinstance(frame, str):
            raise RuntimeError(f"policy server error: {frame}")
        return self._msgpack.unpackb(frame, object_hook=_unpack_numpy, raw=False)

    def infer(self, observation: dict) -> dict:
        self._ws.send(
            self._msgpack.packb(observation, default=_pack_numpy, use_bin_type=True)
        )
        return self._unpack(self._ws.recv(timeout=self._timeout_s))

    def close(self) -> None:
        self._ws.close()


# ===== RoboTwin environment =====


def _enter_robotwin(root: str, log_path: str) -> None:
    # RoboTwin resolves task configs, assets and descriptions from its root.
    os.chdir(root)
    sys.path[:0] = [root, os.path.join(root, "description", "utils")]
    log = open(log_path, "a", buffering=1)
    # The simulator prints a line per control step, also from native code.
    os.dup2(log.fileno(), 1)
    os.dup2(log.fileno(), 2)
    sys.stdout = sys.stderr = log


def _load_yaml(path: str):
    import yaml

    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def _task_args(task: str, task_config: str) -> dict:
    """Environment arguments as RoboTwin's script/eval_policy.py builds them."""
    from envs import CONFIGS_PATH

    args = _load_yaml(os.path.join(CONFIGS_PATH, f"{task_config}.yml"))
    robots = _load_yaml(os.path.join(CONFIGS_PATH, "_embodiment_config.yml"))
    cameras = _load_yaml(os.path.join(CONFIGS_PATH, "_camera_config.yml"))
    embodiment = args["embodiment"]
    if len(embodiment) == 1:
        left = right = robots[embodiment[0]]["file_path"]
        args["dual_arm_embodied"] = True
    elif len(embodiment) == 3:
        left = robots[embodiment[0]]["file_path"]
        right = robots[embodiment[1]]["file_path"]
        args["embodiment_dis"] = embodiment[2]
        args["dual_arm_embodied"] = False
    else:
        raise ValueError(f"embodiment needs 1 or 3 items, got {embodiment}")
    head_camera = cameras[args["camera"]["head_camera_type"]]
    args.update(
        task_name=task,
        task_config=task_config,
        left_robot_file=left,
        right_robot_file=right,
        left_embodiment_config=_load_yaml(os.path.join(left, "config.yml")),
        right_embodiment_config=_load_yaml(os.path.join(right, "config.yml")),
        head_camera_h=head_camera["h"],
        head_camera_w=head_camera["w"],
        eval_video_log=False,
        eval_mode=True,
        render_freq=0,
    )
    return args


def _load_task(task: str):
    return getattr(importlib.import_module(f"envs.{task}"), task)()


def _expert_solves(env, *, args: dict, index: int, seed: int) -> dict | None:
    """RoboTwin's seed filter: the scripted expert must solve the scene."""
    try:
        env.setup_demo(now_ep_num=index, seed=seed, is_test=True, **args)
        info = env.play_once()
        solved = env.plan_success and env.check_success()
    except Exception as error:
        # An exhausted GPU fails the expert too; that is not an unsolvable scene.
        if "out of memory" in str(error).lower():
            raise
        print(f"seed {seed} rejected: {error!r}")
        return None
    finally:
        try:
            env.close_env()
        except Exception as error:
            print(f"seed {seed} close failed: {error!r}")
    return info["info"] if solved else None


def _restore_expert_state(env, task: str) -> None:
    """Set what three success checks read from the expert's run.

    The official evaluator runs `play_once` on the same task object before each
    episode; these attributes come from the initial scene at its first lines.
    """
    from envs.utils import ArmTag, get_face_prod

    if task == "open_laptop":
        faces_left = get_face_prod(env.laptop.get_pose().q, [1, 0, 0], [1, 0, 0]) > 0
        env.arm_tag = ArmTag("left" if faces_left else "right")
    elif task in ("place_object_scale", "put_object_cabinet"):
        env.arm_tag = ArmTag("right" if env.object.get_pose().p[0] > 0 else "left")
    if task == "put_object_cabinet":
        env.origin_z = env.object.get_pose().p[2]


def _sample_instruction(task: str, *, seed: int, scene_info: dict) -> str:
    from generate_episode_instructions import generate_episode_descriptions

    # RoboTwin samples from the unseeded `random` module; pin it per episode.
    random.seed(f"{task}:{seed}")
    descriptions = generate_episode_descriptions(task, [scene_info], 100)
    return random.choice(descriptions[0][INSTRUCTION_TYPE])


# ===== Workers (one process per task, as the official evaluator) =====


def _append_jsonl(path: str, record: dict) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
        f.flush()
        os.fsync(f.fileno())


def _scan_worker(job: dict) -> None:
    _enter_robotwin(job["robotwin_root"], job["log"])
    env = _load_task(job["task"])
    args = _task_args(job["task"], job["task_config"])
    index, seed = job["start_index"], job["start_seed"]
    while index < job["episodes"]:
        scene_info = _expert_solves(env, args=args, index=index, seed=seed)
        if scene_info is not None:
            instruction = _sample_instruction(
                job["task"], seed=seed, scene_info=scene_info
            )
            _append_jsonl(
                job["output"],
                {"task": job["task"], "seed": seed, "instruction": instruction},
            )
            index += 1
        seed += 1


def _initial_noise(*, noise_seed: int, task: str, seed: int, chunk: int, shape):
    entropy = [noise_seed, zlib.crc32(task.encode()), seed, chunk]
    return np.random.default_rng(entropy).standard_normal(shape, dtype=np.float32)


def _run_episode(env, policy, *, job: dict, args: dict, index: int, episode: dict):
    task, seed = job["task"], episode["seed"]
    output = policy.metadata["output"]
    noise_shape = (output["action_horizon"], output["padded_action_dim"])
    start = time.perf_counter()
    env.setup_demo(now_ep_num=index, seed=seed, is_test=True, **args)
    _restore_expert_state(env, task)
    env.set_instruction(instruction=episode["instruction"])
    policy.infer({"reset": True, "robo_name": "robotwin", "path_to_pi_model": None})
    chunk, infer_ms = 0, []
    while env.take_action_cnt < env.step_lim and not env.eval_success:
        observation = env.get_obs()
        cameras = observation["observation"]
        request = {
            "observation.images.cam_high": cameras["head_camera"]["rgb"],
            "observation.images.cam_left_wrist": cameras["left_camera"]["rgb"],
            "observation.images.cam_right_wrist": cameras["right_camera"]["rgb"],
            "observation.state": observation["joint_action"]["vector"],
            "observation.noise": _initial_noise(
                noise_seed=job["noise_seed"],
                task=task,
                seed=seed,
                chunk=chunk,
                shape=noise_shape,
            ),
            "task": episode["instruction"],
        }
        if job["num_inference_steps"] is not None:
            request["num_inference_steps"] = job["num_inference_steps"]
        reply = policy.infer(request)
        infer_ms.append(reply["server_timing"]["infer_ms"])
        for action in reply["action"]:
            env.take_action(action)
            if env.eval_success:
                break
        chunk += 1
    record = {
        "task": task,
        "index": index,
        "seed": seed,
        "instruction": episode["instruction"],
        "success": bool(env.eval_success),
        "steps": int(env.take_action_cnt),
        "chunks": chunk,
        "infer_ms_mean": float(np.mean(infer_ms)),
        "wall_s": time.perf_counter() - start,
    }
    env.close_env(clear_cache=(index + 1) % args["clear_cache_freq"] == 0)
    return record


def _eval_worker(job: dict) -> None:
    _enter_robotwin(job["robotwin_root"], job["log"])
    env = _load_task(job["task"])
    args = _task_args(job["task"], job["task_config"])
    policy = _PolicyClient(job["url"], job["timeout_s"])
    try:
        for index, episode in job["pending"]:
            record = _run_episode(
                env, policy, job=job, args=args, index=index, episode=episode
            )
            _append_jsonl(job["output"], record)
    finally:
        policy.close()


def _guarded(worker, job: dict) -> None:
    try:
        worker(job)
    except BaseException:
        with open(job["log"], "a", encoding="utf-8") as f:
            traceback.print_exc(file=f)
        raise


# ===== Orchestration =====


def _read_jsonl(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def _check_log(log_path: str, offset: int) -> None:
    """The simulator logs these failures and carries on with degraded frames."""
    with open(log_path, "rb") as f:
        f.seek(offset)
        text = f.read().lower()
    for marker, advice in _FATAL_LOG_MARKERS.items():
        if marker in text:
            raise SystemExit(
                f"{log_path}: {advice}. Results of this run are not valid; "
                "remove its output directory before rerunning."
            )


def _run_pool(*, jobs: list[dict], worker, refresh, workers: int, retries: int) -> None:
    """Run one process per job; `refresh(job)` returns the job's remaining work or None."""
    ctx = multiprocessing.get_context("spawn")
    queue = [(job, 0) for job in jobs]
    running: dict = {}
    last_report = 0.0
    try:
        while queue or running:
            while queue and len(running) < workers:
                job, attempt = queue.pop(0)
                log = Path(job["log"])
                offset = log.stat().st_size if log.is_file() else 0
                process = ctx.Process(target=_guarded, args=(worker, job), daemon=True)
                process.start()
                running[process] = (job, attempt, offset)
            time.sleep(1)
            report = time.time() - last_report > 60
            for process, (job, attempt, offset) in list(running.items()):
                if process.is_alive() and not report:
                    continue
                if Path(job["log"]).is_file():
                    _check_log(job["log"], offset)
                if process.is_alive():
                    continue
                del running[process]
                remaining = refresh(job)
                if remaining is None:
                    continue
                if attempt >= retries:
                    raise SystemExit(
                        f"{job['task']} did not finish after {attempt + 1} attempts "
                        f"(exit code {process.exitcode}); see {job['log']}"
                    )
                queue.append((remaining, attempt + 1))
            if report:
                last_report = time.time()
                names = sorted(job["task"] for job, _, _ in running.values())
                print(
                    f"[{time.strftime('%H:%M:%S')}] running {names}, queued {len(queue)}",
                    flush=True,
                )
    finally:
        for process in running:
            process.terminate()


def _robotwin_commit(root: str) -> str:
    return subprocess.run(
        ["git", "-C", root, "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _scan(args, *, tasks: list[str], pinned: dict, root: str) -> dict:
    """Extend the pinned episodes of each task to `args.episodes` solvable seeds."""
    scan_dir = Path(args.output) / "scan"
    scan_dir.mkdir(parents=True, exist_ok=True)

    def job_for(task: str) -> dict | None:
        found = pinned["tasks"].get(task, []) + _read_jsonl(scan_dir / f"{task}.jsonl")
        if len(found) >= args.episodes:
            return None
        first_seed = 100000 * (1 + pinned["seed"])
        return {
            "task": task,
            "task_config": pinned["task_config"],
            "robotwin_root": root,
            "log": str(scan_dir / f"{task}.log"),
            "output": str(scan_dir / f"{task}.jsonl"),
            "episodes": args.episodes,
            "start_index": len(found),
            "start_seed": found[-1]["seed"] + 1 if found else first_seed,
        }

    jobs = [job for job in map(job_for, tasks) if job is not None]
    if jobs:
        print(f"scanning solvable seeds for {len(jobs)} tasks")
        _run_pool(
            jobs=jobs,
            worker=_scan_worker,
            refresh=lambda job: job_for(job["task"]),
            workers=args.workers,
            retries=args.retries,
        )
    for task in tasks:
        found = _read_jsonl(scan_dir / f"{task}.jsonl")
        pinned["tasks"][task] = pinned["tasks"].get(task, []) + [
            {"seed": e["seed"], "instruction": e["instruction"]} for e in found
        ]
    if jobs:
        pinned["robotwin_commit"] = _robotwin_commit(root)
        Path(args.episode_file).parent.mkdir(parents=True, exist_ok=True)
        Path(args.episode_file).write_text(json.dumps(pinned, indent=1) + "\n")
    for task in tasks:
        (scan_dir / f"{task}.jsonl").unlink(missing_ok=True)
    return pinned


def _load_pinned(args) -> dict:
    path = Path(args.episode_file)
    if path.is_file():
        pinned = json.loads(path.read_text())
        if pinned["task_config"] != args.task_config or pinned["seed"] != args.seed:
            raise SystemExit(
                f"{path} pins {pinned['task_config']} seed {pinned['seed']}; "
                "pass a different --episode-file for another protocol"
            )
        return pinned
    return {
        "task_config": args.task_config,
        "seed": args.seed,
        "instruction_type": INSTRUCTION_TYPE,
        "tasks": {},
    }


def _run_config(args, *, metadata: dict, root: str) -> dict:
    return {
        "model": metadata["model"],
        "dtype": metadata["runtime"]["materialize_dtype"],
        "num_inference_steps": args.num_inference_steps
        or metadata["defaults"]["num_inference_steps"],
        "noise_seed": args.noise_seed,
        "task_config": args.task_config,
        "seed": args.seed,
        "robotwin_commit": _robotwin_commit(root),
    }


def _check_run_config(output: Path, config: dict) -> None:
    path = output / "run.json"
    if path.is_file():
        previous = json.loads(path.read_text())
        if previous != config:
            raise SystemExit(
                f"{output} holds results of another configuration:\n"
                f"  recorded: {previous}\n  current:  {config}"
            )
    path.write_text(json.dumps(config, indent=1) + "\n")


def _evaluate(args, *, tasks: list[str], pinned: dict, root: str) -> list[dict]:
    output = Path(args.output)
    (output / "results").mkdir(parents=True, exist_ok=True)
    (output / "logs").mkdir(exist_ok=True)
    probe = _PolicyClient(args.url, args.timeout_s)
    probe.close()
    _check_run_config(output, _run_config(args, metadata=probe.metadata, root=root))

    def job_for(task: str) -> dict | None:
        result_path = output / "results" / f"{task}.jsonl"
        done = {record["index"] for record in _read_jsonl(result_path)}
        episodes = pinned["tasks"][task][: args.episodes]
        pending = [(i, e) for i, e in enumerate(episodes) if i not in done]
        if not pending:
            return None
        return {
            "task": task,
            "task_config": args.task_config,
            "robotwin_root": root,
            "log": str(output / "logs" / f"{task}.log"),
            "output": str(result_path),
            "pending": pending,
            "url": args.url,
            "timeout_s": args.timeout_s,
            "noise_seed": args.noise_seed,
            "num_inference_steps": args.num_inference_steps,
        }

    # Longest tasks first, so the tail of the run is not one long task.
    step_limits = _load_yaml(os.path.join(root, "task_config", "_eval_step_limit.yml"))
    ordered = sorted(tasks, key=lambda task: -step_limits.get(task, 1000))
    jobs = [job for job in map(job_for, ordered) if job is not None]
    _run_pool(
        jobs=jobs,
        worker=_eval_worker,
        refresh=lambda job: job_for(job["task"]),
        workers=args.workers,
        retries=args.retries,
    )
    return [
        record
        for task in tasks
        for record in _read_jsonl(output / "results" / f"{task}.jsonl")
    ]


def _summarize(records: list[dict], tasks: list[str]) -> None:
    for task in tasks:
        outcomes = [r["success"] for r in records if r["task"] == task]
        print(f"{task:32s} {sum(outcomes):4d} / {len(outcomes)}")
    successes = sum(r["success"] for r in records)
    print(
        f"{'overall':32s} {successes:4d} / {len(records)} "
        f"= {100 * successes / len(records):.1f}%"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robotwin-root", required=True, help="RoboTwin checkout")
    parser.add_argument("--output", required=True, help="Run directory (resumable)")
    parser.add_argument("--url", default="ws://127.0.0.1:30000")
    parser.add_argument("--task-config", default="demo_clean")
    parser.add_argument("--tasks", help="Comma-separated subset (default: all pinned)")
    parser.add_argument("--episodes", type=int, default=10, help="Episodes per task")
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="RoboTwin seed; scenes start at 100000*(1+seed)",
    )
    parser.add_argument(
        "--noise-seed", type=int, default=0, help="Seeds the per-request initial noise"
    )
    parser.add_argument(
        "--num-inference-steps", type=int, help="Denoising steps (default: server's)"
    )
    parser.add_argument("--episode-file", default=str(DEFAULT_EPISODES))
    parser.add_argument("--workers", type=int, default=8, help="Simulator processes")
    parser.add_argument(
        "--retries", type=int, default=2, help="Per task, after a crash"
    )
    parser.add_argument("--timeout-s", type=float, default=600)
    parser.add_argument(
        "--scan-only", action="store_true", help="Pin episodes without evaluating"
    )
    args = parser.parse_args()

    # One BLAS/OpenMP thread per simulator process; workers provide the parallelism.
    for name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(name, "1")
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    root = str(Path(args.robotwin_root).resolve())
    args.output = str(Path(args.output).resolve())
    args.episode_file = str(Path(args.episode_file).resolve())
    Path(args.output).mkdir(parents=True, exist_ok=True)
    pinned = _load_pinned(args)
    tasks = args.tasks.split(",") if args.tasks else sorted(pinned["tasks"])
    if not tasks:
        parser.error("--tasks is required when the episode file pins no task yet")
    pinned = _scan(args, tasks=tasks, pinned=pinned, root=root)
    if args.scan_only:
        return
    records = _evaluate(args, tasks=tasks, pinned=pinned, root=root)
    _summarize(records, tasks)


if __name__ == "__main__":
    main()
