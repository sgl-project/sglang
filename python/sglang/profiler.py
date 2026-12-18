"""
Run live profiling.

Usage:
python3 -m sglang.profiler
"""

import argparse
import json
import os
import time
from argparse import ArgumentParser
from pathlib import Path
from typing import Any, Dict, List, Optional

import requests

from sglang.srt.environ import envs

PROFILER_DIR = envs.SGLANG_TORCH_PROFILER_DIR.get()


def _parse_profiler_kwargs(raw: str) -> Dict[str, Any]:
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as e:
        raise argparse.ArgumentTypeError(
            f"Invalid JSON for --profiler-kwargs: {e}"
        ) from e
    if not isinstance(value, dict):
        raise argparse.ArgumentTypeError(
            f"--profiler-kwargs must be a JSON object (dict), got {type(value).__name__}"
        )
    return value


def run_profile(
    url: Optional[str],
    num_steps: int,
    activities: List[str],
    output_dir: Optional[str] = None,
    profile_by_stage: bool = False,
    merge_profiles: bool = False,
    profile_prefix: Optional[str] = None,
    start_step: Optional[int] = None,
    admin_api_key: Optional[str] = None,
    profiler_kwargs: Optional[Dict[str, Any]] = None,
) -> str:
    if profiler_kwargs is not None and not isinstance(profiler_kwargs, dict):
        raise TypeError(
            f"profiler_kwargs must be a dict, got {type(profiler_kwargs).__name__}"
        )
    if output_dir is None:
        output_dir = PROFILER_DIR
    admin_api_key = admin_api_key or envs.SGLANG_ADMIN_API_KEY.get()

    output_dir = Path(os.path.abspath(os.path.normpath(output_dir))) / str(time.time())
    output_dir.mkdir(exist_ok=True, parents=True)

    print(f"Dump profiling traces to {output_dir}")
    print(
        f"Waiting for {num_steps} steps and the trace to be flushed.... ({profile_by_stage=})"
    )

    # Dump server args.
    file_path = Path(output_dir) / "server_args.json"
    if not file_path.exists():
        response = requests.get(url + "/server_info")
        response.raise_for_status()
        server_args_data = response.json()
        with open(file_path, "w") as file:
            file.write(json.dumps(server_args_data))

    # Start profiler. The API replies when all steps are processed
    # and files are generated.
    json_data = {
        "output_dir": str(output_dir),
        "num_steps": str(num_steps),
        "activities": activities,
        "profile_by_stage": profile_by_stage,
        "merge_profiles": merge_profiles,
        "profile_prefix": profile_prefix,
    }
    if start_step is not None:
        json_data["start_step"] = str(start_step)
    if profiler_kwargs is not None:
        json_data["profiler_kwargs"] = profiler_kwargs

    response = requests.post(
        url=url + "/start_profile",
        json=json_data,
        headers={"Authorization": f"Bearer {admin_api_key}"} if admin_api_key else {},
    )
    response.raise_for_status()

    trace_link = str(output_dir)
    return trace_link


if __name__ == "__main__":
    parser = ArgumentParser(
        description="Run live profiling on a running SGLang server."
    )
    parser.add_argument(
        "--url",
        type=str,
        default="http://localhost:30000",
        help="Server or API base url if not using http host and port.",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Profile directory to dump profile traces.",
    )
    parser.add_argument(
        "--num-steps",
        type=int,
        default=5,
        help="The number of forward steps to profile.",
    )
    parser.add_argument(
        "--profile-by-stage",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Whether to profile prefill and decode separately",
    )
    parser.add_argument(
        "--profile-prefix",
        type=str,
        help="The prefix of this profiler file.",
    )
    parser.add_argument(
        "--cpu",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Whether to profile CPU activity",
    )
    parser.add_argument(
        "--gpu",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Whether to profile GPU activity",
    )
    parser.add_argument(
        "--mem",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Whether to profile memory usage (https://pytorch.org/memory_viz)",
    )
    parser.add_argument(
        "--rocprof",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Whether to trigger ROCm rocprofv3 --selected-regions via roctxProfilerResume/Pause",
    )
    parser.add_argument(
        "--rpd",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Whether to use ROCM rpd profiler (https://github.com/ROCm/rocmProfileData)",
    )
    parser.add_argument(
        "--merge-profiles",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Whether to merge profiles from all ranks into a single trace file",
    )
    parser.add_argument(
        "--admin-api-key",
        type=str,
        default=None,
        help="The server's --admin-api-key, which /start_profile requires (default: SGLANG_ADMIN_API_KEY).",
    )
    parser.add_argument(
        "--profiler-kwargs",
        type=_parse_profiler_kwargs,
        default=None,
        help="JSON dictionary of extra backend-specific profiler options.",
    )

    args = parser.parse_args()
    activities = []
    if args.cpu:
        activities.append("CPU")
    if args.gpu:
        activities.append("GPU")
    if args.mem:
        activities.append("MEM")
    if args.rocprof:
        activities.append("ROCPROF")
    if args.rpd:
        activities.append("RPD")

    run_profile(
        url=args.url,
        num_steps=args.num_steps,
        activities=activities,
        output_dir=args.output_dir,
        profile_by_stage=args.profile_by_stage,
        profile_prefix=args.profile_prefix,
        merge_profiles=args.merge_profiles,
        admin_api_key=args.admin_api_key,
        profiler_kwargs=args.profiler_kwargs,
    )
