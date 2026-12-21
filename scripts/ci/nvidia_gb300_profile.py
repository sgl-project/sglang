"""Resolve the rootless GB300 profile after native workflow admission.

The native caller owns admission and per-run opt-in. This guard checks source,
artifact and suite compatibility before allocating a GPU job. It accepts an
explicitly opted-in maintainer branch dispatch, or the scheduled run of
nv-oss-ci-hub-gb300.yml on main.
"""

import json
import os
import re
import subprocess
from pathlib import Path

import yaml

SUITE = "base-c-test-4-gpu-gb300"


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _object(environ, name):
    try:
        value = json.loads(environ[name])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"{name} must be a JSON object") from error
    _require(isinstance(value, dict), f"{name} must be a JSON object")
    return value


def load_profile():
    path = Path(__file__).with_name("runner_configs.yml")
    return yaml.safe_load(path.read_text())["execution_profiles"]["nvidia-gb300"]


def validate(environ, checkout_head, profile=None):
    expected = environ.get("EXPECTED_HEAD", "")
    _require(re.fullmatch(r"[0-9a-f]{40}", expected), "Expected a full source SHA")
    _require(checkout_head == expected, "Checkout differs from the admitted source")
    _require(
        environ.get("GITHUB_REPOSITORY") == "sgl-project/sglang",
        "The NVIDIA profile is enabled only in upstream SGLang",
    )
    event = environ.get("GITHUB_EVENT_NAME")
    _require(
        event in ("workflow_dispatch", "schedule"),
        "The NVIDIA pilot requires a maintainer branch dispatch or a scheduled run",
    )
    # Scheduled runs always use the default branch; the check keeps it that way.
    _require(
        event != "schedule" or environ.get("GITHUB_REF") == "refs/heads/main",
        "A scheduled NVIDIA run must test main",
    )
    for name, value in {
        "LOGICAL_RUNNER": "4-gpu-gb300",
        "SUITE_NAME": SUITE,
        "SCHEDULED": "false",
        "SKIP_PREBUILT_RUST_EXT": "false",
        "EXTRA_PYTEST_PATH": "",
        "WARMUP_DEEP_GEMM_MODELS": "",
        "WARMUP_SERVER_MODELS": "",
        "RUST_ARTIFACT": "rust-ext-aarch64",
        "ROUTER_ARTIFACT": "sgl-router-aarch64",
    }.items():
        _require(environ.get(name) == value, f"Unsupported NVIDIA profile {name}")
    caller = _object(environ, "CALLER_INPUTS")
    _require(
        caller.get("enable_nvidia_gb300") is True, "Explicit per-run opt-in is required"
    )
    _require(caller.get("git_ref", "") == "", "Unexpected source override")
    _require(
        caller.get("runner_filter") in (None, "", "all", "4-gpu-gb300"),
        "Caller excludes the GB300 suite",
    )
    changes = _object(environ, "CHECK_CHANGES")
    _require(
        changes.get("main_package") == "true" or changes.get("sgl_kernel") == "true",
        "Native change detection did not select CUDA tests",
    )
    # Other suites retain their native planner entries; only this suite is run
    # through the NVIDIA execution profile.
    plan = _object(environ, "PARTITIONS").get(SUITE)
    _require(isinstance(plan, dict), "Missing GB300 partition plan")
    size, arr, parallel = plan.get("size"), plan.get("arr"), plan.get("max_parallel")
    _require(type(size) is int and 0 < size <= 256, "Invalid partition count")
    _require(
        isinstance(arr, list)
        and all(type(part) is int for part in arr)
        and arr == list(range(size)),
        "The plan must cover every partition exactly once",
    )
    _require(type(parallel) is int and 1 <= parallel <= size, "Invalid parallelism")
    profile = load_profile() if profile is None else profile
    _require(profile.get("suite") == SUITE, "Execution profile has a different suite")
    _require(profile.get("uid") == 1001, "Execution requires UID 1001")
    _require(
        type(profile.get("max_parallel")) is int and profile["max_parallel"] == 1,
        "Initial rollout serializes shards",
    )
    _require(
        re.fullmatch(
            r"lmsysorg/sglang-ci@sha256:[0-9a-f]{64}", profile.get("image", "")
        ),
        "Expected a digest-pinned public SGLang CI image",
    )
    _require(
        re.fullmatch(r"[a-z0-9][a-z0-9-]+", profile.get("runs_on", "")),
        "Expected one physical runner label",
    )
    return {
        "runs_on": profile["runs_on"],
        "max_parallel": str(profile["max_parallel"]),
        "container": json.dumps(
            {"image": profile["image"], "options": "--user 1001"},
            separators=(",", ":"),
        ),
    }


def main():
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    for name, value in validate(os.environ, head).items():
        print(f"{name}={value}")


if __name__ == "__main__":
    main()
