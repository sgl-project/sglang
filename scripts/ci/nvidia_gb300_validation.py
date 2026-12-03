"""Validate the fixed scope of the NVIDIA native-suite qualification caller.

This is an input guard, not a replacement for the pinned maintainer-approval gate.
The GPU stage consumes only the route emitted after these checks pass.
"""

import json
import os
import re
import subprocess

SUITE = "base-c-test-4-gpu-gb300"
RUNNER = "nvoss-sg-l-gb300-4-a"
IMAGE = (
    "lmsysorg/sglang-ci@sha256:"
    "a4da453ad9079d9e3aef2ba28d7be883a64f867dd40a3249cf41748566c9aded"
)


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


def validate(environ, checkout_head):
    """Reject scope overrides before a GPU job can be allocated."""
    expected = environ.get("EXPECTED_HEAD", "")
    _require(re.fullmatch(r"[0-9a-f]{40}", expected), "Expected a full PR head SHA")
    _require(checkout_head == expected, "Checkout is not the approved PR head")
    required = {
        "GITHUB_REPOSITORY": "sgl-project/sglang",
        "GITHUB_EVENT_NAME": "pull_request",
        "GITHUB_BASE_REF": "main",
        "LOGICAL_RUNNER": "4-gpu-gb300",
        "SUITE_NAME": SUITE,
        "SCHEDULED": "false",
        "SKIP_PREBUILT_RUST_EXT": "false",
        "EXTRA_PYTEST_PATH": "",
        "WARMUP_DEEP_GEMM_MODELS": "",
        "WARMUP_SERVER_MODELS": "",
        "RUN_TIMEOUT_MINUTES": "150",
        "TIMEOUT_PER_FILE": "7200",
        "JOB_TIMEOUT_MINUTES": "240",
        "RUST_ARTIFACT": "rust-ext-aarch64",
        "ROUTER_ARTIFACT": "sgl-router-aarch64",
    }
    for name, value in required.items():
        _require(
            environ.get(name) == value,
            f"Unexpected {name}; validation is fixed to GB300 base-c",
        )
    caller = _object(environ, "CALLER_INPUTS")
    _require(
        set(caller) == {"git_ref", "run_all_tests", "runner_filter"}
        and caller.get("git_ref") == expected
        and caller.get("run_all_tests") is True
        and caller.get("runner_filter") == "4-gpu-gb300",
        "Caller must select the current head and complete GB300 suite without overrides",
    )
    changes = _object(environ, "CHECK_CHANGES")
    _require(
        changes.get("main_package") == "true", "Native suite execution must be enabled"
    )
    _require(
        changes.get("sgl_kernel", "") in ("", "false"),
        "This validation uses released kernel wheels",
    )
    _require(
        changes.get("continue_on_error") == "true",
        "All registered files must be attempted",
    )
    partitions = _object(environ, "PARTITIONS")
    # The native planner also emits base-a sanity metadata; no job in this
    # caller executes that suite. Reject any other unexpected dispatch scope.
    _require(
        SUITE in partitions and set(partitions) <= {SUITE, "base-a-test-1-gpu-small"},
        "Unexpected suite in the native partition plan",
    )
    plan = partitions[SUITE]
    _require(isinstance(plan, dict), "Invalid native partition plan")
    size, arr, parallel = plan.get("size"), plan.get("arr"), plan.get("max_parallel")
    _require(type(size) is int and 0 < size <= 256, "Invalid partition count")
    _require(
        isinstance(arr, list)
        and all(type(part) is int for part in arr)
        and arr == list(range(size)),
        "Native partition plan must cover every partition exactly once",
    )
    _require(
        type(parallel) is int and 1 <= parallel <= size, "Invalid native parallelism"
    )
    return {
        "runs_on": RUNNER,
        "container": json.dumps(
            {"image": IMAGE, "options": "--user 1001"}, separators=(",", ":")
        ),
    }


def main():
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    for name, value in validate(os.environ, head).items():
        print(f"{name}={value}")


if __name__ == "__main__":
    main()
