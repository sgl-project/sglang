# SPDX-License-Identifier: Apache-2.0
"""Prepare the public candidate result from private run files."""

import json
import os
import sys
from pathlib import Path

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from recipe_diagnostics import failure_reason
from recipe_publish import LEGACY_CASES, LEGACY_SCHEMA
from recipe_retention import retain


def legacy_result(env, source):
    cases = {
        name: {"status": "not_run", "duration_s": None}
        for name in LEGACY_CASES.values()
    }
    metrics = source / "suite-metrics.jsonl"
    seen = set()
    if metrics.is_symlink() or (
        metrics.exists() and (not metrics.is_file() or metrics.stat().st_size > 8192)
    ):
        raise ValueError("invalid private suite metrics")
    if metrics.is_file():
        for line in metrics.read_text().splitlines():
            row = json.loads(line)
            name = LEGACY_CASES[row["test_file"]]
            if (
                row["kind"] != "file"
                or name in seen
                or row["status"] not in {"pass", "fail"}
            ):
                raise ValueError("invalid private suite record")
            seen.add(name)
            cases[name] = {"status": row["status"], "duration_s": row["duration"]}
    return {
        "schema": LEGACY_SCHEMA,
        "source_sha": env["PPU_CI_SOURCE_SHA"],
        "board": env["PPU_CI_BOARD"],
        "private_retention": env["PPU_LEGACY_RETAINED"] == "true",
        "outcome": "pass" if env["RECIPE_OUTCOME"] == "success" else "fail",
        "cases": cases,
    }


def main():
    env = os.environ.copy()
    source = Path(env["PPU_CI_ARTIFACT_DIR"])
    outcome = env["RECIPE_OUTCOME"]
    partial = outcome in ("failure", "cancelled")
    if env["TIER"] == "legacy":
        result = legacy_result(env, source)
        Path(sys.argv[1]).write_text(json.dumps(result, allow_nan=False) + "\n")
        return 0
    try:
        retain(env)
        retained = True
    except (KeyError, OSError, ValueError, RuntimeError):
        retained = False
    result = {}
    if retained:
        runner_summary = source / "results/summary.json"
        try:
            if runner_summary.is_file() and not runner_summary.is_symlink():
                if runner_summary.stat().st_size > 8192:
                    raise ValueError("unexpected result size")
                result = json.loads(runner_summary.read_text())
        except (PermissionError, json.JSONDecodeError):
            if not partial:
                retained = False
                result = {}
    provenance_fields = {}
    versions_fields = {}
    if retained:
        provenance = source / "provenance.json"
        try:
            if provenance.is_file() and not provenance.is_symlink():
                record = json.loads(provenance.read_text())
                for key in ("runtime_image", "recipe_tree_sha256"):
                    provenance_fields[key] = record[key]
        except (PermissionError, json.JSONDecodeError):
            if not partial:
                retained = False
                result = {}
                provenance_fields = {}
        versions = source / "runtime-versions.json"
        if retained:
            try:
                if (
                    versions.is_file()
                    and not versions.is_symlink()
                    and versions.stat().st_size <= 4096
                ):
                    parsed_versions = json.loads(versions.read_text())
                    if isinstance(parsed_versions, dict) and parsed_versions:
                        versions_fields["runtime_versions"] = parsed_versions
            except (PermissionError, json.JSONDecodeError):
                if not partial:
                    retained = False
                    result = {}
                    provenance_fields = {}
                    versions_fields = {}
    if outcome == "success" and result.get("outcome") != "pass":
        outcome = "failure"
    if outcome != "success" or not retained:
        result["failure_phase"] = (
            failure_reason(source) if retained else "private_retention"
        )
    skip_wheel_install = env.get("PPU_CI_SKIP_WHEEL_INSTALL") == "true"
    result.update(
        schema="ppu-sanity/v1",
        tier=env["TIER"],
        model=env["MODEL_KEY"],
        source_sha=env["PPU_CI_SOURCE_SHA"],
        private_retention=retained,
        route="prebuilt-image"
        if skip_wheel_install
        else "native-build + sglang-release-runtime",
        outcome="pass" if outcome == "success" and retained else "fail",
    )
    if env.get("PPU_CI_BOARD") == "OAM-810E":
        result["board"] = "OAM-810E"
    if retained:
        result.update(provenance_fields)
        result.update(versions_fields)
    Path(sys.argv[1]).write_text(json.dumps(result, allow_nan=False) + "\n")
    return int(result["outcome"] != "pass")


if __name__ == "__main__":
    raise SystemExit(main())
