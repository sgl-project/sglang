# SPDX-License-Identifier: Apache-2.0
"""Publish the same allowlisted evidence to Console, Artifact, and Job Summary."""

import argparse
import json
import math
import os
import re
import sys
from pathlib import Path

_SCRIPT_DIR = str(Path(__file__).resolve().parent)
if _SCRIPT_DIR not in sys.path:
    sys.path.insert(0, _SCRIPT_DIR)

from recipe_diagnostics import PHASES

MODEL_POLICY_ROOT = Path(__file__).resolve().parents[3] / "test/ppu/policy/models"


def _model_policy_root():
    override = os.environ.get("PPU_CI_POLICY_ROOT")
    if override:
        return Path(override)
    return MODEL_POLICY_ROOT


ALLOWED_ROUTES = {
    "native-build + sglang-release-runtime",
    "prebuilt-image",
}
VERSION_KEYS = {"sglang", "sgl_kernel", "torch"}
VERSION_RE = re.compile(
    r"\d+(?:\.\d+){1,3}(?:(?:a|b|rc|\.post|\.dev)\d+){0,2}(?:\+[A-Za-z0-9_-]{1,24})?"
)
LEGACY_SCHEMA = "ppu-legacy-sanity/v1"
LEGACY_CASES = {
    "test_basic_sanity_dflash.py": "dflash",
    "test_basic_sanity_eagle3.py": "eagle3",
}
FAST = {"layer_override", "fallback_reason"}
NIGHTLY = {
    "gsm8k_score",
    "gsm8k_correct",
    "gsm8k_count",
    "golden_score",
    "accuracy_within_band",
    "baseline_established",
    "kv_gauge_zero_verified",
    "c1_passed",
    "c16_passed",
    "eval_s",
    "bench_s",
    "cache_mode",
}
BASE = {
    "outcome",
    "queue_s",
    "cold_start_s",
    "config_digest",
    "parser_checked",
    "sse_verified",
}


def validate_legacy(payload):
    if set(payload) != {
        "schema",
        "source_sha",
        "board",
        "outcome",
        "private_retention",
        "cases",
    } or (
        payload["schema"] != LEGACY_SCHEMA
        or not re.fullmatch(r"[0-9a-f]{40}", payload["source_sha"])
        or payload["board"] not in {"ZW-M890P", "OAM-810E"}
        or payload["outcome"] not in {"pass", "fail"}
        or type(payload["private_retention"]) is not bool
        or type(payload["cases"]) is not dict
        or set(payload["cases"]) != set(LEGACY_CASES.values())
    ):
        raise ValueError("invalid legacy run identity")
    for case in payload["cases"].values():
        if type(case) is not dict or set(case) != {"status", "duration_s"}:
            raise ValueError("invalid legacy case")
        status = case["status"]
        duration = case["duration_s"]
        if status == "not_run" and duration is None:
            continue
        if (
            status not in {"pass", "fail"}
            or type(duration) not in (int, float)
            or not math.isfinite(duration)
            or not 0 <= duration <= 3600
        ):
            raise ValueError("invalid legacy case evidence")
    if payload["outcome"] == "pass" and (
        not payload["private_retention"]
        or any(case["status"] != "pass" for case in payload["cases"].values())
    ):
        raise ValueError("legacy pass lacks evidence")


def _unquote_yaml_scalar(raw: str) -> str:
    text = raw.strip()
    if not text:
        return ""
    if text[0] in ("'", '"'):
        q = text[0]
        end = text.find(q, 1)
        if end != -1:
            return text[1:end].strip()
    if " #" in text:
        text = text.split(" #", 1)[0].strip()
    elif text.startswith("#"):
        return ""
    return text


def _extract_top_scalars(text: str) -> dict[str, str]:
    scalars: dict[str, str] = {}
    for line in text.splitlines():
        if not line or line[0].isspace() or line.lstrip().startswith("#"):
            continue
        match = re.match(r"""^['"]?([A-Za-z0-9_]+)['"]?\s*:\s*(.*)$""", line)
        if match:
            scalars[match.group(1)] = _unquote_yaml_scalar(match.group(2))
    return scalars


def _extract_golden_model_key(recipe_text: str, variant: str) -> str | None:
    top_golden: str | None = None
    var_golden: str | None = None
    top_asset: str | None = None
    var_asset: str | None = None
    section: str | None = None
    var_indent: int | None = None
    in_target_variant = False
    target_indent: int | None = None
    ppu_child_indent: int | None = None
    var_child_indent: int | None = None
    in_ppu_assets = False
    ppu_assets_indent: int | None = None
    in_var_assets = False
    var_assets_indent: int | None = None

    for line in recipe_text.splitlines():
        if not line.strip() or line.lstrip().startswith("#"):
            continue
        indent = len(line) - len(line.lstrip(" "))
        stripped = line.strip()
        if indent == 0:
            section = None
            in_target_variant = False
            var_indent = None
            target_indent = None
            ppu_child_indent = None
            var_child_indent = None
            in_ppu_assets = False
            ppu_assets_indent = None
            in_var_assets = False
            var_assets_indent = None
            top_match = re.match(r"""^['"]?(ppu|variants)['"]?\s*:\s*(.*)$""", stripped)
            if top_match:
                section = top_match.group(1)
            continue
        if section == "ppu":
            if (
                in_ppu_assets
                and ppu_assets_indent is not None
                and indent > ppu_assets_indent
            ):
                am = re.match(r"""^['"]?model['"]?\s*:\s*(.+)$""", stripped)
                if am:
                    top_asset = _unquote_yaml_scalar(am.group(1)) or None
                continue
            in_ppu_assets = False
            if ppu_child_indent is None or indent <= ppu_child_indent:
                ppu_child_indent = indent
                gm = re.match(r"""^['"]?golden_model_key['"]?\s*:\s*(.+)$""", stripped)
                if gm:
                    top_golden = _unquote_yaml_scalar(gm.group(1)) or None
                    continue
                assets_m = re.match(r"""^['"]?assets['"]?\s*:\s*(.*)$""", stripped)
                if assets_m:
                    rest = assets_m.group(1).strip()
                    if rest.startswith("{"):
                        inline_a = re.search(
                            r"""['"]?model['"]?\s*:\s*([^,}]+)""", rest
                        )
                        if inline_a:
                            top_asset = _unquote_yaml_scalar(inline_a.group(1)) or None
                    elif not rest or rest.startswith("#"):
                        in_ppu_assets = True
                        ppu_assets_indent = indent
        elif section == "variants":
            if var_indent is None or indent <= var_indent:
                var_indent = indent
                in_target_variant = False
                var_child_indent = None
                in_var_assets = False
                var_assets_indent = None
                vm = re.match(r"""^['"]?([A-Za-z0-9_.-]+)['"]?\s*:\s*(.*)$""", stripped)
                in_target_variant = bool(vm and vm.group(1) == variant)
                target_indent = indent
                if in_target_variant and vm:
                    rest = vm.group(2).strip()
                    if rest.startswith("{"):
                        inline = re.search(
                            r"""['"]?golden_model_key['"]?\s*:\s*([^,}]+)""", rest
                        )
                        if inline:
                            var_golden = _unquote_yaml_scalar(inline.group(1)) or None
                        inline_a = re.search(
                            r"""['"]?model['"]?\s*:\s*([^,}]+)""", rest
                        )
                        if inline_a:
                            var_asset = _unquote_yaml_scalar(inline_a.group(1)) or None
                continue
            if (
                in_target_variant
                and target_indent is not None
                and indent > target_indent
            ):
                if (
                    in_var_assets
                    and var_assets_indent is not None
                    and indent > var_assets_indent
                ):
                    am = re.match(r"""^['"]?model['"]?\s*:\s*(.+)$""", stripped)
                    if am:
                        var_asset = _unquote_yaml_scalar(am.group(1)) or None
                    continue
                in_var_assets = False
                if var_child_indent is None or indent <= var_child_indent:
                    var_child_indent = indent
                    gm = re.match(
                        r"""^['"]?golden_model_key['"]?\s*:\s*(.+)$""", stripped
                    )
                    if gm:
                        var_golden = _unquote_yaml_scalar(gm.group(1)) or None
                        continue
                    assets_m = re.match(r"""^['"]?assets['"]?\s*:\s*(.*)$""", stripped)
                    if assets_m:
                        rest = assets_m.group(1).strip()
                        if rest.startswith("{"):
                            inline_a = re.search(
                                r"""['"]?model['"]?\s*:\s*([^,}]+)""", rest
                            )
                            if inline_a:
                                var_asset = (
                                    _unquote_yaml_scalar(inline_a.group(1)) or None
                                )
                        elif not rest or rest.startswith("#"):
                            in_var_assets = True
                            var_assets_indent = indent
    return var_golden or top_golden or var_asset or top_asset


def _policy_header(policy_path: Path) -> dict[str, str]:
    if policy_path.is_symlink() or not policy_path.is_file():
        raise ValueError("invalid policy path")
    scalars = _extract_top_scalars(policy_path.read_text(encoding="utf-8"))
    hardware = scalars.get("hardware", "")
    if hardware not in {"zhenwu_m890", "zhenwu_810e"}:
        raise ValueError("missing hardware in policy")
    expected_board = "OAM-810E" if hardware == "zhenwu_810e" else "ZW-M890P"
    chip = "810e" if hardware == "zhenwu_810e" else "890p"
    return {
        "hardware": hardware,
        "expected_board": expected_board,
        "chip": chip,
        "recipe": scalars.get("recipe", ""),
        "variant": scalars.get("variant") or "default",
    }


def _policy_contract(policy_path: Path) -> dict[str, object]:
    header = _policy_header(policy_path)
    recipe_rel = header["recipe"]
    if not recipe_rel:
        raise ValueError("missing recipe in policy")
    chip = header["chip"]
    variant = header["variant"]

    repo_root = Path(policy_path).resolve().parents[4]
    recipes_root = (repo_root / "test/ppu/recipes").resolve()
    recipe_path = repo_root / recipe_rel
    if recipe_path.is_symlink() or not recipe_path.is_file():
        raise ValueError("invalid recipe path in policy")
    recipe_resolved = recipe_path.resolve()
    try:
        recipe_resolved.relative_to(recipes_root)
    except ValueError as exc:
        raise ValueError("recipe path escapes test/ppu/recipes") from exc

    golden_key = _extract_golden_model_key(
        recipe_resolved.read_text(encoding="utf-8"), variant
    )
    golden_path: Path | None = None
    expected_golden_score: float | None = None
    if golden_key:
        candidate = repo_root / "test/ppu/golden" / f"accuracy_{golden_key}_{chip}.json"
        if candidate.is_symlink():
            raise ValueError("symlink golden file is forbidden")
        if candidate.exists():
            if not candidate.is_file():
                raise ValueError("invalid golden file")
            doc = json.loads(candidate.read_text(encoding="utf-8"))
            score = doc.get("score")
            if (
                not isinstance(doc, dict)
                or doc.get("schema_version") != 2
                or doc.get("chip") != chip
                or doc.get("model") != golden_key
                or type(score) not in (int, float)
                or not math.isfinite(score)
                or not 0 <= score <= 1
            ):
                raise ValueError("invalid checked-in golden file")
            golden_path = candidate
            expected_golden_score = float(score)

    return {
        "hardware": header["hardware"],
        "expected_board": header["expected_board"],
        "chip": chip,
        "variant": variant,
        "golden_model_key": golden_key,
        "golden_path": golden_path,
        "expected_golden_score": expected_golden_score,
    }


def validate(payload):
    if type(payload) is not dict:
        raise ValueError("invalid result")
    if payload.get("schema") == LEGACY_SCHEMA:
        validate_legacy(payload)
        return
    meta = {
        "schema",
        "model",
        "tier",
        "source_sha",
        "runtime_image",
        "runtime_versions",
        "route",
        "failure_phase",
        "private_retention",
        "recipe_tree_sha256",
    }
    tier = payload.get("tier")
    if "board" in payload:
        if payload["board"] != "OAM-810E":
            raise ValueError("unexpected Recipe board")
        meta.add("board")
    tier_fields = {"fast_sanity": FAST, "model_sanity": NIGHTLY}.get(tier)
    if tier_fields is None or set(payload) - (meta | BASE | tier_fields):
        raise ValueError("unexpected result field")
    policy_path = _model_policy_root() / f"{payload['model']}.yaml"
    if (
        payload["schema"] != "ppu-sanity/v1"
        or not re.fullmatch(r"[a-z0-9][a-z0-9.-]*", payload["model"])
        or not policy_path.is_file()
        or payload["route"] not in ALLOWED_ROUTES
        or not re.fullmatch(r"[0-9a-f]{40}", payload["source_sha"])
        or payload["outcome"] not in {"pass", "fail"}
        or type(payload["private_retention"]) is not bool
    ):
        raise ValueError("invalid run identity")
    if tier == "model_sanity":
        contract = _policy_contract(policy_path)
        expected_board = contract["expected_board"]
        expected_golden_score = contract["expected_golden_score"]
    else:
        expected_board = _policy_header(policy_path)["expected_board"]
        expected_golden_score = None
    if payload.get("board", "ZW-M890P") != expected_board:
        raise ValueError("unexpected Recipe board for policy hardware")
    for key in ("recipe_tree_sha256", "config_digest"):
        if key in payload and not re.fullmatch(r"[0-9a-f]{64}", payload[key]):
            raise ValueError("invalid digest")
    if "runtime_image" in payload and not re.fullmatch(
        r"@sha256:[0-9a-f]{64}", payload["runtime_image"]
    ):
        raise ValueError("invalid image identity")
    if "runtime_versions" in payload:
        versions = payload["runtime_versions"]
        if (
            type(versions) is not dict
            or not versions
            or set(versions) - VERSION_KEYS
            or any(
                type(val) is not str or not VERSION_RE.fullmatch(val)
                for val in versions.values()
            )
        ):
            raise ValueError("invalid runtime versions")
    for key in (
        "queue_s",
        "cold_start_s",
        "eval_s",
        "bench_s",
        "gsm8k_score",
        "golden_score",
    ):
        if key in payload:
            number = payload[key]
            ceiling = 1 if "score" in key else 86400
            if (
                type(number) not in (int, float)
                or not math.isfinite(number)
                or not 0 <= number <= ceiling
            ):
                raise ValueError("invalid numeric evidence")
    for key in (
        "parser_checked",
        "sse_verified",
        "accuracy_within_band",
        "baseline_established",
        "kv_gauge_zero_verified",
        "c1_passed",
        "c16_passed",
    ):
        if key in payload and type(payload[key]) is not bool:
            raise ValueError("invalid Boolean evidence")
    for key, allowed in {
        "layer_override": (None, 2),
        "fallback_reason": ("server_exit", "readiness_timeout"),
        "cache_mode": ("sanity_throughput_guard",),
        "failure_phase": (*sorted(PHASES), "unknown"),
    }.items():
        if key in payload and payload[key] not in allowed:
            raise ValueError("invalid status")
    if "gsm8k_count" in payload and (
        type(payload["gsm8k_count"]) is not int or payload["gsm8k_count"] != 1319
    ):
        raise ValueError("invalid GSM8K count")
    if "gsm8k_correct" in payload and (
        type(payload["gsm8k_correct"]) is not int
        or not 0 <= payload["gsm8k_correct"] <= 1319
    ):
        raise ValueError("invalid correct count")
    if tier == "model_sanity" and expected_golden_score is None:
        if (
            payload.get("baseline_established") is True
            or "golden_score" in payload
            or "accuracy_within_band" in payload
        ):
            raise ValueError(
                "missing checked-in golden cannot claim a golden comparison"
            )
    if payload["outcome"] == "pass":
        collecting_baseline = (
            tier == "model_sanity"
            and expected_golden_score is None
            and expected_board == "OAM-810E"
            and payload.get("baseline_established") is False
        )
        if (
            tier == "model_sanity"
            and expected_golden_score is None
            and not collecting_baseline
        ):
            raise ValueError("missing checked-in golden for model_sanity")
        required = (
            (meta - {"failure_phase", "runtime_versions"})
            | BASE
            | (tier_fields - {"fallback_reason"})
        )
        if payload["route"] == "prebuilt-image":
            required = required | {"runtime_versions"}
        comparison_fields = {"golden_score", "accuracy_within_band"}
        if collecting_baseline:
            required -= comparison_fields
        if (
            not required.issubset(payload)
            or "failure_phase" in payload
            or not all(
                payload[key]
                for key in ("private_retention", "parser_checked", "sse_verified")
            )
        ):
            raise ValueError("passing result lacks evidence")
        if (
            payload["route"] == "prebuilt-image"
            and "sglang" not in payload["runtime_versions"]
        ):
            raise ValueError("prebuilt-image pass lacks sglang version fingerprint")
        if (
            tier == "fast_sanity"
            and "fallback_reason" in payload
            and payload["layer_override"] is not None
        ):
            raise ValueError("fallback result retained a layer override")
        if tier == "model_sanity" and (
            not all(
                payload[key]
                for key in (
                    "kv_gauge_zero_verified",
                    "c1_passed",
                    "c16_passed",
                )
            )
            or payload["gsm8k_correct"] != round(payload["gsm8k_score"] * 1319)
        ):
            raise ValueError("passing nightly result did not meet gate")
        if collecting_baseline:
            if comparison_fields & payload.keys():
                raise ValueError(
                    "baseline collection must not claim a golden comparison"
                )
        elif tier == "model_sanity" and (
            not payload["baseline_established"]
            or not payload["accuracy_within_band"]
            or not math.isclose(
                payload["golden_score"],
                expected_golden_score,
                rel_tol=0.0,
                abs_tol=1e-9,
            )
            or abs(payload["gsm8k_score"] - expected_golden_score) > 0.02
        ):
            raise ValueError("passing nightly result did not meet golden gate")


def publish(payload, artifact, summary, console):
    validate(payload)
    canonical = json.dumps(payload, sort_keys=True, allow_nan=False)
    artifact.parent.mkdir(parents=True, exist_ok=True)
    with artifact.open("x", encoding="utf-8") as output:
        output.write(canonical + "\n")
    with summary.open("a", encoding="utf-8") as output:
        title = (
            "PPU Single-Device Sanity"
            if payload["schema"] == LEGACY_SCHEMA
            else "PPU Recipe Sanity"
        )
        output.write(f"## {title}\n\n```json\n" + canonical + "\n```\n")
    print(canonical, file=console)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("source", nargs="?", type=Path)
    parser.add_argument("artifact", nargs="?", type=Path)
    parser.add_argument("summary", nargs="?", type=Path)
    parser.add_argument("--verify-only", action="store_true")
    parser.add_argument("--check-board", nargs=2, metavar=("MODEL_KEY", "BOARD"))
    parser.add_argument("--cluster-outcome", default=None)
    args = parser.parse_args()
    if args.check_board is not None:
        model_key, board = args.check_board
        try:
            if not re.fullmatch(r"[a-z0-9][a-z0-9.-]*", model_key) or board not in {
                "ZW-M890P",
                "OAM-810E",
            }:
                raise ValueError("invalid board check arguments")
            contract = _policy_header(_model_policy_root() / f"{model_key}.yaml")
            if contract["expected_board"] != board:
                raise ValueError("policy hardware mismatches requested board")
        except (ValueError, OSError, RecursionError):
            print("PPU board check rejected", file=sys.stderr)
            return 1
        return 0
    if args.source is None:
        parser.error("publishing requires a source result path")
    if not args.verify_only and (args.artifact is None or args.summary is None):
        parser.error("publishing requires the artifact and summary paths")
    try:
        if args.source.stat().st_size > 8192 or args.source.is_symlink():
            raise ValueError("invalid result file")
        record = json.loads(args.source.read_text())
        if args.verify_only:
            validate(record)
            if record["source_sha"] != os.environ["PPU_CI_SOURCE_SHA"]:
                raise ValueError("unmatched evidence source revision")
            if record["schema"] == LEGACY_SCHEMA:
                if record["board"] != os.environ["PPU_CI_BOARD"]:
                    raise ValueError("unmatched legacy board")
            else:
                if record.get("board", "ZW-M890P") != os.environ.get(
                    "PPU_CI_BOARD", "ZW-M890P"
                ):
                    raise ValueError("unmatched Recipe board")
                expected_model = os.environ.get("MODEL_KEY")
                expected_tier = os.environ.get("TIER")
                if args.cluster_outcome is not None and (
                    not expected_model or not expected_tier
                ):
                    raise ValueError("missing expected model or tier")
                if expected_model and record["model"] != expected_model:
                    raise ValueError("unmatched model key")
                if expected_tier and record["tier"] != expected_tier:
                    raise ValueError("unmatched recipe tier")
            if args.cluster_outcome is not None:
                if args.cluster_outcome not in {
                    "success",
                    "failure",
                    "cancelled",
                    "skipped",
                }:
                    raise ValueError("invalid cluster outcome")
                if args.cluster_outcome == "success" and record["outcome"] != "pass":
                    raise ValueError("cluster step succeeded without passing evidence")
        else:
            publish(record, args.artifact, args.summary, sys.stdout)
    except (ValueError, OSError, KeyError, TypeError, OverflowError, RecursionError):
        print("PPU result rejected by the public evidence gate", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
