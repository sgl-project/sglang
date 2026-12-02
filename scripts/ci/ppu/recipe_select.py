# SPDX-License-Identifier: Apache-2.0
"""Select CI policies declaring the tier, with capacity isolation for multi-node flagships."""

from __future__ import annotations

import argparse
import json
import re
from collections.abc import Sequence
from pathlib import Path

from ppu_recipe import (
    DEFAULT_POLICY_ROOT,
    MAX_DEFAULT_810E_FAST_SANITY,
    REPO_ROOT,
    _load_yaml,
    golden_path_for,
    resolve_launched_gpu_ids,
    resolve_recipe,
    validate_paths,
)

_BASE_DEFAULT_POLICY_ROOT = DEFAULT_POLICY_ROOT

SINGLE_NODE_MAX_DEVICES_BY_HARDWARE: dict[str, int] = {
    "zhenwu_m890": 8,
    "zhenwu_810e": 16,
}
SINGLE_NODE_WIDTHS_BY_HARDWARE: dict[str, frozenset[int]] = {
    "zhenwu_m890": frozenset({2, 4, 8}),
    "zhenwu_810e": frozenset({1, 4, 8, 16}),
}
BOARD_BY_HARDWARE: dict[str, str] = {
    "zhenwu_m890": "ZW-M890P",
    "zhenwu_810e": "OAM-810E",
}
SINGLE_NODE_CLUSTER_WIDTHS = frozenset({2, 4, 8})
ALL_CLUSTER_WIDTHS = frozenset({1, 2, 4, 8, 16})


def _allowed_cluster_widths(
    max_devices: int | None, *, hardware: str | None = None
) -> frozenset[int]:
    if hardware == "zhenwu_810e":
        base = SINGLE_NODE_WIDTHS_BY_HARDWARE["zhenwu_810e"]
    elif hardware == "zhenwu_m890":
        base = (
            frozenset({2, 4, 8, 16})
            if max_devices is not None
            else SINGLE_NODE_WIDTHS_BY_HARDWARE["zhenwu_m890"]
        )
    else:
        base = (
            ALL_CLUSTER_WIDTHS
            if max_devices is not None
            else SINGLE_NODE_CLUSTER_WIDTHS
        )
    if max_devices is None:
        return base
    return frozenset(w for w in base if w <= max_devices)


def _matrix_entry(
    key: str, nodes: int, width: int, hardware: str
) -> dict[str, int | str]:
    entry: dict[str, int | str] = {"model": key, "ppu_count": width}
    if nodes > 1:
        entry["nnodes"] = nodes
    if hardware == "zhenwu_810e":
        entry["board"] = BOARD_BY_HARDWARE[hardware]
    return entry


def cluster_topology(
    policy_path: Path,
    tier: str,
    *,
    max_devices: int | None = None,
    resolved: dict | None = None,
    recipe_doc: dict | None = None,
) -> tuple[int, int]:
    if resolved is None or recipe_doc is None:
        policy_doc = _load_yaml(policy_path)
        recipe = REPO_ROOT / policy_doc["recipe"]
        if recipe_doc is None:
            recipe_doc = _load_yaml(recipe)
        if resolved is None:
            resolved = resolve_recipe(recipe, policy_path=policy_path, tier=tier)
    raw_ppu_topo = recipe_doc.get("ppu", {}).get("topology")
    topology = (
        raw_ppu_topo
        if set(recipe_doc) == {"ppu"} and isinstance(raw_ppu_topo, dict)
        else resolved["topology"]
    )
    total_width = int(resolved["ppu_count"])
    hw = resolved["hardware"]
    kind = topology["kind"]
    nodes = topology["nodes"]
    devices_per_node = topology["devices_per_node"]
    allowed_widths = _allowed_cluster_widths(max_devices, hardware=hw)
    if (
        kind == "single_node"
        and nodes == 1
        and devices_per_node == total_width
        and devices_per_node in allowed_widths
    ):
        launched_gpus = resolve_launched_gpu_ids(resolved, context=policy_path.stem)
        if launched_gpus != list(range(devices_per_node)):
            raise ValueError(
                f"unsupported cluster topology for policy {policy_path.stem}"
            )
        return (1, devices_per_node)
    if (
        kind in {"multi_node", "multi_node_ep"}
        and type(nodes) is int
        and nodes >= 2
        and devices_per_node == 8
        and nodes * devices_per_node == total_width
    ):
        return (nodes, devices_per_node)
    raise ValueError(f"unsupported cluster topology for policy {policy_path.stem}")


def cluster_width(
    policy_path: Path,
    tier: str,
    *,
    max_devices: int | None = None,
    resolved: dict | None = None,
    recipe_doc: dict | None = None,
) -> int:
    nodes, devices_per_node = cluster_topology(
        policy_path,
        tier,
        max_devices=max_devices,
        resolved=resolved,
        recipe_doc=recipe_doc,
    )
    if nodes != 1:
        raise ValueError(f"unsupported cluster topology for policy {policy_path.stem}")
    return devices_per_node


def select(
    tier: str,
    model_filter: str = "",
    *,
    hardware: str | None = None,
    max_devices: int | None = None,
    changed_files: Sequence[str] | None = None,
    include_all_810e: bool = False,
    topology: str = "all",
) -> dict[str, list[dict[str, int | str]]]:
    if topology not in {"all", "single_node", "multi_node"}:
        raise ValueError(f"unsupported topology filter: {topology!r}")
    if hardware in {"", "all"}:
        hardware = None
    if hardware is not None and hardware not in BOARD_BY_HARDWARE:
        raise ValueError(f"unsupported hardware filter: {hardware!r}")
    policy_root = (
        DEFAULT_POLICY_ROOT
        if DEFAULT_POLICY_ROOT != _BASE_DEFAULT_POLICY_ROOT
        else (REPO_ROOT / "test" / "ppu" / "policy")
    )
    validate_paths(sorted(policy_root.rglob("*.yaml")), sglang_parser_mode="skip")
    models: dict[str, Path] = {}
    policy_docs: dict[str, dict] = {}
    for path in sorted((policy_root / "models").glob("*.yaml")):
        if not re.fullmatch(r"[a-z0-9][a-z0-9.-]*", path.stem):
            raise ValueError("invalid policy model key")
        doc = _load_yaml(path)
        if tier in doc.get("tiers", {}):
            models[path.stem] = path
            policy_docs[path.stem] = doc

    if model_filter:
        requested = [key.strip() for key in model_filter.split(",")]
        if (
            not requested
            or any(not key for key in requested)
            or len(requested) != len(set(requested))
            or set(requested) - set(models)
        ):
            raise ValueError(
                "model filter must contain distinct policy model keys for this tier"
            )
        include: list[dict[str, int | str]] = []
        for key in requested:
            pol_path = models[key]
            pol_doc = policy_docs[key]
            rec_path = REPO_ROOT / pol_doc["recipe"]
            rec_doc = _load_yaml(rec_path)
            resolved = resolve_recipe(rec_path, policy_path=pol_path, tier=tier)
            topo = resolved["topology"]
            res_hw = resolved["hardware"]
            if topo["kind"] == "pd_disagg" or (
                topo["kind"] == "multi_node_ep"
                and (hardware is not None or topology == "single_node")
            ):
                raise ValueError(
                    f"recipe policy {key!r} requires topology {topo['kind']!r} "
                    f"(nodes={topo['nodes']}), which is not runnable on single-node CI"
                )
            if (
                hardware is not None
                and topo["nodes"] > 1
                and topo["kind"] != "multi_node"
            ):
                raise ValueError(
                    f"recipe policy {key!r} requires topology {topo['kind']!r} "
                    f"(nodes={topo['nodes']}), which is not runnable on single-node CI"
                )
            if hardware is not None and res_hw != hardware:
                raise ValueError(
                    f"recipe policy {key!r} targets hardware {res_hw!r}, "
                    f"which is not runnable on single-node {hardware!r} CI"
                )
            eff_max = (
                max_devices
                if max_devices is not None
                else SINGLE_NODE_MAX_DEVICES_BY_HARDWARE.get(res_hw)
            )
            if (
                topo["nodes"] == 1
                and eff_max is not None
                and int(resolved["ppu_count"]) > eff_max
            ):
                raise ValueError(
                    f"recipe policy {key!r} requires {resolved['ppu_count']} devices, "
                    f"exceeding single-node {res_hw!r} CI runner limit ({eff_max})"
                )
            nodes, devices_per_node = (
                cluster_topology(pol_path, tier)
                if max_devices is None
                else cluster_topology(
                    pol_path,
                    tier,
                    max_devices=eff_max,
                    resolved=resolved,
                    recipe_doc=rec_doc,
                )
            )
            if topology == "single_node" and nodes != 1:
                continue
            if topology == "multi_node" and nodes < 2:
                continue
            include.append(_matrix_entry(key, nodes, devices_per_node, res_hw))
        return {"include": include}

    changed_set = {
        Path(p).as_posix().lstrip("./")
        for p in (changed_files or ())
        if p and p.strip()
    }
    include = []
    for key, pol_path in models.items():
        pol_doc = policy_docs[key]
        rec_path = REPO_ROOT / pol_doc["recipe"]
        rec_doc = _load_yaml(rec_path)
        resolved = resolve_recipe(rec_path, policy_path=pol_path, tier=tier)
        topo = resolved["topology"]
        res_hw = resolved["hardware"]
        width = int(resolved["ppu_count"])
        if topo["kind"] == "pd_disagg":
            continue
        if topo["nodes"] > 1:
            if topo["kind"] != "multi_node":
                continue
            if tier == "fast_sanity" or topology == "single_node":
                continue
            if hardware is not None and res_hw != hardware:
                continue
            nodes, devices_per_node = (
                cluster_topology(pol_path, tier)
                if max_devices is None
                else cluster_topology(
                    pol_path,
                    tier,
                    max_devices=None,
                    resolved=resolved,
                    recipe_doc=rec_doc,
                )
            )
            include.append(_matrix_entry(key, nodes, devices_per_node, res_hw))
            continue

        if topology == "multi_node":
            continue
        if topo["kind"] != "single_node":
            continue
        if hardware is not None and res_hw != hardware:
            continue
        eff_max = (
            max_devices
            if max_devices is not None
            else SINGLE_NODE_MAX_DEVICES_BY_HARDWARE.get(res_hw)
        )
        allowed_widths = _allowed_cluster_widths(eff_max, hardware=res_hw)
        if eff_max is not None and width > eff_max:
            continue
        if topo["devices_per_node"] != width or width not in allowed_widths:
            continue
        if tier == "fast_sanity" and res_hw == "zhenwu_810e" and not include_all_810e:
            is_pr_default = pol_doc["tiers"]["fast_sanity"].get("pr_default", True)
            pol_rel = f"test/ppu/policy/models/{key}.yaml"
            rec_rel = Path(pol_doc["recipe"]).as_posix()
            watch_files = {pol_rel, rec_rel}
            if resolved.get("golden_model_key"):
                watch_files.add(golden_path_for(resolved)[0])
            touched = bool(changed_set & watch_files)
            if not is_pr_default and not touched:
                continue
        validated_width = cluster_width(
            pol_path,
            tier,
            max_devices=eff_max,
            resolved=resolved,
            recipe_doc=rec_doc,
        )
        include.append(_matrix_entry(key, 1, validated_width, res_hw))

    if tier == "fast_sanity" and not changed_set and not include_all_810e:
        selected_810e = [e for e in include if e.get("board") == "OAM-810E"]
        if len(selected_810e) > MAX_DEFAULT_810E_FAST_SANITY:
            raise ValueError(
                f"default OAM-810E fast_sanity selection exceeds pool cap "
                f"({len(selected_810e)} > {MAX_DEFAULT_810E_FAST_SANITY})"
            )
    if not include and topology == "all":
        raise ValueError("no runnable single-node policies found for this tier")
    return {"include": include}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("tier", choices=("fast_sanity", "model_sanity"))
    parser.add_argument("--model-filter", default="")
    parser.add_argument("--changed-files-file", type=Path, default=None)
    parser.add_argument("--include-all-810e", action="store_true")
    parser.add_argument(
        "--topology",
        choices=("all", "single_node", "multi_node"),
        default="all",
    )
    parser.add_argument(
        "--hardware",
        choices=("all", *sorted(BOARD_BY_HARDWARE)),
        default="all",
    )
    args = parser.parse_args()
    changed_files = (
        args.changed_files_file.read_text(encoding="utf-8").splitlines()
        if args.changed_files_file is not None
        else None
    )
    print(
        json.dumps(
            select(
                args.tier,
                args.model_filter,
                hardware=None if args.hardware == "all" else args.hardware,
                changed_files=changed_files,
                include_all_810e=args.include_all_810e,
                topology=args.topology,
            ),
            separators=(",", ":"),
        )
    )


if __name__ == "__main__":
    main()
