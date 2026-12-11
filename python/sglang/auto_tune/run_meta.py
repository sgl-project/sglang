"""The setup an all-reduce measurement is valid for, recorded beside the raw CSV and carried into the champions.

A champion is only the right choice on the machine and configuration it was measured on. ``RunMeta`` records the
parts the choice depends on, so the server can refuse a table that does not match the setup it runs in:

    tp_size               ranks in the timed group
    gfx                   GPU architecture, for example ``gfx950``
    partition             compute partition mode (SPX, DPX, ...), ``unknown`` when rocm-smi does not say
    aiter_pin             git commit of the aiter tree, or its package version, ``unknown`` if neither is found
    qr_quant              QuickReduce / FlyDSL codec the run was started with
    qr_cast_bf16_to_fp16  ``1`` or ``0``, QuickReduce's bf16 to fp16 cast
    fly_algorithm         FlyDSL schedule, ``mesh`` or ``ring``
"""

from __future__ import annotations

import argparse
import re
import subprocess
from pathlib import Path
from typing import Dict, List

_PARTITION = re.compile(r"\b(SPX|DPX|TPX|QPX|CPX)\b")


class RunMeta:
    """Collect, and check the consistency of, the setup of a measurement."""

    KEYS = (
        "tp_size",
        "gfx",
        "partition",
        "aiter_pin",
        "qr_quant",
        "qr_cast_bf16_to_fp16",
        "fly_algorithm",
    )

    @staticmethod
    def _run(command: List[str]) -> str:
        try:
            done = subprocess.run(
                command, capture_output=True, text=True, timeout=20, check=False
            )
        except (OSError, subprocess.SubprocessError):
            return ""
        return done.stdout if done.returncode == 0 else ""

    @staticmethod
    def collect(args: argparse.Namespace, world_size: int) -> Dict[str, str]:
        """The setup of this process: needs torch and the scan options of ``add_scan_arguments``."""
        import torch

        if torch.version.hip is None:
            gfx = "cuda"
        else:
            gfx = torch.cuda.get_device_properties(
                torch.cuda.current_device()
            ).gcnArchName.split(":")[0]
        found = _PARTITION.search(RunMeta._run(["rocm-smi", "--showcomputepartition"]))
        sha = RunMeta._run(
            ["git", "-C", str(Path(args.aiter_dir)), "rev-parse", "--short=8", "HEAD"]
        ).strip()
        if not sha:
            from importlib import metadata

            try:
                sha = metadata.version("aiter")
            except metadata.PackageNotFoundError:
                sha = "unknown"
        return {
            "tp_size": str(world_size),
            "gfx": gfx,
            "partition": found.group(1) if found else "unknown",
            "aiter_pin": sha,
            "qr_quant": args.qr_quant,
            "qr_cast_bf16_to_fp16": str(int(args.qr_cast_bf16_to_fp16)),
            "fly_algorithm": args.fly_algorithm,
        }

    @staticmethod
    def merge(metas: List[Dict[str, str]]) -> Dict[str, str]:
        """One setup from the setups of all the runs. Runs of different setups cannot be pooled: ValueError."""
        merged: Dict[str, str] = {}
        differing: List[str] = []
        for key in RunMeta.KEYS:
            values = sorted({meta[key] for meta in metas if key in meta})
            if len(values) > 1:
                differing.append(f"{key}: {', '.join(values)}")
            elif values:
                merged[key] = values[0]
        if differing:
            raise ValueError(
                "the raw results were measured in different setups ("
                + "; ".join(differing)
                + ")"
            )
        return merged
