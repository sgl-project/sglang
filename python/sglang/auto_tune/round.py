"""One round of the all-reduce tuner: every backend, every mode, once, and the files that round leaves behind.

    python -m sglang.auto_tune.round --devices 0,1,2,3,4,5,6,7 --sizes 16384 65536 1048576 \\
        --modes eager graph --raw-results-dir raw_results --seed 1

This is a plain Python process, not a torchrun one. It

  1. scans the AITER and SGLang trees for the communicators the tuner can build (``scan_comms``, source files only,
     no GPU),
  2. for every mode, takes the backends in a random permutation (``--seed``) and starts
     ``python -m torch.distributed.run --standalone -m sglang.auto_tune.all_reduce_worker`` on the ``--devices`` GPUs,
     one rank each. It gets ``HIP_VISIBLE_DEVICES`` and ``CUDA_VISIBLE_DEVICES`` set to the device list, so rank ``i``
     runs on the ``i``-th GPU of the list and the tensor-parallel size is the number of GPUs. One torchrun times every
     size of one backend and writes one CSV.

A backend that hangs or crashes costs only its own torchrun: ``--run-timeout`` kills it and the round goes on. The
failures are listed at the end and the exit code is 1. ``all_reduce_tuner`` repeats the round with a new seed each
time and summarizes; ``summary_round`` reads what is written here.

The rest of the file is what the worker, the round and the summary share: the command-line options, the notes, the
layout of the raw results and the setup record that goes with every CSV.

Raw results: ``<raw results dir>/<backend>_<mode>/<backend>_<timestamp>.csv``, one CSV per worker run. ``backend`` is
the full class name the scan returns and ``mode`` is ``eager`` or ``graph``. A CSV has one row per kept call and rank:

    round            the round that started the worker, from 0
    iter             call number within the size, from 1; the first call of every burst is dropped, so some are missing
    device           the GPU the rank ran on, as HIP_VISIBLE_DEVICES names it
    size             the message size in bytes
    backend, mode    as in the path
    quant            the ``--qr-quant`` of the run
    t0, t1           the start and the end of the call (eager) or of the replay (graph), in ``time.perf_counter()``
                     seconds, so the ranks of a node can be compared (see ``time_bursts`` in ``all_reduce_worker``)
    precision_error  the largest relative L2 error of the backend at this size, ``inf`` when an output is not finite:
                     its output against a float32 ``dist.all_reduce`` of the same input and, in graph mode, a graph
                     replay against the same calls launched eagerly. The same on every row of a rank and size

Beside every CSV is ``<csv name>.meta.json``: the setup and the parameters of the run, see ``collect_meta``. Why a
backend has no CSV at all is in ``<raw results dir>/notes.jsonl``, see ``add_note``.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import re
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import (
    Any,
    Dict,
    Iterator,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    TypedDict,
)

from sglang.auto_tune.all_reduce_backends import CALLABLE_METHODS, SCAN_DIRS
from sglang.auto_tune.scan_comms import (
    OpenerSpec,
    backend_plan,
    format_scan,
    scan_aiter,
    scan_sglang,
    tree_commit,
    unmatched_skips,
)

MODES = ("eager", "graph")

COLUMNS = (
    "round",
    "iter",
    "device",
    "size",
    "backend",
    "mode",
    "quant",
    "t0",
    "t1",
    "precision_error",
)

# The setup a measurement is valid for and the parameters it was timed with; runs that differ in one are not pooled.
META_KEYS = (
    "tp_size",
    "gfx",
    "partition",
    "aiter_pin",
    "sglang_pin",
    "qr_quant",
    "qr_cast_bf16_to_fp16",
    "fly_algorithm",
    "ingraph_calls",
    "warmup",
    "n_iter",
    "burst",
    "spin_time",
)

NOTES_FILE = "notes.jsonl"


# ---------------------------------------------------------------------------
# Notes: why a backend is missing from the results
# ---------------------------------------------------------------------------


def add_note(
    raw_dir: str | Path, backend: str, mode: str, stage: str, reason: str
) -> None:
    """Append a note to ``<raw_dir>/notes.jsonl`` on why a backend is missing from the raw results.

    A raw CSV exists only for a backend that timed something, so the CSVs alone cannot say why a backend is absent. A
    note has ``time``, ``backend`` (the full class name, ``""`` when it is not about one), ``mode`` (``""`` when it
    holds for every mode), ``stage`` and ``reason``. The stages:

        not planned          the scan did not plan it: no collective to call, or named in ``--skip``
        left out by quant    it offers only regimes that are lossy, none is the lossless default
        not opened           the class could not be opened in this setup (the reason says why)
        declined every size  it opened, but no size passed its own check
        non-finite output    an output was NaN or inf for a finite input; the reason names the bug report
        run failed           the torchrun crashed, hung and was killed, or returned an exit code

    The file name does not end in ``.csv`` on purpose: ``csv_files`` treats a directory that holds a CSV as a
    ``<backend>_<mode>`` directory, and the raw results dir must not look like one.
    """
    folder = Path(raw_dir)
    folder.mkdir(parents=True, exist_ok=True)
    note = {
        "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "backend": backend,
        "mode": mode,
        "stage": stage,
        "reason": reason,
    }
    # One short write in append mode: the sequential torchruns of a launcher never interleave.
    with (folder / NOTES_FILE).open("a") as handle:
        handle.write(json.dumps(note) + "\n")


def read_notes(paths: Sequence[str | Path]) -> List[Dict[str, str]]:
    """Every note of the raw results under ``paths``: the raw results dir, or a ``<backend>_<mode>`` in it."""
    notes: List[Dict[str, str]] = []
    seen = set()
    for path in map(Path, paths):
        # A ``<backend>_<mode>`` directory keeps its notes one level up.
        is_backend_dir = path.name.rpartition("_")[2] in MODES
        for folder in (path, path.parent) if is_backend_dir else (path,):
            file = (folder / NOTES_FILE).resolve()
            if file in seen or not file.is_file():
                continue
            seen.add(file)
            notes += [
                json.loads(line)
                for line in file.read_text().splitlines()
                if line.strip()
            ]
    return notes


# ---------------------------------------------------------------------------
# Raw results: where they are written and how they are found again
# ---------------------------------------------------------------------------


def write_results(
    rows: Sequence[Mapping[str, object]],
    meta: Mapping[str, Any],
    raw_dir: str | Path,
    backend: str,
    mode: str,
    now: Optional[float] = None,
) -> Path:
    """Write ``rows`` and their ``meta`` as ``<raw_dir>/<backend>_<mode>/<backend>_<timestamp>.csv`` (+ ``.meta.json``).

    ``now`` (default: the current time) names the file. A row without one of ``COLUMNS`` is refused. Returns the CSV.
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    # A class name, and ``@`` for a class that competes at two regimes (``backend_plan``).
    if not re.fullmatch(r"[\w.\-@]+", backend):
        raise ValueError(
            f"backend {backend!r} is not a class name that can name a directory"
        )
    for row in rows:
        missing = [column for column in COLUMNS if column not in row]
        if missing:
            raise ValueError(f"a row lacks the columns {missing}")
    folder = Path(raw_dir) / f"{backend}_{mode}"
    folder.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%dT%H%M%S", time.localtime(now))
    path = folder / f"{backend}_{stamp}.csv"
    # mode "x": two runs in the same second must not overwrite each other's data
    with open(path, "x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    path.with_name(path.name + ".meta.json").write_text(
        json.dumps(dict(meta), indent=2, sort_keys=True) + "\n"
    )
    return path


def csv_files(paths: Sequence[str | Path]) -> Iterator[Tuple[str, str, Path]]:
    """(backend, mode, csv path) of every raw CSV under ``paths``.

    A path is a ``<backend>_<mode>`` directory, or a directory of such directories, for example the raw results dir
    itself. A directory whose name does not end in ``_eager`` or ``_graph`` is not a result and is skipped.
    """
    for path in map(Path, paths):
        folders = (
            [path]
            if any(path.glob("*.csv"))
            else sorted(p for p in path.iterdir() if p.is_dir())
        )
        for folder in folders:
            backend, _, mode = folder.name.rpartition("_")
            if mode not in MODES or not backend:
                continue
            for found in sorted(folder.glob("*.csv")):
                yield backend, mode, found


def read_meta(csv_path: Path) -> Dict[str, Any]:
    """The setup written beside ``csv_path``, empty for a CSV that has none."""
    path = csv_path.with_name(csv_path.name + ".meta.json")
    return json.loads(path.read_text()) if path.is_file() else {}


# ---------------------------------------------------------------------------
# Run meta: the setup a measurement is valid for
# ---------------------------------------------------------------------------


def collect_meta(args: argparse.Namespace, world_size: int) -> Dict[str, Any]:
    """The setup of this process, ``META_KEYS``: tp size, GPU arch/partition, pins, scan and timing options.

    A champion is only the right choice on the machine and configuration it was measured on, so the server can refuse a
    table that does not match the setup it runs in. The timing options are recorded so that runs timed differently are
    not pooled, and so that the summary knows how many all-reduces a graph replay holds. The caller can add a key of
    its own, which is written to the meta file but takes no part in the pooling: only ``META_KEYS`` decides whether
    two runs belong together. The commands that read the setup are not bounded here: the launcher kills a run that
    stops making progress after ``--run-timeout``. Needs torch.
    """
    import torch

    def run(command: List[str]) -> str:
        try:
            done = subprocess.run(
                command,
                capture_output=True,
                text=True,
                check=False,
            )
        except (OSError, subprocess.SubprocessError):
            return ""
        return done.stdout if done.returncode == 0 else ""

    if torch.version.hip is None:
        gfx = "cuda"
    else:
        gfx = torch.cuda.get_device_properties(
            torch.cuda.current_device()
        ).gcnArchName.split(":")[0]
    partition = re.search(
        r"\b(SPX|DPX|TPX|QPX|CPX)\b", run(["rocm-smi", "--showcomputepartition"])
    )
    sha = tree_commit(args.aiter_dir) if args.aiter_dir else ""
    if not sha:
        from importlib import metadata

        try:
            sha = metadata.version("aiter")
        except metadata.PackageNotFoundError:
            sha = "unknown"
    sglang_sha = tree_commit(Path(__file__).resolve().parents[2])
    if not sglang_sha:
        from importlib import metadata

        try:
            sglang_sha = metadata.version("sglang")
        except metadata.PackageNotFoundError:
            sglang_sha = "unknown"
    return {
        "tp_size": str(world_size),
        "gfx": gfx,
        "partition": partition.group(1) if partition else "unknown",
        "aiter_pin": sha,
        "sglang_pin": sglang_sha,
        "qr_quant": args.qr_quant,
        "qr_cast_bf16_to_fp16": str(int(args.qr_cast_bf16_to_fp16)),
        "fly_algorithm": args.fly_algorithm,
        "ingraph_calls": str(args.ingraph_calls),
        "warmup": str(args.warmup),
        "n_iter": str(args.n_iter),
        "burst": str(args.burst),
        "spin_time": f"{args.spin_time:g}",
    }


def merge_meta(metas: Sequence[Mapping[str, Any]]) -> Dict[str, str]:
    """One setup from the setups of all the runs. Runs of different setups cannot be pooled: ValueError.

    A run without a meta file gives ``{}``, which contributes no value and so agrees with every setup. The summary lists
    such runs instead of refusing them.
    """
    merged: Dict[str, str] = {}
    differing: List[str] = []
    for key in META_KEYS:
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


# ---------------------------------------------------------------------------
# Scan
# ---------------------------------------------------------------------------


def plan_scanned_backends(
    *,
    aiter_dir: Optional[str],
    sglang_dir: Optional[str],
    qr_quant: str,
    ignore_acr_max_size: bool,
    ignore_scr_max_size: bool,
    qr_cast_bf16_to_fp16: bool,
    skip: Sequence[str],
    callable_methods: Sequence[str] = CALLABLE_METHODS,
    fly_algorithm: str = "mesh",
    verbose: bool = False,
    raw_results_dir: Optional[str] = None,
) -> Dict[str, OpenerSpec]:
    """Scan the AITER and SGLang trees: the communicators the tuner can build, by full class name.

    It reads source files only. No GPU, no process group and no import of the scanned classes, so a launcher can call
    it before any torchrun starts. With ``raw_results_dir`` it also writes why each class that was left out is not in
    the plan to the notes of the raw results (see ``add_note``).
    """
    scan = scan_aiter(aiter_dir, callable_methods=callable_methods)
    sglang_scan = scan_sglang(sglang_dir, callable_methods=callable_methods)
    plan, skipped, defaulted, left_out = backend_plan(
        scan,
        sglang_scan,
        qr_quant,
        ignore_acr_max_size=ignore_acr_max_size,
        ignore_scr_max_size=ignore_scr_max_size,
        qr_cast_bf16_to_fp16=qr_cast_bf16_to_fp16,
        skip=skip,
    )
    if raw_results_dir:
        for stage, entries in (
            ("not planned", skipped),
            ("left out by quant", left_out),
        ):
            for entry in entries:
                name, _, why = entry.partition(" (")
                reason = why.removesuffix(")").removeprefix("skipped: ")
                add_note(
                    raw_results_dir,
                    name,
                    "",
                    stage,
                    reason or "no collective method the tuner can call",
                )
    if verbose:
        print("Scan directories:", flush=True)
        for entry in SCAN_DIRS:
            print(f"  {entry}", flush=True)
        print(format_scan(scan, sglang_scan, qr_quant), flush=True)
        print(f"FlyDSL algorithm: {fly_algorithm}", flush=True)
        print("Opened from the scan:", flush=True)
        for name in plan or ["(none)"]:
            print(f"  {name}", flush=True)
        for title, names in (
            (f"Run at their default regime, not {qr_quant}:", defaulted),
            ("Left out by quant (no lossless default):", left_out),
            ("Not opened:", skipped),
        ):
            if names:
                print(title, flush=True)
                for name in names:
                    print(f"  {name}", flush=True)
        unknown = unmatched_skips(
            [item.qualname for item in (*scan.found, *sglang_scan.found)],
            skip,
        )
        if unknown:
            print("Skip names matched no scanned class:", flush=True)
            for name in unknown:
                print(f"  {name}", flush=True)
    return plan


# ---------------------------------------------------------------------------
# Command-line options
# ---------------------------------------------------------------------------


def _bool01(value: str) -> bool:
    """An argparse type for a 0/1 flag."""
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "y"}:
        return True
    if text in {"0", "false", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError("expected 0 or 1")


def _add_scan_arguments(parser: argparse.ArgumentParser) -> None:
    """The options that decide which communicators the scan finds and how they are built."""
    parser.add_argument(
        "--aiter-dir",
        help=(
            "AITER source tree to parse for communicator classes and "
            "quantizations, for example /sgl-workspace/aiter. Without it "
            "AITER is not parsed and only the SGLang classes compete."
        ),
    )
    parser.add_argument(
        "--sglang-dir",
        help=(
            "Directory that contains the sglang package, for example "
            "/sgl-workspace/sglang/python. Its device communicators are "
            "parsed and logged. Without it SGLang is not parsed and only "
            "the AITER classes compete."
        ),
    )
    parser.add_argument(
        "--qr-quant",
        default="FP",
        help=(
            "Regime for the classes that offer one (HIP QuickReduce, FlyDSL), any name. Default FP, "
            "which is lossless. A class that declares this regime runs it. A class that declares "
            "regimes but not this one runs its lossless default FP, and is left out if it has no "
            "lossless default (FlyDSL, whose only regime is INT4, so it runs only at INT4). The rest "
            "run their plain all-reduce. A regime a class declares but cannot run in this setup (for "
            "example INT3 above TP2) makes that backend's run fail, and the sweep goes on."
        ),
    )
    parser.add_argument(
        "--qr-cast-bf16-to-fp16",
        type=int,
        choices=(0, 1),
        default=1,
        help=(
            "ROCM_ and AITER_QUICK_REDUCE_CAST_BF16_TO_FP16 for HIP "
            "QuickReduce, both set because each class reads its own. 1 (the "
            "server default) casts inside the timed kernel, and a cast tensor "
            "takes the float16 row of the class's minimum size table."
        ),
    )
    parser.add_argument(
        "--fly-algorithm",
        default="mesh",
        choices=("mesh", "ring"),
        help=(
            "FlyQuickAllReduce schedule, also applied to QuickAllReduceInt4. "
            "AITER registers two. mesh (default): each rank pushes to all "
            "N-1 peers on both the reduce-scatter and the all-gather, two "
            "hops, the xGMI schedule, and QuickAllReduceInt4's own default. "
            "ring: 2(N-1) hops, each a single write to one neighbor, the "
            "PCIe schedule."
        ),
    )
    parser.add_argument(
        "--skip",
        nargs="+",
        action="append",
        default=[],
        metavar="CLASS",
        help=(
            "Communicators to leave out of the timing. Each value is a full "
            "class name, for example "
            "aiter.ops.flydsl.quick_allreduce.QuickAllReduceInt4, or "
            "the class name alone. Use it when a class is obsolete on this "
            "AITER pin, or when its accuracy is not acceptable. Repeat the "
            "flag, or pass several names after one --skip. Without it every "
            "class the scan plans is timed; the scan itself never plans "
            "the dispatchers and wrappers in all_reduce_backends.SKIP_CLASSES."
        ),
    )
    parser.add_argument(
        "--callable",
        nargs="+",
        action="append",
        default=[],
        metavar="METHOD",
        help=(
            "Method names to treat as callable all-reduce entry points, overriding "
            "all_reduce_backends.CALLABLE_METHODS."
        ),
    )
    parser.add_argument(
        "--ignore-acr-max-size",
        type=_bool01,
        default=True,
        help=(
            "1 (default): time AITER past AITER_CUSTOM_AR_MAX_SIZE, through "
            "the call the server uses for such a row. A size its buffer "
            "cannot take is reported where it fails, not predicted. 0 stops "
            "at the cap, which leaves those sizes to the other backends."
        ),
    )
    parser.add_argument(
        "--ignore-scr-max-size",
        type=_bool01,
        default=True,
        help=(
            "1 (default): time SGLang's custom all-reduce past its max size, "
            "through the call the server uses for such a row. A size its "
            "buffer cannot take is reported where it fails, not predicted. "
            "0 stops at the cap, which leaves those sizes to the others."
        ),
    )


class ScanKwargs(TypedDict):
    """The keywords ``plan_scanned_backends`` takes from the scan options, see ``scan_kwargs``."""

    aiter_dir: Optional[str]
    sglang_dir: Optional[str]
    qr_quant: str
    ignore_acr_max_size: bool
    ignore_scr_max_size: bool
    qr_cast_bf16_to_fp16: bool
    fly_algorithm: str
    skip: Tuple[str, ...]
    callable_methods: Tuple[str, ...]


def scan_kwargs(args: argparse.Namespace) -> ScanKwargs:
    """The keywords of ``plan_scanned_backends``, from parsed scan arguments."""
    return {
        "aiter_dir": args.aiter_dir,
        "sglang_dir": args.sglang_dir,
        "qr_quant": args.qr_quant,
        "ignore_acr_max_size": args.ignore_acr_max_size,
        "ignore_scr_max_size": args.ignore_scr_max_size,
        "qr_cast_bf16_to_fp16": bool(args.qr_cast_bf16_to_fp16),
        "fly_algorithm": args.fly_algorithm,
        "skip": tuple(name for names in args.skip for name in names),
        "callable_methods": (
            tuple(name for names in args.callable for name in names) or CALLABLE_METHODS
        ),
    }


def _scan_cli_args(args: argparse.Namespace) -> List[str]:
    """The command-line words that give another process the same scan arguments."""
    words = [
        "--qr-quant", args.qr_quant,
        "--qr-cast-bf16-to-fp16", str(int(args.qr_cast_bf16_to_fp16)),
        "--fly-algorithm", args.fly_algorithm,
        "--ignore-acr-max-size", str(int(args.ignore_acr_max_size)),
        "--ignore-scr-max-size", str(int(args.ignore_scr_max_size)),
    ]  # fmt: skip
    # A tree the sweep did not name is not parsed, by the worker either, so the option is left out there too.
    for option, tree in (
        ("--aiter-dir", args.aiter_dir),
        ("--sglang-dir", args.sglang_dir),
    ):
        if tree is not None:
            words += [option, tree]
    for names in args.skip:
        words += ["--skip", *names]
    for names in args.callable:
        words += ["--callable", *names]
    return words


def add_run_arguments(parser: argparse.ArgumentParser) -> None:
    """The options of one worker run, shared by the worker, ``round`` and ``all_reduce_tuner``: sizes, timing, scan."""
    parser.add_argument(
        "--sizes",
        nargs="+",
        type=int,
        default=[32 * 1024 * 2**power for power in range(14)],
        help="Message sizes in bytes. Each is timed as a bf16 tensor. Default 32 KiB to 256 MiB, doubling.",
    )
    parser.add_argument(
        "--n-iter",
        type=int,
        default=40,
        help="Timed calls (eager) or replays (graph) per size and round, the first of every burst included. "
        "Default 40.",
    )
    parser.add_argument(
        "--burst",
        type=int,
        default=2,
        help="Calls queued back to back behind one spin kernel; the first of each is dropped. Default 2.",
    )
    parser.add_argument(
        "--spin-time",
        type=float,
        default=500.0,
        help="Microseconds of the spin kernel that keeps the GPU busy while a burst is queued. Default 500.",
    )
    parser.add_argument(
        "--calibration-time",
        type=float,
        default=10.0,
        help="Milliseconds one worker process spends measuring how fast the spin clock of its GPU ticks, so that "
        "--spin-time can be set in microseconds. Paid once, not per size. Default 10.",
    )
    parser.add_argument(
        "--ingraph-calls",
        type=int,
        default=10,
        help="Graph mode: all-reduces captured back to back in one graph. Default 10.",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=20,
        help="Untimed calls (eager) or replays (graph) before the timed ones of each size. Default 20.",
    )
    parser.add_argument(
        "--raw-results-dir",
        default="raw_results",
        help="Raw CSVs go to <dir>/<backend>_<mode>/<backend>_<timestamp>.csv. Default raw_results.",
    )
    parser.add_argument(
        "--timeout",
        dest="stack_period_s",
        type=float,
        default=20,
        help="Seconds a worker may make no progress before every rank writes its stack and rank 0 prints the "
        "tails. Default 20. 0 turns it off.",
    )
    parser.add_argument(
        "--stack-dir",
        help="Where those stacks go, one file per rank. Default: <raw results dir>/stacks.",
    )
    _add_scan_arguments(parser)


def add_round_arguments(parser: argparse.ArgumentParser) -> None:
    """The options of one round, shared by ``round`` and ``all_reduce_tuner``."""
    parser.add_argument(
        "--devices",
        "--gpus",
        dest="devices",
        metavar="LIST",
        help="GPUs to time on, comma separated, as in HIP_VISIBLE_DEVICES, for example 0,1,2,3. One rank per GPU, "
        "so the tensor-parallel size is the number of GPUs. Default: HIP_VISIBLE_DEVICES, else "
        "CUDA_VISIBLE_DEVICES, else every GPU of the node.",
    )
    parser.add_argument(
        "--tp",
        "--tp-size",
        dest="tp_size",
        type=int,
        help="Optional. Use only the first TP GPUs of the device list. Without it, all of them are used.",
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=MODES,
        default=list(MODES),
        help="eager: calls launched from Python, for SGLANG_TUNED_EAGER_CONFIG. graph: calls captured into a CUDA "
        "graph, for SGLANG_TUNED_GRAPH_CONFIG. Default both.",
    )
    parser.add_argument(
        "--run-timeout",
        type=float,
        default=900,
        help="Seconds one torchrun, which times every size of one backend, may take before it is killed, with its "
        "workers. Default 900. 0 waits forever.",
    )
    add_run_arguments(parser)


def parse_checked(
    parser: argparse.ArgumentParser, argv: Optional[Sequence[str]] = None
) -> argparse.Namespace:
    """Parse ``argv`` and refuse run options no timing can use. ``args.sizes`` comes back sorted and without repeats."""
    args = parser.parse_args(argv)
    if args.ingraph_calls < 1 or args.warmup < 0:
        parser.error("--ingraph-calls must be at least 1, --warmup 0 or more")
    if args.burst < 2 or args.n_iter < args.burst or args.spin_time <= 0:
        parser.error(
            "--burst must be at least 2, --n-iter at least --burst, --spin-time positive"
        )
    if args.calibration_time <= 0:
        parser.error("--calibration-time must be positive")
    if any(size <= 0 or size % 2 for size in args.sizes):
        parser.error("--sizes must be positive multiples of 2 bytes (bf16 tensors)")
    if args.aiter_dir is None and args.sglang_dir is None:
        parser.error("give --aiter-dir, --sglang-dir or both: there is no tree to scan")
    args.sizes = sorted(set(args.sizes))
    if args.stack_dir is None:
        args.stack_dir = str(Path(args.raw_results_dir) / "stacks")
    return args


# ---------------------------------------------------------------------------
# The round
# ---------------------------------------------------------------------------


def schedule(
    names: Sequence[str], modes: Sequence[str], rng: random.Random
) -> Iterator[Tuple[str, str]]:
    """(mode, backend) of every torchrun of one round, in the order they are started.

    Every mode takes a fresh random permutation of ``names``, so whatever a backend inherits from the one before it,
    such as GPU clocks, heat or leftover workspaces, falls on a different neighbour each time.
    """
    for mode in modes:
        for name in rng.sample(list(names), len(names)):
            yield mode, name


def _resolve_devices(devices: Optional[str], tp: Optional[int]) -> List[str]:
    """The first ``tp`` of ``--devices``, else of the visibility variables, else of the node, as their words."""
    if devices is None:
        devices = os.environ.get("HIP_VISIBLE_DEVICES") or os.environ.get(
            "CUDA_VISIBLE_DEVICES"
        )
    if devices is None:
        try:
            import torch

            devices = ",".join(str(index) for index in range(torch.cuda.device_count()))
        except ImportError:
            sys.exit(
                "no GPU list: pass --devices, for example --devices 0,1,2,3,4,5,6,7"
            )
    listed = [word.strip() for word in devices.split(",") if word.strip()]
    if not listed:
        sys.exit("no GPU found: pass --devices, for example --devices 0,1,2,3,4,5,6,7")
    if len(set(listed)) != len(listed):
        sys.exit(f"--devices lists a GPU twice: {devices}")
    if tp is not None:
        if not 1 <= tp <= len(listed):
            sys.exit(
                f"--tp {tp} needs between 1 and {len(listed)} GPUs, the device list is {','.join(listed)}"
            )
        listed = listed[:tp]
    return listed


def _benchmark_command(
    args: argparse.Namespace, round_: int, mode: str, backend: str, tp_size: int
) -> List[str]:
    """The torchrun command line that times ``backend`` in ``mode`` on ``--devices``, one rank per GPU."""
    return [
        sys.executable, "-m", "torch.distributed.run", "--standalone", f"--nproc_per_node={tp_size}",
        "-m", "sglang.auto_tune.all_reduce_worker",
        "--reduce-backend", backend,
        "--mode", mode,
        "--round", str(round_),
        "--sizes", *map(str, args.sizes),
        "--ingraph-calls", str(args.ingraph_calls),
        "--warmup", str(args.warmup),
        "--n-iter", str(args.n_iter),
        "--burst", str(args.burst),
        "--spin-time", f"{args.spin_time:g}",
        "--calibration-time", f"{args.calibration_time:g}",
        "--raw-results-dir", args.raw_results_dir,
        "--timeout", str(args.stack_period_s),
        "--stack-dir", args.stack_dir,
        *_scan_cli_args(args),
    ]  # fmt: skip


def _run_benchmark(
    command: Sequence[str], timeout_s: float, devices: Sequence[str]
) -> Optional[str]:
    """Run one worker session on ``devices``. None when it succeeded, else why it did not."""
    # Both visibility variables name the same list, so rank i runs on the i-th GPU of it.
    visible = ",".join(devices)
    env = {
        **os.environ,
        "HIP_VISIBLE_DEVICES": visible,
        "CUDA_VISIBLE_DEVICES": visible,
    }
    # Its own process group: a timeout kills this torchrun and its workers, and nothing else.
    process = subprocess.Popen(command, start_new_session=True, env=env)
    try:
        code = process.wait(timeout=timeout_s or None)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()
        return f"killed after {timeout_s:.0f}s"
    except BaseException:
        os.killpg(process.pid, signal.SIGKILL)
        process.wait()
        raise
    return None if code == 0 else f"exit code {code}"


def resolve_round(args: argparse.Namespace) -> Tuple[List[str], List[str]]:
    """Scan for the backends and return (the backend names, the GPUs they run on).

    The GPU list is the tensor-parallel size every later step needs: ``len(devices)`` ranks, one per GPU.
    """
    devices = _resolve_devices(args.devices, args.tp_size)
    names = list(
        plan_scanned_backends(
            **scan_kwargs(args), raw_results_dir=args.raw_results_dir, verbose=True
        )
    )
    if not names:
        sys.exit("the scan found no backend to time")
    return names, devices


def run_round(
    args: argparse.Namespace,
    names: Sequence[str],
    devices: Sequence[str],
    round_: int,
    seed: int,
) -> List[str]:
    """Time every backend in every mode once, in the order ``seed`` gives. The failures, one line each."""
    failures: List[str] = []
    passes = list(schedule(names, args.modes, random.Random(seed)))
    for index, (mode, backend) in enumerate(passes, start=1):
        print(
            f"\n[{index}/{len(passes)}] round {round_ + 1} {mode}: {backend}",
            flush=True,
        )
        why = _run_benchmark(
            _benchmark_command(args, round_, mode, backend, len(devices)),
            args.run_timeout,
            devices,
        )
        if why:
            failures.append(f"round {round_ + 1} {mode} {backend}: {why}")
            add_note(args.raw_results_dir, backend, mode, "run failed", why)
            print(f"  FAILED: {why}", flush=True)
    return failures


def report_failures(failures: Sequence[str]) -> None:
    """List the failures on stderr and exit 1, or return when there are none."""
    if not failures:
        return
    print(f"\n{len(failures)} failure(s):", file=sys.stderr)
    for line in failures:
        print(f"  {line}", file=sys.stderr)
    sys.exit(1)


def create_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Time every all-reduce backend per message size, eagerly and inside a CUDA graph, once, with the "
        "backend order shuffled, and write the raw per-call results.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
example:
  python -m sglang.auto_tune.round --devices 0,1,2,3,4,5,6,7 --qr-quant INT4 --modes eager graph \\
      --raw-results-dir raw_results --sizes 16384 65536 131072 --seed 1
""",
    )
    add_round_arguments(parser)
    parser.add_argument(
        "--seed",
        type=int,
        help="Seed of the random permutations, to repeat a schedule. Default: random, and the seed used is printed.",
    )
    parser.add_argument(
        "--round",
        type=int,
        default=0,
        help="The index written to every row of this round. Default 0.",
    )
    return parser


SUPPORTED_ARCHS = frozenset({"gfx942", "gfx950"})


def detect_gpu_arch() -> str:
    """The GPU architecture name (e.g. ``gfx950``), or ``cuda`` / ``unknown``."""
    import torch

    if not torch.cuda.is_available():
        return "unknown"
    if torch.version.hip is None:
        return "cuda"
    return torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]


def check_supported_architecture() -> str:
    """Return the GPU architecture, or raise NotImplementedError if it is not gfx942 or gfx950."""
    arch = detect_gpu_arch()
    if arch not in SUPPORTED_ARCHS:
        supported = ", ".join(sorted(SUPPORTED_ARCHS))
        raise NotImplementedError(
            f"All-reduce tuner is only implemented for {supported}, got {arch!r}"
        )
    return arch


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_checked(create_parser(), argv)
    check_supported_architecture()
    names, devices = resolve_round(args)
    seed = (
        args.seed if args.seed is not None else random.SystemRandom().randrange(2**32)
    )
    print(
        f"\n{len(names)} backends, {args.n_iter} timed calls per size, modes {', '.join(args.modes)}, "
        f"GPUs {','.join(devices)} (TP{len(devices)}), seed {seed}",
        flush=True,
    )
    report_failures(run_round(args, names, devices, args.round, seed))
    print(f"\nRaw results are under {args.raw_results_dir}.")


if __name__ == "__main__":
    main()
