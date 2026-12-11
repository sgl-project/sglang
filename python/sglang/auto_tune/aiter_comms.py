"""Read communicator classes out of the AITER and SGLang source trees.

The scans are the competitor list. A class is timed when the tuner can
construct it. A class that offers quantization regimes (QuickReduce, FlyDSL)
runs the requested quant if it is one of its own regimes. Otherwise it runs
its lossless default FP, or it is left out when it has none.
"""

from __future__ import annotations

import argparse
import ast
import csv
import os
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Literal, Optional, Sequence, Tuple, TypedDict

DEFAULT_AITER_DIR = os.environ.get("AITER_DIR", "/sgl-workspace/aiter")
# Directory that contains the ``sglang`` package. This file lives at
# ``<root>/sglang/auto_tune/aiter_comms.py``.
DEFAULT_SGLANG_DIR = os.environ.get(
    "SGLANG_DIR", str(Path(__file__).resolve().parents[2])
)

# Where the scan looks when ``--scandir`` is not given. Each entry is a
# directory or a file, relative to the AITER tree (``--aiter-dir``) or to the
# directory that contains the ``sglang`` package (``--sglang-dir``). An entry
# may use ``*``. The rest of each tree is kernels.
# FlyDSL all-reduce is whichever ``quick_allreduce*.py`` that revision ships:
# ``quick_allreduce.py`` on current AITER, ``quick_allreduce_int4.py`` on
# older trees such as 90596736. The scan reads the files that exist.
DEFAULT_SCAN_DIRS: Tuple[str, ...] = (
    "aiter/dist/device_communicators",
    "aiter/ops/flydsl/quick_allreduce*.py",
    "sglang/srt/distributed/device_communicators",
)


def scan_dirs(scandirs: Sequence[str] = ()) -> Tuple[str, ...]:
    """The entries the scan will use: ``scandirs``, or the defaults if empty."""
    cleaned = tuple(entry.strip() for entry in scandirs if entry.strip())
    return cleaned or DEFAULT_SCAN_DIRS


def _sources(root: Path, scandirs: Sequence[str]) -> Tuple[Path, ...]:
    """Paths under ``root`` named by ``scandirs`` that exist.

    An absolute entry counts when it is inside ``root``. An entry with ``*``
    is expanded against ``root``. An entry the tree does not have is skipped,
    so one list can name both the AITER and the SGLang directories.
    """
    sources: List[Path] = []
    for entry in scan_dirs(scandirs):
        candidate = Path(entry)
        if candidate.is_absolute():
            try:
                candidate = candidate.relative_to(root)
            except ValueError:
                continue
        if any(char in str(candidate) for char in "*?["):
            sources.extend(
                sorted(path.relative_to(root) for path in root.glob(str(candidate)))
            )
        elif (root / candidate).exists():
            sources.append(candidate)
    return tuple(dict.fromkeys(sources))


_COMM_METHODS = {
    "all_reduce",
    "allreduce",
    "outplace_all_reduce",
    "custom_all_reduce",
    "quick_all_reduce",
}
_COMM_NAME = re.compile(r"(AllReduce|Allreduce|Communicator|All2AllManager)$")
_QUANT_CLASS = re.compile(r"QuickAllReduce(Int4|INT4|INT8|INT6|INT3|FP8|FP)$")
# The environment variable a QuickReduce module reads to pick its regime
# (``AITER_QUICK_REDUCE_QUANTIZATION`` in AITER, ``ROCM_...`` in SGLang).
_QR_ENV = re.compile(r"[A-Z_]*QUICK_REDUCE_QUANTIZATION")
# Classes the scan finds that a sweep does not time, and why. They are left
# out of every run unless it passes ``--no-default-skips``, which puts them
# back in the competition. ``--skip`` adds to this list and is how a class is
# left out for a reason this one does not cover, such as being obsolete on
# the AITER pin under test, or an accuracy that is not acceptable.
# QuickAllReduceInt4 is deliberately not here: it still competes, which keeps
# AITER trees that have no FlyQuickAllReduce usable.
DEFAULT_SKIP: Dict[str, str] = {
    "CustomAllReduceV2": "hangs the torchrun on most runs, which costs the sweep a --run-timeout each time",
    "HpuCommunicator": "Habana Gaudi, not a GPU this tuner runs on",
    "XpuCommunicator": "Intel XPU, not a GPU this tuner runs on",
}


@dataclass(frozen=True)
class FoundComm:
    """One communicator class the scan found, named by its full class name."""

    qualname: str
    methods: Tuple[str, ...]
    quant: str = ""
    # HIP QuickReduce classes only: the ``QuickReduceRegime`` members declared in the
    # class's own module (AITER and SGLang declare different sets) and the environment
    # variable that module reads to pick one.
    regimes: Tuple[str, ...] = ()
    env: str = ""


@dataclass(frozen=True)
class AiterScan:
    """Communicators and quantizations read from one AITER tree."""

    root: Optional[str]
    comms: Tuple[str, ...]
    qr_regimes: Tuple[str, ...]
    fly_quants: Tuple[str, ...]
    found: Tuple[FoundComm, ...] = ()
    error: str = ""


def scan_aiter(
    root: str = DEFAULT_AITER_DIR, scandirs: Sequence[str] = ()
) -> AiterScan:
    """Parse ``root`` and return the communicator classes and quant names.

    ``scandirs`` are the directories or files to read, relative to ``root``;
    empty means ``DEFAULT_SCAN_DIRS``. Nothing is imported. A missing tree is
    an empty scan with ``error`` set, so the tuner can still run.
    """
    path = Path(root)
    if not path.is_dir():
        return AiterScan(None, (), (), (), error=f"{root} is not a directory")
    found, regimes, fly, found_any = _scan_files(path, _sources(path, scandirs))
    if not found_any:
        return AiterScan(
            str(path),
            (),
            (),
            (),
            error=f"{path} has no aiter communicator sources",
        )
    return AiterScan(
        str(path),
        tuple(item.qualname for item in found),
        regimes,
        fly,
        found,
    )


@dataclass(frozen=True)
class SglangScan:
    """Communicator classes read from one SGLang tree."""

    root: Optional[str]
    comms: Tuple[str, ...]
    found: Tuple[FoundComm, ...] = ()
    error: str = ""


def scan_sglang(
    root: str = DEFAULT_SGLANG_DIR, scandirs: Sequence[str] = ()
) -> SglangScan:
    """Parse SGLang's device communicators. Nothing is imported.

    ``root`` is the directory that contains the ``sglang`` package.
    ``scandirs`` are the directories or files to read, relative to ``root``;
    empty means ``DEFAULT_SCAN_DIRS``.
    """
    path = Path(root)
    if not path.is_dir():
        return SglangScan(None, (), error=f"{root} is not a directory")
    found, _regimes, _fly, found_any = _scan_files(path, _sources(path, scandirs))
    if not found_any:
        return SglangScan(
            str(path),
            (),
            error=f"{path} has no sglang communicator sources",
        )
    return SglangScan(str(path), tuple(item.qualname for item in found), found)


def _scanned(scan: AiterScan, sglang: SglangScan) -> Tuple[FoundComm, ...]:
    """Classes both scans returned, AITER first, each class name once."""
    found: List[FoundComm] = []
    seen: set[str] = set()
    for item in (*scan.found, *sglang.found):
        if item.qualname in seen:
            continue
        seen.add(item.qualname)
        found.append(item)
    return tuple(found)


def class_regimes(item: FoundComm) -> Tuple[str, ...]:
    """The quantization regimes the class itself offers; empty for a plain all-reduce.

    HIP QuickReduce offers the regimes its module declares. A class with a quant suffix
    (``QuickAllReduceInt4``) offers that quant. ``FlyQuickAllReduce`` has no suffix but is
    the FlyDSL INT4 two-shot, so it offers INT4.
    """
    if item.regimes:
        return item.regimes
    if item.quant:
        return (item.quant,)
    if short_name(item.qualname) == "FlyQuickAllReduce":
        return ("INT4",)
    return ()


def run_regime(item: FoundComm, quant: str) -> Optional[str]:
    """The regime ``item`` runs when the sweep asks for ``quant``, or None if it does not run.

    ``quant`` where the class offers it, and for a class that offers no regimes (it has
    nothing to select). Otherwise the class's default regime, ``FP``, which is lossless, when
    it declares one. A class whose only regimes are lossy (FlyDSL's INT4) does not run at any
    other quant, so the sweep stays lossless.
    """
    regimes = class_regimes(item)
    if not regimes or quant in regimes:
        return quant
    return "FP" if "FP" in regimes else None


def _call_methods(item: FoundComm) -> bool:
    """Whether the class body defines a collective this tuner can call."""
    return bool(item.quant or set(item.methods) & _COMM_METHODS)


def _entry_matches(qualname: str, entry: str) -> bool:
    """Whether one skip entry names this class.

    A full class name must match exactly. A name with no dot matches the
    class name alone, so ``QuickAllReduceInt4`` and
    ``aiter.ops.flydsl.quick_allreduce_int4.QuickAllReduceInt4`` both leave
    that class out.
    """
    short = qualname.rsplit(".", 1)[-1]
    return entry == qualname or ("." not in entry and entry == short)


def skip_reason(
    qualname: str, extra: Sequence[str] = (), default_skips: bool = True
) -> Optional[str]:
    """Why this class is left out of the timing, or None when it competes.

    A ``--skip`` entry wins over a default one, so that a run that names a
    class itself reads as its own decision. ``default_skips`` False drops
    ``DEFAULT_SKIP`` and leaves only what the run named.
    """
    if any(_entry_matches(qualname, entry) for entry in extra):
        return "named in --skip"
    if not default_skips:
        return None
    return next(
        (why for entry, why in DEFAULT_SKIP.items() if _entry_matches(qualname, entry)),
        None,
    )


def unmatched_skips(found: Sequence[str], extra: Sequence[str]) -> Tuple[str, ...]:
    """``--skip`` entries that matched no scanned class name."""
    return tuple(
        entry
        for entry in extra
        if not any(_entry_matches(qualname, entry) for qualname in found)
    )


class ScannedParams(TypedDict):
    """What the scan knows about one class, before a process group exists."""

    qualname: str
    methods: Tuple[str, ...]
    quant_suffix: str
    quant: str
    lift_cap: bool
    cast_bf16_to_fp16: bool


class OpenerSpec(TypedDict):
    """One class the tuner will try to construct."""

    opener: Literal["scanned"]
    params: ScannedParams


def backend_plan(
    scan: AiterScan,
    sglang: SglangScan,
    quant: str,
    ignore_acr_max_size: bool = False,
    ignore_scr_max_size: bool = False,
    qr_cast_bf16_to_fp16: bool = True,
    skip: Sequence[str] = (),
    default_skips: bool = True,
) -> Tuple[Dict[str, OpenerSpec], Tuple[str, ...], Tuple[str, ...], Tuple[str, ...]]:
    """One opener per scanned class this tuner can call.

    The key is the full class name the scan returned. ``params`` carries
    that name and the methods the scan saw. It does not include the process
    group or the device. The second item is classes that are not opened,
    each with why: no collective to call, or ``skip_reason``. The third item
    is classes that offer regimes but not ``quant`` and run their lossless
    default ``FP``. The fourth item is classes that offer regimes but not
    ``quant`` and whose only regimes are lossy, so they are left out.
    ``params["quant"]`` is the regime the class runs (``run_regime``).
    """
    aiter_names = set(scan.comms)
    plan: Dict[str, OpenerSpec] = {}
    defaulted: List[str] = []
    left_out: List[str] = []
    skipped: List[str] = []
    for item in _scanned(scan, sglang):
        why = skip_reason(item.qualname, skip, default_skips)
        if why is not None:
            skipped.append(f"{item.qualname} (skipped: {why})")
            continue
        if not _call_methods(item):
            skipped.append(item.qualname)
            continue
        regimes = class_regimes(item)
        regime = run_regime(item, quant)
        if regime is None:
            left_out.append(
                f"{item.qualname} ({quant} is not one of its regimes: {', '.join(regimes)}; "
                "no lossless default)"
            )
            continue
        if regimes and regime != quant:
            defaulted.append(
                f"{item.qualname} ({quant} is not one of its regimes: {', '.join(regimes)}; "
                f"runs its default {regime})"
            )
        lift_cap = (
            ignore_acr_max_size if item.qualname in aiter_names else ignore_scr_max_size
        )
        plan[item.qualname] = {
            "opener": "scanned",
            "params": {
                "qualname": item.qualname,
                "methods": item.methods,
                "quant_suffix": item.quant,
                "quant": regime,
                "lift_cap": bool(lift_cap),
                "cast_bf16_to_fp16": bool(qr_cast_bf16_to_fp16),
            },
        }
    return plan, tuple(skipped), tuple(defaulted), tuple(left_out)


def short_name(qualname: str) -> str:
    """Class name from ``module.Class``. The JSON keeps the full name."""
    return qualname.rsplit(".", 1)[-1]


def source_name(qualname: str) -> str:
    """``aiter`` or ``sglang``: the package a scanned class was imported from."""
    return qualname.split(".", 1)[0]


def format_scan(scan: AiterScan, sglang: SglangScan, quant: str) -> str:
    """The log block: both communicator lists, then who runs ``quant`` and who runs a default."""
    lines: List[str] = []
    lines.extend(_list_block("Aiter", scan.root, scan.comms, scan.error))
    if scan.root and not scan.error:
        lines.append("QuickReduce regimes: " + (", ".join(scan.qr_regimes) or "(none)"))
        lines.append(
            "FlyDSL quantizations: " + (", ".join(scan.fly_quants) or "(none)")
        )
    lines.extend(_list_block("SGLang", sglang.root, sglang.comms, sglang.error))
    lines.append(
        f"Quant {quant}: a class that offers {quant} runs it, a class that offers regimes "
        "but not this one runs FP if it has it and is left out otherwise, and any other "
        "class runs its plain all-reduce."
    )
    return "\n".join(lines)


def _list_block(
    title: str, root: Optional[str], comms: Sequence[str], error: str
) -> List[str]:
    if root is None or error:
        return [f"{title} source: {error or root}"]
    lines = [f"{title} communicators in {root}:"]
    lines.extend(f"  {name}" for name in comms)
    if not comms:
        lines.append("  (none)")
    return lines


def _scan_files(
    root: Path, relatives: Sequence[Path]
) -> Tuple[Tuple[FoundComm, ...], Tuple[str, ...], Tuple[str, ...], bool]:
    found: List[FoundComm] = []
    regimes: List[str] = []
    fly: List[str] = []
    found_any = False
    for relative in relatives:
        target = root / relative
        files: Iterable[Path]
        if target.is_file():
            files = (target,)
        elif target.is_dir():
            files = sorted(target.rglob("*.py"))
        else:
            continue
        found_any = True
        for source in files:
            _read_source(root, source, found, regimes, fly)
    unique: List[FoundComm] = []
    seen: set[str] = set()
    for item in found:
        if item.qualname in seen:
            continue
        seen.add(item.qualname)
        unique.append(item)
    return (
        tuple(unique),
        tuple(dict.fromkeys(regimes)),
        tuple(dict.fromkeys(fly)),
        found_any,
    )


def _read_source(
    root: Path,
    source: Path,
    found: List[FoundComm],
    regimes: List[str],
    fly: List[str],
) -> None:
    try:
        tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
    except (OSError, SyntaxError):
        return
    module = _module_name(root, source)
    module_regimes = tuple(
        member
        for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "QuickReduceRegime"
        for member in _enum_members(node)
    )
    env = next(
        (
            node.value
            for node in ast.walk(tree)
            if isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and _QR_ENV.fullmatch(node.value)
        ),
        "",
    )
    regimes.extend(module_regimes)
    for node in tree.body:
        if isinstance(node, ast.ClassDef):
            matched = _QUANT_CLASS.search(node.name)
            quant = matched.group(1).upper() if matched else ""
            if quant:
                fly.append(quant)
            if _is_communicator(node):
                methods = _comm_methods(node)
                hip = "quick_all_reduce" in methods
                found.append(
                    FoundComm(
                        f"{module}.{node.name}",
                        methods,
                        quant,
                        regimes=module_regimes if hip else (),
                        env=env if hip else "",
                    )
                )
        elif isinstance(node, ast.Assign):
            fly.extend(_fly_quantizations(node))


def _module_name(root: Path, source: Path) -> str:
    relative = source.relative_to(root).with_suffix("")
    parts = list(relative.parts)
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _comm_methods(node: ast.ClassDef) -> Tuple[str, ...]:
    names: List[str] = []
    for child in node.body:
        if (
            isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))
            and child.name in _COMM_METHODS
            and child.name not in names
        ):
            names.append(child.name)
    return tuple(names)


def _is_communicator(node: ast.ClassDef) -> bool:
    if node.name.startswith("_"):
        return False
    if _COMM_NAME.search(node.name) or _QUANT_CLASS.search(node.name):
        return True
    return any(
        isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))
        and child.name in _COMM_METHODS
        for child in node.body
    )


def _enum_members(node: ast.ClassDef) -> Sequence[str]:
    names: List[str] = []
    for child in node.body:
        target = None
        if isinstance(child, ast.Assign) and len(child.targets) == 1:
            target = child.targets[0]
        elif isinstance(child, ast.AnnAssign):
            target = child.target
        if isinstance(target, ast.Name) and target.id != "NONE":
            names.append(target.id)
    return names


def _fly_quantizations(node: ast.Assign) -> Sequence[str]:
    names = [
        target.id
        for target in node.targets
        if isinstance(target, ast.Name) and target.id == "FLY_QUANTIZATIONS"
    ]
    if not names or not isinstance(node.value, ast.Dict):
        return ()
    found: List[str] = []
    for key in node.value.keys:
        if isinstance(key, ast.Constant) and isinstance(key.value, str):
            found.append(key.value)
    return found


CSV_COLUMNS = (
    "source",
    "class",
    "qualname",
    "methods",
    "quant_suffix",
    "status",
    "regime",
    "invoked_by",
    "reason",
)
# The printed table leaves out ``qualname``: the CSV keeps it, the screen does not need it.
TABLE_COLUMNS = (
    "source",
    "class",
    "status",
    "regime",
    "invoked_by",
    "quant_suffix",
    "methods",
    "reason",
)


def _regime_of(item: FoundComm, quant: str) -> Tuple[str, str]:
    """The regime a planned class runs when the sweep asks for ``quant``, and how it is invoked.

    A class that offers ``quant`` runs it, and one that offers regimes but not ``quant`` runs
    ``FP`` (``run_regime``). HIP QuickReduce selects it through the environment
    variable its module reads, a FlyDSL class through its built-in codec. A class with no
    regimes runs its plain all-reduce (``default``), so it has nothing to invoke.
    """
    if not class_regimes(item):
        return "default", ""
    regime = run_regime(item, quant)
    if item.env:
        return regime, f"quick_all_reduce() with {item.env}={regime}"
    return regime, f"allreduce() of the built-in {regime} codec"


def format_table(rows: Sequence[Dict[str, str]]) -> str:
    """The rows as an aligned table, one class per line."""
    widths = {
        column: max([len(column)] + [len(row[column]) for row in rows])
        for column in TABLE_COLUMNS
    }
    lines = [
        "  ".join(column.ljust(widths[column]) for column in TABLE_COLUMNS).rstrip()
    ]
    lines.append("  ".join("-" * widths[column] for column in TABLE_COLUMNS))
    for row in rows:
        lines.append(
            "  ".join(
                row[column].ljust(widths[column]) for column in TABLE_COLUMNS
            ).rstrip()
        )
    return "\n".join(lines)


def classification_rows(
    scan: AiterScan,
    sglang: SglangScan,
    quant: str,
    skip: Sequence[str] = (),
    default_skips: bool = True,
) -> List[Dict[str, str]]:
    """One row per scanned class: whether the tuner plans to open it at ``quant``, and at which regime.

    ``status`` is ``planned`` (the class has a collective method to call; the scan reads source
    only, so it does not know the class can be constructed), ``skipped`` (``skip_reason`` says
    why) or ``not opened`` (no collective method to call). ``regime`` is filled for planned classes:
    ``quant`` where the class offers it, ``FP`` where it offers regimes but not ``quant`` and has
    ``FP`` (``reason`` says so), ``default`` for a plain all-reduce. A class with regimes but no
    ``FP`` is ``left out``. ``invoked_by`` says how the regime is selected.
    """
    plan, _skipped, defaulted, left_out = backend_plan(
        scan, sglang, quant, skip=skip, default_skips=default_skips
    )
    defaulted_why = dict(entry[:-1].split(" (", 1) for entry in defaulted)
    left_out_why = dict(entry[:-1].split(" (", 1) for entry in left_out)
    rows: List[Dict[str, str]] = []
    for item in _scanned(scan, sglang):
        qualname = item.qualname
        regime, invoked_by = "", ""
        skipped_why = skip_reason(qualname, skip, default_skips)
        if qualname in plan:
            status, reason = "planned", defaulted_why.get(qualname, "")
            regime, invoked_by = _regime_of(item, quant)
        elif skipped_why is not None:
            status, reason = "skipped", skipped_why
        elif qualname in left_out_why:
            status, reason = "left out", left_out_why[qualname]
        else:
            status, reason = "not opened", "no collective method to call"
        rows.append(
            {
                "source": source_name(qualname),
                "class": short_name(qualname),
                "qualname": qualname,
                "methods": ";".join(item.methods),
                "quant_suffix": item.quant,
                "status": status,
                "regime": regime,
                "invoked_by": invoked_by,
                "reason": reason,
            }
        )
    return rows


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Scan the AITER and SGLang trees and write the communicator classes to a CSV file.

    Reads source files only: no GPU, no torch, no import of ``sglang``. The file runs by
    path, ``python3 aiter_comms.py``, or as ``python3 -m sglang.auto_tune.aiter_comms``.
    """
    parser = argparse.ArgumentParser(
        description="List the communicator classes found in the AITER and SGLang source trees as CSV."
    )
    parser.add_argument(
        "--aiter-dir",
        default=DEFAULT_AITER_DIR,
        help="AITER tree. Default %(default)s.",
    )
    parser.add_argument(
        "--sglang-dir",
        default=DEFAULT_SGLANG_DIR,
        help="Directory that contains the sglang package. Default %(default)s.",
    )
    parser.add_argument(
        "--scandir",
        nargs="+",
        action="append",
        default=[],
        metavar="PATH",
        help="Directories or files to parse; replaces the defaults: "
        + ", ".join(DEFAULT_SCAN_DIRS)
        + ".",
    )
    parser.add_argument(
        "--qr-quant",
        default="FP",
        help="Quant to classify the classes at, as in the tuner. Default %(default)s.",
    )
    parser.add_argument(
        "--skip",
        nargs="+",
        action="append",
        default=[],
        metavar="CLASS",
        help="Class names to mark as skipped, as in the tuner.",
    )
    parser.add_argument(
        "--no-default-skips",
        dest="default_skips",
        action="store_false",
        help="Classify the classes the tuner leaves out by default as the tuner would with this flag: "
        + "; ".join(f"{name} ({why})" for name, why in DEFAULT_SKIP.items())
        + ".",
    )
    parser.add_argument(
        "--output",
        default="aiter_comms.csv",
        help="CSV file to write. Default %(default)s.",
    )
    args = parser.parse_args(argv)

    scandirs = [path for group in args.scandir for path in group]
    skip = [name for group in args.skip for name in group]
    scan = scan_aiter(args.aiter_dir, scandirs)
    sglang = scan_sglang(args.sglang_dir, scandirs)
    print(format_scan(scan, sglang, args.qr_quant))

    rows = classification_rows(scan, sglang, args.qr_quant, skip, args.default_skips)
    with open(args.output, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(format_table(rows))
    planned = sum(row["status"] == "planned" for row in rows)
    print(
        f"{len(rows)} classes ({planned} planned at {args.qr_quant}) written to {args.output}"
    )
    unknown = unmatched_skips([row["qualname"] for row in rows], skip)
    if unknown:
        print(
            "Skip names matched no scanned class: " + ", ".join(unknown),
            file=sys.stderr,
        )
    return 0 if rows else 1


if __name__ == "__main__":
    sys.exit(main())
