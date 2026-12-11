"""Read communicator classes out of the AITER and SGLang source trees.

The scans are the competitor list. A class is timed when the tuner can
construct it. A class that offers quantization regimes (QuickReduce, FlyDSL)
runs the requested quant if it is one of its own regimes. Otherwise it runs
its lossless default FP, or it is left out when it has none.

A scan also reports the commit each tree is checked out at, and whether the
packages this image imports come from those trees (``unscanned_source``). The
worker builds a class as the scanned source declares it, so a run against
source the scan did not read is refused.

Nothing here imports torch or touches a GPU, so the scan runs on its own:
``python3 aiter_comms.py``.
"""

from __future__ import annotations

import argparse
import ast
import csv
import importlib.util
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Literal, Optional, Sequence, Tuple, TypedDict

import msgspec

# Where the AITER images put the tree. Another path is ``--aiter-dir``.
DEFAULT_AITER_DIR = "/sgl-workspace/aiter"

# Directory that contains the ``sglang`` package. This file lives at
# ``<root>/sglang/auto_tune/aiter_comms.py``.
DEFAULT_SGLANG_DIR = str(Path(__file__).resolve().parents[2])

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

_COMM_METHODS = {
    "all_reduce",
    "allreduce",
    "outplace_all_reduce",
    "custom_all_reduce",
    "quick_all_reduce",
    "pcie_ipc_all_reduce",
    "fly_ar",
}

# The constructor keyword a class takes its quantization regime from, whose default is the
# regime it runs when the tuner does not pass one.
_QUANT_PARAMETER = "quantization"

DEFAULT_OUTPUT_NAME = "aiter_comms.csv"

_COMM_NAME = re.compile(r"(AllReduce|Allreduce|Communicator|All2AllManager)$")

_QUANT_CLASS = re.compile(r"QuickAllReduce(Int4|INT4|INT8|INT6|INT3|FP8|FP)$")

# The environment variables a QuickReduce module reads to pick its regime and to decide
# whether bf16 is cast to fp16. AITER spells them ``AITER_QUICK_REDUCE_...`` and SGLang
# ``ROCM_QUICK_REDUCE_...``, and each module ignores the other's spelling, so the names a
# module reads are taken from that module.
_QR_ENV = re.compile(r"[A-Z_]*QUICK_REDUCE_QUANTIZATION")
_QR_CAST_ENV = re.compile(r"[A-Z_]*QUICK_REDUCE_CAST_BF16_TO_FP16")

# Classes the scan finds that a sweep does not time, and why. Empty on purpose:
# the tuner runs on more than one architecture, so no class is dropped for the
# device it was written for, and one that hangs is kept so it can be debugged.
# ``--skip`` is how a run leaves a class out, for example when it is obsolete
# on the AITER pin under test or its accuracy is not acceptable.
# ``--no-default-skips`` puts the classes named here back in.
DEFAULT_SKIP: Dict[str, str] = {}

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


def tree_commit(root: str) -> str:
    """The commit checked out in ``root``, or "" when it is not a git tree or git cannot be run.

    Git searches upwards, so a package directory inside a checkout gives the commit of the checkout.
    """
    try:
        done = subprocess.run(
            ["git", "-C", root, "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return ""
    return done.stdout.strip() if done.returncode == 0 else ""


def unscanned_source(package: str, scanned_dir: str) -> str:
    """Why ``package`` imports code the scan did not read, or "" when it reads the code that runs.

    The scan parses source, the worker imports the classes. They are the same code when the import comes from inside
    the scanned tree, and also when the two trees are checked out at the same commit. Anything else and the timings
    belong to source nobody classified, so the caller stops instead of reporting them. A package that is not installed
    at all gives "": none of its classes can be opened, which the run reports per class.
    """
    try:
        origin = getattr(importlib.util.find_spec(package), "origin", None)
    except (ImportError, ValueError):
        origin = None
    if origin is None:
        return ""
    imported = Path(origin).resolve().parent
    scanned = Path(scanned_dir).resolve()
    if scanned == imported or scanned in imported.parents:
        return ""
    read, runs = tree_commit(str(scanned)), tree_commit(str(imported))
    if read and read == runs:
        return ""
    return (
        f"the scan read {scanned} at {read or 'no git commit'}, "
        f"but {package} imports from {imported} at {runs or 'no git commit'}"
    )


def scan_dirs(scandirs: Sequence[str] = ()) -> Tuple[str, ...]:
    """The entries the scan will use: ``scandirs``, or the defaults if empty."""
    cleaned = tuple(entry.strip() for entry in scandirs if entry.strip())
    return cleaned or DEFAULT_SCAN_DIRS


def _sources(root: Path, scandirs: Sequence[str]) -> Tuple[Path, ...]:
    """Paths under ``root`` named by ``scandirs`` that exist, globs expanded, the rest skipped."""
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


class FoundComm(msgspec.Struct, frozen=True):
    """One communicator class the scan found, named by its full class name."""

    qualname: str
    methods: Tuple[str, ...]
    quant: str = ""
    # The regime the constructor defaults to, for a class that is built at one quantization
    # (FlyDSL): it runs that regime and no other, whatever the class name says.
    ctor_quant: str = ""
    # HIP QuickReduce classes only: the ``QuickReduceRegime`` members declared in the
    # class's own module (AITER and SGLang declare different sets) and the environment
    # variables that module reads, to pick one and to cast bf16 to fp16.
    regimes: Tuple[str, ...] = ()
    env: str = ""
    cast_env: str = ""


class AiterScan(msgspec.Struct, frozen=True):
    """Communicators and quantizations read from one AITER tree."""

    root: Optional[str]
    comms: Tuple[str, ...]
    qr_regimes: Tuple[str, ...]
    fly_quants: Tuple[str, ...]
    found: Tuple[FoundComm, ...] = ()
    error: str = ""
    # The commit of the tree that was read, so a run says which source its competitor list came from.
    commit: str = ""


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
        commit=tree_commit(str(path)),
    )


class SglangScan(msgspec.Struct, frozen=True):
    """Communicator classes read from one SGLang tree."""

    root: Optional[str]
    comms: Tuple[str, ...]
    found: Tuple[FoundComm, ...] = ()
    error: str = ""
    # The commit of the tree that was read, so a run says which source its competitor list came from.
    commit: str = ""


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
    return SglangScan(
        str(path),
        tuple(item.qualname for item in found),
        found,
        commit=tree_commit(str(path)),
    )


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
    (``QuickAllReduceInt4``) offers that quant. A class with neither, whose constructor takes
    a ``quantization`` default (FlyDSL), offers the regime it is built at.
    """
    if item.regimes:
        return item.regimes
    if item.quant:
        return (item.quant,)
    if item.ctor_quant:
        return (item.ctor_quant,)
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
    """Whether one skip entry names this class: a full name exactly, a name with no dot the class name."""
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
    # The environment variables the class's own module reads, "" when it reads neither. Set
    # around its construction, so a class is built the way the sweep asks for.
    quant_env: str
    cast_env: str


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
                "quant_env": item.env,
                "cast_env": item.cast_env,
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
    """The log block: both communicator lists with the commit each was read at, then who runs ``quant``."""
    lines: List[str] = []
    lines.extend(_list_block("Aiter", scan.root, scan.comms, scan.error, scan.commit))
    if scan.root and not scan.error:
        lines.append("QuickReduce regimes: " + (", ".join(scan.qr_regimes) or "(none)"))
        lines.append(
            "FlyDSL quantizations: " + (", ".join(scan.fly_quants) or "(none)")
        )
    lines.extend(
        _list_block("SGLang", sglang.root, sglang.comms, sglang.error, sglang.commit)
    )
    lines.append(
        f"Quant {quant}: a class that offers {quant} runs it, a class that offers regimes "
        "but not this one runs FP if it has it and is left out otherwise, and any other "
        "class runs its plain all-reduce."
    )
    return "\n".join(lines)


def _list_block(
    title: str, root: Optional[str], comms: Sequence[str], error: str, commit: str = ""
) -> List[str]:
    if root is None or error:
        return [f"{title} source: {error or root}"]
    lines = [f"{title} communicators in {root} at {commit or 'no git commit'}:"]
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
    env = _env_name(tree, _QR_ENV)
    cast_env = _env_name(tree, _QR_CAST_ENV)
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
                        ctor_quant=_constructor_quant(node),
                        regimes=module_regimes if hip else (),
                        env=env if hip else "",
                        cast_env=cast_env if hip else "",
                    )
                )
        elif isinstance(node, ast.Assign):
            fly.extend(_fly_quantizations(node))


def _env_name(tree: ast.Module, pattern: re.Pattern[str]) -> str:
    """The environment variable this module reads whose name matches, or "" when it reads none."""
    return next(
        (
            node.value
            for node in ast.walk(tree)
            if isinstance(node, ast.Constant)
            and isinstance(node.value, str)
            and pattern.fullmatch(node.value)
        ),
        "",
    )


def _module_name(root: Path, source: Path) -> str:
    relative = source.relative_to(root).with_suffix("")
    parts = list(relative.parts)
    if parts and parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def _constructor_quant(node: ast.ClassDef) -> str:
    """The regime the class is built at when nobody passes one: the default of its ``quantization``
    parameter, or "" when it has no such parameter or that parameter defaults to None."""
    init = next(
        (
            child
            for child in node.body
            if isinstance(child, ast.FunctionDef) and child.name == "__init__"
        ),
        None,
    )
    if init is None:
        return ""
    arguments = init.args
    named = [*arguments.args, *arguments.kwonlyargs]
    defaults = [
        *([None] * (len(arguments.args) - len(arguments.defaults))),
        *arguments.defaults,
        *arguments.kw_defaults,
    ]
    for argument, default in zip(named, defaults):
        if argument.arg != _QUANT_PARAMETER:
            continue
        if isinstance(default, ast.Constant) and isinstance(default.value, str):
            return default.value.upper()
    return ""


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


def _regime_of(item: FoundComm, quant: str) -> Tuple[str, str]:
    """The regime a planned class runs at ``quant`` (``run_regime``), and how that regime is invoked."""
    if not class_regimes(item):
        return "default", ""
    regime = run_regime(item, quant) or ""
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
        skipped_why = skip_reason(item.qualname, skip, default_skips)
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
        help="Classify the classes the tuner leaves out by default as competing. The list is empty, so this changes "
        "nothing"
        + "".join(f"; {name} ({why})" for name, why in DEFAULT_SKIP.items())
        + ".",
    )
    parser.add_argument(
        "--output",
        default=DEFAULT_OUTPUT_NAME,
        help="CSV file to write; a directory gets %(default)s inside it. Default %(default)s.",
    )
    args = parser.parse_args(argv)

    scandirs = [path for group in args.scandir for path in group]
    skip = [name for group in args.skip for name in group]
    scan = scan_aiter(args.aiter_dir, scandirs)
    sglang = scan_sglang(args.sglang_dir, scandirs)
    print(format_scan(scan, sglang, args.qr_quant))
    for package, scanned_dir in (
        ("aiter", args.aiter_dir),
        ("sglang", args.sglang_dir),
    ):
        mismatch = unscanned_source(package, scanned_dir)
        if mismatch:
            print(
                f"Warning: {mismatch}; a run in this image cannot be guaranteed correct",
                file=sys.stderr,
            )

    rows = classification_rows(scan, sglang, args.qr_quant, skip, args.default_skips)
    output = Path(args.output)
    if output.is_dir() or args.output.endswith(("/", os.sep)):
        output = output / DEFAULT_OUTPUT_NAME
    output.parent.mkdir(parents=True, exist_ok=True)
    with open(output, "w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(format_table(rows))
    planned = sum(row["status"] == "planned" for row in rows)
    print(
        f"{len(rows)} classes ({planned} planned at {args.qr_quant}) written to {output}"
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
