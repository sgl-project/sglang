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
``python3 scan_comms.py``.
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

# Where the communicators live. Each entry is a directory or a file, relative
# to the AITER tree (``--aiter-dir``) or to the directory that contains the
# ``sglang`` package (``--sglang-dir``); a tree is read for the entries it has
# and ignores the others. An entry may use ``*``. The rest of each tree is
# kernels.
# FlyDSL all-reduce is whichever ``quick_allreduce*.py`` that revision ships:
# ``quick_allreduce.py`` on current AITER, ``quick_allreduce_int4.py`` on
# older trees such as 90596736. The scan reads the files that exist.
SCAN_DIRS: Tuple[str, ...] = (
    "aiter/dist/device_communicators",
    "aiter/ops/flydsl",
    "sglang/srt/distributed/device_communicators",
)

_AR_METHOD = re.compile(r"(all_?reduce|fly_ar)", re.IGNORECASE)
# Methods that ``all_reduce_worker._pick_collective`` can dispatch.
CALLABLE_METHODS = frozenset(
    {
        "all_reduce",
        "allreduce",
        "custom_all_reduce",
        "quick_all_reduce",
        "pcie_ipc_all_reduce",
        "outplace_all_reduce",
        "fly_ar",
        "lamport_all_reduce",
    }
)
_EXCLUDE_PREFIXES = ("_", "should", "init", "uses", "supports")
_EXCLUDE_SUBSTRINGS = ("fused", "rmsnorm")
_EXCLUDE_SUFFIXES = ("rms", "residual", "add")
_SKIP_DIR_PARTS = frozenset({"__pycache__", "kernels"})
_SKIP_CLASSES = frozenset(
    {
        "FlyDSLQuickAllReduce",  # wrapper around ops.flydsl.quick_allreduce.FlyQuickAllReduce
        "DeviceCommunicatorBase",  # abstract base class
    }
)

# The constructor keyword a class takes its quantization regime from, whose default is the
# regime it runs when the tuner does not pass one.
_QUANT_PARAMETER = "quantization"

DEFAULT_OUTPUT_NAME = "scan_comms.csv"

_COMM_NAME = re.compile(r"(AllReduce|Allreduce|Communicator)$")

_QUANT_CLASS = re.compile(r"QuickAllReduce(Int4|INT4|INT8|INT6|INT3|FP8|FP)$")

# The environment variables a QuickReduce module reads to pick its regime and to decide
# whether bf16 is cast to fp16. AITER spells them ``AITER_QUICK_REDUCE_...`` and SGLang
# ``ROCM_QUICK_REDUCE_...``, and each module ignores the other's spelling, so the names a
# module reads are taken from that module.
_QR_ENV = re.compile(r"[A-Z_]*QUICK_REDUCE_QUANTIZATION")
_QR_CAST_ENV = re.compile(r"[A-Z_]*QUICK_REDUCE_CAST_BF16_TO_FP16")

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


def _sources(root: Path) -> Tuple[Path, ...]:
    """Paths under ``root`` named by ``SCAN_DIRS`` that exist, globs expanded, the rest skipped."""
    sources: List[Path] = []
    for entry in SCAN_DIRS:
        if any(char in entry for char in "*?["):
            sources.extend(sorted(path.relative_to(root) for path in root.glob(entry)))
        elif (root / entry).exists():
            sources.append(Path(entry))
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


def scan_aiter(root: Optional[str]) -> AiterScan:
    """Parse ``root`` and return the communicator classes and quant names.

    ``None`` is a run that named no AITER tree: nothing is parsed, and only the SGLang
    classes compete. Nothing is imported either way. A tree that is not there is an empty
    scan with ``error`` set, so the tuner can still run.
    """
    if root is None:
        return AiterScan(None, (), (), ())
    path = Path(root)
    if not path.is_dir():
        return AiterScan(None, (), (), (), error=f"{root} is not a directory")
    found, regimes, fly, found_any = _scan_files(path, _sources(path))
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


def scan_sglang(root: Optional[str]) -> SglangScan:
    """Parse SGLang's device communicators. Nothing is imported.

    ``root`` is the directory that contains the ``sglang`` package, and ``None`` a run
    that named no SGLang tree: nothing is parsed, and only the AITER classes compete.
    """
    if root is None:
        return SglangScan(None, ())
    path = Path(root)
    if not path.is_dir():
        return SglangScan(None, (), error=f"{root} is not a directory")
    found, _regimes, _fly, found_any = _scan_files(path, _sources(path))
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


def run_regimes(item: FoundComm, quant: str) -> Tuple[str, ...]:
    """The regimes ``item`` competes at when the sweep asks for ``quant``, empty if it does not run.

    A class that offers no regimes has nothing to select and runs its plain all-reduce. One that
    offers ``quant`` runs it, and when it offers lossless ``FP`` as well it runs that too, as a
    competitor of its own: both are then in the raw results, and ``--allow-lossy`` decides between
    them in the summary, without timing anything again. A class that offers regimes but not
    ``quant`` falls back to ``FP``, and one whose only regimes are lossy (FlyDSL's INT4) does not
    run at any other quant, so a lossless sweep stays lossless.
    """
    regimes = class_regimes(item)
    if not regimes:
        return (quant,)
    return tuple(dict.fromkeys(name for name in (quant, "FP") if name in regimes))


def resolve_kind(methods: Sequence[str], quant_suffix: str = "") -> str:
    """Map scanned method names (and optional quant suffix) to one backend adapter kind, or ``""``."""
    names = set(methods)
    if quant_suffix or ("allreduce" in names and "quick_all_reduce" not in names):
        return "quant"
    if "quick_all_reduce" in names:
        return "quick"
    if "custom_all_reduce" in names:
        return "custom"
    if "pcie_ipc_all_reduce" in names:
        return "pcie"
    if "fly_ar" in names:
        return "fly"
    if "outplace_all_reduce" in names:
        return "outplace"
    if "all_reduce" in names:
        return "plain"
    if "lamport_all_reduce" in names:
        return "lamport"
    return ""


def _call_methods(item: FoundComm) -> bool:
    """Whether the class body defines a collective this tuner can call."""
    return bool(resolve_kind(item.methods, item.quant))


def _entry_matches(qualname: str, entry: str) -> bool:
    """Whether one skip entry names this class: a full name exactly, a name with no dot the class name."""
    short = qualname.rsplit(".", 1)[-1]
    return entry == qualname or ("." not in entry and entry == short)


def skip_reason(qualname: str, extra: Sequence[str] = ()) -> Optional[str]:
    """Why this class is left out of the timing, or None when it competes.

    Only the run decides. No class is dropped for its name: the tuner runs on more
    than one architecture, so a class written for another device still competes, and
    one that hangs is kept so it can be debugged.
    """
    if any(_entry_matches(qualname, entry) for entry in extra):
        return "named in --skip"
    return None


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
    kind: str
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
) -> Tuple[Dict[str, OpenerSpec], Tuple[str, ...], Tuple[str, ...], Tuple[str, ...]]:
    """One opener per competitor this tuner can call: a class, at a regime it runs (``run_regimes``).

    The key is the full class name the scan returned, and ``<class>@<regime>``
    for a class that competes at two regimes, so that its lossy and its
    lossless run are two competitors with names of their own. ``params``
    carries the class name and the methods the scan saw, and
    ``params["quant"]`` the regime of this competitor. It does not include
    the process group or the device. The second item is classes that are not
    opened, each with why: no collective to call, or ``skip_reason``. The
    third item is classes that offer regimes but not ``quant`` and run their
    lossless default ``FP``. The fourth item is classes that offer regimes
    but not ``quant`` and whose only regimes are lossy, so they are left out.
    """
    aiter_names = set(scan.comms)
    plan: Dict[str, OpenerSpec] = {}
    defaulted: List[str] = []
    left_out: List[str] = []
    skipped: List[str] = []
    for item in _scanned(scan, sglang):
        why = skip_reason(item.qualname, skip)
        if why is not None:
            skipped.append(f"{item.qualname} (skipped: {why})")
            continue
        if not _call_methods(item):
            skipped.append(item.qualname)
            continue
        regimes = class_regimes(item)
        running = run_regimes(item, quant)
        if not running:
            left_out.append(
                f"{item.qualname} ({quant} is not one of its regimes: {', '.join(regimes)}; "
                "no lossless default)"
            )
            continue
        if regimes and quant not in running:
            defaulted.append(
                f"{item.qualname} ({quant} is not one of its regimes: {', '.join(regimes)}; "
                f"runs its default {running[0]})"
            )
        lift_cap = (
            ignore_acr_max_size if item.qualname in aiter_names else ignore_scr_max_size
        )
        primary_methods = tuple(
            m for m in item.methods if m != "lamport_all_reduce"
        )
        primary_kind = resolve_kind(primary_methods, item.quant)
        for regime in running:
            if primary_kind:
                name = (
                    item.qualname
                    if len(running) == 1
                    else f"{item.qualname}@{regime}"
                )
                plan[name] = {
                    "opener": "scanned",
                    "params": {
                        "qualname": item.qualname,
                        "kind": primary_kind,
                        "methods": primary_methods or item.methods,
                        "quant_suffix": item.quant,
                        "quant": regime,
                        "lift_cap": bool(lift_cap),
                        "cast_bf16_to_fp16": bool(qr_cast_bf16_to_fp16),
                        "quant_env": item.env,
                        "cast_env": item.cast_env,
                    },
                }
        if "lamport_all_reduce" in item.methods:
            lamport_name = (
                f"{item.qualname}@lamport" if primary_kind else item.qualname
            )
            plan[lamport_name] = {
                "opener": "scanned",
                "params": {
                    "qualname": item.qualname,
                    "kind": "lamport",
                    "methods": ("lamport_all_reduce",),
                    "quant_suffix": "",
                    "quant": running[0],
                    "lift_cap": False,
                    "cast_bf16_to_fp16": False,
                    "quant_env": "",
                    "cast_env": "",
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
            files = sorted(
                p
                for p in target.rglob("*.py")
                if not any(part in _SKIP_DIR_PARTS for part in p.parts)
            )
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


def _is_excluded_method(name: str) -> bool:
    low = name.lower()
    return (
        low.startswith(_EXCLUDE_PREFIXES)
        or any(s in low for s in _EXCLUDE_SUBSTRINGS)
        or low.endswith(_EXCLUDE_SUFFIXES)
    )


def _select_methods(methods: Sequence[str]) -> Tuple[str, ...]:
    """Select the competition method(s) for a class.

    - If an ``outplace*`` method exists alongside others, pick it.
    - Otherwise preserve specialized entry points (``quick_all_reduce``, ``custom_all_reduce``)
      before falling back to ``all_reduce`` or the first surviving method, so the worker
      dispatches the same path the server uses (env setup, cap lifting, graph registration).
    - Keep ``lamport_all_reduce`` as a separate gfx1250 entry when present.
    """
    out: List[str] = []
    lamport = [m for m in methods if m == "lamport_all_reduce"]
    rest = [m for m in methods if m != "lamport_all_reduce"]
    if rest:
        if len(rest) > 1:
            outplace = [m for m in rest if m.lower().startswith("outplace")]
            if outplace:
                out.append(outplace[0])
            elif "quick_all_reduce" in rest:
                out.append("quick_all_reduce")
            elif "custom_all_reduce" in rest:
                out.append("custom_all_reduce")
            elif "all_reduce" in rest:
                out.append("all_reduce")
            else:
                out.append(rest[0])
        else:
            out.append(rest[0])
    out.extend(lamport)
    return tuple(out)


def _comm_methods(node: ast.ClassDef) -> Tuple[str, ...]:
    names: List[str] = []
    for child in node.body:
        if (
            isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))
            and not _is_excluded_method(child.name)
            and _AR_METHOD.search(child.name)
            and child.name not in names
        ):
            names.append(child.name)
    return _select_methods(names)


def _is_communicator(node: ast.ClassDef) -> bool:
    if node.name.startswith("_") or node.name in _SKIP_CLASSES:
        return False
    if _comm_methods(node):
        return True
    return bool(_COMM_NAME.search(node.name) or _QUANT_CLASS.search(node.name))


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


def _invoked_by(item: FoundComm, regime: str) -> Tuple[str, str]:
    """The ``regime`` and ``invoked_by`` cells of one planned competitor: the class at this regime."""
    if not class_regimes(item):
        return "default", ""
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
) -> List[Dict[str, str]]:
    """One row per competitor the tuner plans at ``quant``, and one per class it does not plan.

    ``status`` is ``planned`` (the class has a collective method to call; the scan reads source
    only, so it does not know the class can be constructed), ``skipped`` (``skip_reason`` says
    why) or ``not opened`` (no collective method to call). ``regime`` is filled for planned classes:
    ``quant`` where the class offers it, ``FP`` where it offers regimes but not ``quant`` and has
    ``FP`` (``reason`` says so), ``default`` for a plain all-reduce. A class that offers both gets
    a row per regime, because it competes twice. A class with regimes but no ``FP`` is ``left out``.
    ``invoked_by`` says how the regime is selected.
    """
    plan, _skipped, defaulted, left_out = backend_plan(scan, sglang, quant, skip=skip)
    planned: Dict[str, List[str]] = {}
    for spec in plan.values():
        planned.setdefault(spec["params"]["qualname"], []).append(
            spec["params"]["quant"]
        )
    defaulted_why = dict(entry[:-1].split(" (", 1) for entry in defaulted)
    left_out_why = dict(entry[:-1].split(" (", 1) for entry in left_out)
    rows: List[Dict[str, str]] = []
    for item in _scanned(scan, sglang):
        qualname = item.qualname
        skipped_why = skip_reason(qualname, skip)
        if qualname in planned:
            cells = [_invoked_by(item, regime) for regime in planned[qualname]]
            status, reason = "planned", defaulted_why.get(qualname, "")
        else:
            cells = [("", "")]
            if skipped_why is not None:
                status, reason = "skipped", skipped_why
            elif qualname in left_out_why:
                status, reason = "left out", left_out_why[qualname]
            else:
                status, reason = "not opened", "no collective method to call"
        for regime, invoked_by in cells:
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
    path, ``python3 scan_comms.py``, or as ``python3 -m sglang.auto_tune.scan_comms``.
    """
    parser = argparse.ArgumentParser(
        description="List the communicator classes found in the AITER and SGLang source trees as CSV."
    )
    parser.add_argument(
        "--aiter-dir",
        help="AITER tree to parse, for example /sgl-workspace/aiter. Without it AITER is not parsed.",
    )
    parser.add_argument(
        "--sglang-dir",
        help="Directory that contains the sglang package to parse, for example /sgl-workspace/sglang/python. "
        "Without it SGLang is not parsed.",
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
        "--output",
        default=DEFAULT_OUTPUT_NAME,
        help="CSV file to write; a directory gets %(default)s inside it. Default %(default)s.",
    )
    args = parser.parse_args(argv)
    if args.aiter_dir is None and args.sglang_dir is None:
        parser.error("give --aiter-dir, --sglang-dir or both: there is no tree to scan")

    skip = [name for group in args.skip for name in group]
    scan = scan_aiter(args.aiter_dir)
    sglang = scan_sglang(args.sglang_dir)
    print(format_scan(scan, sglang, args.qr_quant))
    for package, scanned_dir in (
        ("aiter", args.aiter_dir),
        ("sglang", args.sglang_dir),
    ):
        if scanned_dir is None:
            continue
        mismatch = unscanned_source(package, scanned_dir)
        if mismatch:
            print(
                f"Warning: {mismatch}; a run in this image cannot be guaranteed correct",
                file=sys.stderr,
            )

    rows = classification_rows(scan, sglang, args.qr_quant, skip)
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
    classes = len({row["qualname"] for row in rows})
    print(
        f"{classes} classes, {len(rows)} rows ({planned} planned at {args.qr_quant}) written to {output}"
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
