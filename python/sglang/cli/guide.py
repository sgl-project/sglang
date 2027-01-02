# SPDX-License-Identifier: Apache-2.0
"""CLI Guide: `sglang serve MODEL` runs the Cookbook command for the visible GPUs."""

import json
import os
import re
import shlex
import subprocess
import sys
import tempfile
from importlib import resources
from pathlib import Path
from typing import NoReturn

from sglang.cli import catalog
from sglang.cli.main import COOKBOOK_URL
from sglang.srt.utils.device import get_device_count, get_device_name, is_hip

# The Guide launches the first of these the Cookbook has for the machine.
MODES = ("balanced", "low-latency", "high-throughput")
NO_MODE_MESSAGE = (
    "This model has no mode options in the Cookbook; "
    "using the recommended default configuration."
)
NO_RECIPE_MESSAGE = (
    "Using default flags for {model}. Your SGLang version may be out of date, "
    f"or the Cookbook may not have a recipe yet. Check {COOKBOOK_URL}"
)
NO_MATCH_MESSAGE = (
    "The Cookbook has no command for {model} on {machine} (it has {available}); "
    "launching it with the default flags. To pick fewer GPUs, set {devices_env}."
)
NO_MODEL_MESSAGE = (
    'The Cookbook has no model named {name}.{hint} Run "sglang list" to see '
    'all Cookbook models, or launch another with "sglang serve org/name" '
    'or "sglang serve --model-path MODEL".'
)
NO_QUANT_MESSAGE = (
    "The Cookbook has no {quant} checkpoint matching {name} "
    "(available: {available}{example})."
)
EDIT_PROMPT = (
    'Change a flag ("--port 8000"), remove one ("!--port"), '
    'edit the whole command in your editor ("e"), or press Enter to launch: '
)
EDITOR_HEADER = "# Edit, save and quit; lines starting with # are ignored.\n"

# Cookbook hardware ids by device name, most specific first; some pages
# spell the same GPU differently.
_HARDWARE = (
    ("GB300", ("gb300",)),
    ("B300", ("b300",)),
    ("GB200", ("gb200",)),
    ("B200", ("b200",)),
    ("GB10", ("dgx-spark",)),
    ("RTX PRO 6000", ("rtxpro6000",)),
    ("RTX 5090", ("rtx5090",)),
    ("RTX 4090", ("rtx4090",)),
    ("GH200", ()),
    ("H20-3E", ("h20-3e",)),
    ("H200", ("h200",)),
    ("H100", ("h100",)),
    ("H800", ("h800",)),
    ("A100", ("a100",)),
    ("L20", ("l20",)),
    ("MI355X", ("mi355x",)),
    ("MI350X", ("mi350x",)),
    ("MI325X", ("mi325x",)),
    ("MI300X", ("mi300x",)),
)


def recipes_for_this_machine(model: str) -> list[dict]:
    """Cookbook commands for `model` on the visible GPUs; says so when there are none."""
    recipes = _load_recipes(model)
    if not recipes:
        _log(NO_RECIPE_MESSAGE.format(model=model))
        return []
    device_name, gpus = _detect_gpus()
    hardware = _hardware_ids(device_name)
    matching = [r for r in recipes if r["hw"] in hardware and r["gpus"] == gpus]
    if not matching:
        if device_name:
            machine = f"{gpus}x {device_name}"
        elif gpus:
            machine = f"{gpus} mixed or unknown GPUs"
        else:
            machine = "this machine (no GPU)"
        available = ", ".join(sorted({f"{r['gpus']}x {r['hw']}" for r in recipes}))
        devices_env = "HIP_VISIBLE_DEVICES" if is_hip() else "CUDA_VISIBLE_DEVICES"
        _log(
            NO_MATCH_MESSAGE.format(
                model=model,
                machine=machine,
                available=available,
                devices_env=devices_env,
            )
        )
    return matching


def try_resolve_model(name: str) -> tuple[str | None, str | None]:
    if "/" in name or os.path.exists(name):
        return name, None
    models = catalog.load_models()
    quants = catalog.known_quants(models)
    named, quant, base_name = catalog.find(name=name, models=models, quants=quants)
    if not named:
        close = catalog.suggest(name=name, models=models)
        cmds = " or ".join(f'"sglang serve {c}"' for c in close)
        hint = f" Did you mean {cmds}?" if cmds else ""
        return None, NO_MODEL_MESSAGE.format(name=name.strip() or '""', hint=hint)
    hits = [m for m in named if quant is None or m.effective_quant(quants) == quant]
    if not hits:
        available = sorted(
            {q for m in named if (q := m.effective_quant(quants)) is not None}
        )
        example = (
            f'; e.g. "sglang serve {base_name}:{available[0]}"' if available else ""
        )
        return None, NO_QUANT_MESSAGE.format(
            quant=quant,
            name=name.strip(),
            available=", ".join(available) or "none listed",
            example=example,
        )

    device_name, gpus = _detect_gpus()
    hardware = _hardware_ids(device_name)
    model, *others = catalog.pick(
        base_name=base_name, models=hits, hardware=hardware, gpus=gpus
    )
    model_quant = model.effective_quant(quants)
    label = model.path if model_quant is None else f"{model.path} ({model_quant})"
    if others:
        also = (
            f" Also matching: {', '.join(m.path for m in others)} "
            f'(e.g. "sglang serve {others[0].path}").'
        )
    else:
        also = ""
    _log(f"Model: {label}.{also}")
    hit_quants = {q for m in hits if (q := m.effective_quant(quants)) is not None}
    if quant is None and model_quant is not None and len(hit_quants) > 1:
        machine = (
            f" for {gpus}x {device_name}"
            if gpus and model.has_recipe(hardware, gpus)
            else ""
        )
        other_quants = sorted(
            {
                q
                for m in others
                if (q := m.effective_quant(quants)) is not None and q != model_quant
            }
        )
        if other_quants:
            hint = (
                f" (also available: {', '.join(other_quants)}; "
                f'e.g. "sglang serve {base_name}:{other_quants[0]}", '
                f'or "sglang list {base_name}" to view all)'
            )
        elif others:
            hint = f' (run "sglang list {base_name}" to view all)'
        else:
            hint = ""
        _log(
            f"Auto-selected Cookbook default quantization: "
            f"{model_quant}{machine}{hint}."
        )
    return model.path, None


def resolve_model(name: str) -> str:
    resolved, error = try_resolve_model(name)
    if error is not None:
        _log(error)
        raise SystemExit(1)
    assert resolved is not None
    return resolved


def run_guide(model: str, recipes: list[dict], dry_run: bool) -> None:
    """Print the Cookbook command picked from `recipes`, then exec it."""
    interactive = _is_terminal()
    recipe = _default_recipe(recipes)
    _log(f"Cookbook recipe: {recipe['url']}")
    if recipe["verified"] != "verified":
        _log(
            "Warning: the Cookbook has not verified this command yet "
            f"({recipe['verified']})."
        )
    env, argv = recipe["env"], command_argv(recipe["command"])
    if dry_run:
        print(recipe["command"])
        return
    if interactive:
        env, argv = _ask_edits(env=env, argv=argv, command=recipe["command"])
    else:
        print(recipe["command"])
    yours = [key for key in env if os.environ.get(key, env[key]) != env[key]]
    if yours:
        _log(f"Using your exported {', '.join(yours)} instead of the Cookbook's.")

    _log(
        f'To change flags: run "sglang serve {model} --dry-run" to print the '
        "command, edit it, then run it."
    )
    sys.stdout.flush()
    sys.stderr.flush()
    os.execvpe(
        sys.executable,
        [sys.executable, "-m", "sglang.cli.main", "serve", *argv],
        {**env, **os.environ},
    )


def command_argv(command: str) -> list[str]:
    """Arguments after `sglang serve` in a Cookbook command."""
    return _split_command(command)[1]


def format_command(env: dict[str, str], argv: list[str]) -> str:
    """Render a command in the Cookbook's one-flag-per-line style."""
    lines = [
        f"{key}={shlex.quote(value) if value else ''}" for key, value in env.items()
    ]
    lines.append("sglang serve")
    lines += [f"  {shlex.join(group)}" for group in _flag_groups(argv)]
    return " \\\n".join(lines)


def edit_flags(argv: list[str], edits: str) -> list[str]:
    """Apply `--flag value` (set or add) and `!--flag` (remove) to argv."""
    tokens = [
        part
        for token in shlex.split(edits)
        for part in (token.split("=", 1) if token.startswith("--") else [token])
    ]
    groups = _flag_groups(argv)
    for edit in _flag_groups(tokens):
        flag = edit[0]
        if flag.startswith("!--"):
            if len(edit) > 1:
                raise ValueError(f"{flag} takes no value.")
            kept = [group for group in groups if group[0] != flag[1:]]
            if len(kept) == len(groups):
                raise ValueError(f"{flag[1:]} is not in the command.")
            groups = kept
        elif flag.startswith("--"):
            flags = [group[0] for group in groups]
            if flag in flags:
                groups[flags.index(flag)] = edit
            else:
                groups.append(edit)
        else:
            raise ValueError(f'Expected a flag such as "--port 8000", got {flag!r}.')
    return [token for group in groups for token in group]


def _split_command(command: str) -> tuple[list[str], list[str]]:
    """Shell words before `sglang serve`, and the arguments after it."""
    lines = [line.rstrip(" \\") for line in command.strip().splitlines()]
    words = shlex.split(
        " ".join(line for line in lines if not line.lstrip().startswith("#"))
    )
    for i in range(len(words) - 1):
        if words[i : i + 2] == ["sglang", "serve"]:
            return words[:i], words[i + 2 :]
    raise ValueError('No "sglang serve" in the command')


def _parse_command(command: str) -> tuple[dict[str, str], list[str]]:
    """Env and arguments of a `KEY=VALUE ... sglang serve ...` command."""
    words, argv = _split_command(command)
    env = {}
    for word in words:
        key, sep, value = word.partition("=")
        if not (sep and key.isidentifier()):
            raise ValueError(f'Expected KEY=VALUE before "sglang serve", got {word!r}')
        env[key] = value
    return env, argv


def _flag_groups(argv: list[str]) -> list[list[str]]:
    groups = []
    for token in argv:
        if token.startswith(("--", "!--")) or not groups:
            groups.append([token])
        else:
            groups[-1].append(token)
    return groups


def _default_recipe(recipes: list[dict]) -> dict:
    by_mode = {}
    for recipe in recipes:
        by_mode.setdefault(recipe["mode"], recipe)
    if None in by_mode:
        _log(NO_MODE_MESSAGE)
        return by_mode[None]

    modes = sorted(by_mode, key=lambda m: MODES.index(m) if m in MODES else len(MODES))
    _log(f"Mode: {modes[0]} (default; available: {', '.join(modes)})")
    return by_mode[modes[0]]


def _ask_edits(
    env: dict[str, str], argv: list[str], command: str
) -> tuple[dict[str, str], list[str]]:
    print(command)
    while True:
        answer = _ask(EDIT_PROMPT).strip()
        if not answer:
            return env, argv
        try:
            if answer == "e":
                env, argv = _edit_in_editor(env=env, argv=argv)
            else:
                argv = edit_flags(argv=argv, edits=answer)
        except ValueError as e:
            _log(str(e))
            continue
        print(format_command(env=env, argv=argv))


def _edit_in_editor(
    env: dict[str, str], argv: list[str]
) -> tuple[dict[str, str], list[str]]:
    """Open the command in $VISUAL or $EDITOR, then parse what the user saved."""
    editor = os.environ.get("VISUAL") or os.environ.get("EDITOR") or "vi"
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / "command.sh"
        path.write_text(EDITOR_HEADER + format_command(env=env, argv=argv) + "\n")
        try:
            code = subprocess.call([*shlex.split(editor), str(path)])
            if code:
                raise ValueError(f"{editor} exited with code {code}")
            return _parse_command(path.read_text())
        except (OSError, ValueError) as e:
            raise ValueError(f"{e}; the command is unchanged.")
        except KeyboardInterrupt:
            _cancel()


def _ask(prompt: str) -> str:
    try:
        return input(prompt)
    except (EOFError, KeyboardInterrupt):
        _cancel()


def _cancel() -> NoReturn:
    _log("\nCancelled; nothing launched.")
    raise SystemExit(130)


def _is_terminal() -> bool:
    return sys.stdin.isatty() and sys.stdout.isatty()


def _load_recipes(model: str) -> list[dict]:
    if "/" not in model:
        return []
    path = (
        resources.files("sglang.cli") / "_commands" / f"{model.replace('/', '--')}.json"
    )
    return json.loads(path.read_text()) if path.is_file() else []


def _detect_gpus() -> tuple[str | None, int]:
    count = get_device_count()
    if not count:
        return None, count
    device_name = get_device_name()
    hardware = _hardware_ids(device_name)
    if any(_hardware_ids(get_device_name(i)) != hardware for i in range(1, count)):
        return None, count
    return device_name, count


_A100_80GB_RE = re.compile(r"\bA100(?![0-9])\b.*\b80\s*GB\b")
_MIG_RE = re.compile(r"\bMIG\b")


def _hardware_ids(device_name: str | None) -> tuple[str, ...]:
    if not device_name:
        return ()
    upper = device_name.upper()
    for name, hardware in _HARDWARE:
        if name == "A100":
            if _A100_80GB_RE.search(upper) and not _MIG_RE.search(upper):
                return hardware
        elif name in upper:
            return hardware
    return ()


def _log(message: str) -> None:
    print(message, file=sys.stderr)
