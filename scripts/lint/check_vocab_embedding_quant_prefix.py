#!/usr/bin/env python3
"""
Pre-commit hook: require a non-empty `prefix` whenever a model passes a
non-None `quant_config` to `VocabParallelEmbedding` or `ParallelLMHead`.

An empty prefix prevents quantization exclusion and layer-selection rules
(such as `exclude_modules` or `ignore`) from matching checkpoint layer names.
"""

import ast
import sys
import warnings
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
MODELS_DIR = REPO_ROOT / "python" / "sglang" / "srt" / "models"


def _display_path(path: Path) -> str:
    try:
        return path.relative_to(REPO_ROOT).as_posix()
    except ValueError:
        return str(path)


def _is_embedding_tp_kwargs_call(expr: ast.expr) -> bool:
    if not isinstance(expr, ast.Call):
        return False
    func = expr.func
    if isinstance(func, ast.Name):
        return func.id == "get_embedding_tp_kwargs"
    return isinstance(func, ast.Attribute) and func.attr == "get_embedding_tp_kwargs"


def check_file(path: Path):
    if not path.is_file():
        return
    try:
        source = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return
    if "VocabParallelEmbedding" not in source and "ParallelLMHead" not in source:
        return
    try:
        tree = ast.parse(source, filename=str(path))
    except SyntaxError:
        return
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if isinstance(node.func, ast.Name):
            target = node.func.id
        elif isinstance(node.func, ast.Attribute):
            target = node.func.attr
        else:
            continue
        if target not in ("VocabParallelEmbedding", "ParallelLMHead"):
            continue
        keywords = {k.arg: k.value for k in node.keywords if k.arg is not None}
        quant_config = keywords.get("quant_config")
        if quant_config is None or (
            isinstance(quant_config, ast.Constant) and quant_config.value is None
        ):
            continue
        prefix = keywords.get("prefix")
        if prefix is None:
            has_opaque_kwargs = any(
                k.arg is None and not _is_embedding_tp_kwargs_call(k.value)
                for k in node.keywords
            )
            if has_opaque_kwargs:
                continue
            missing_prefix = True
        else:
            missing_prefix = isinstance(prefix, ast.Constant) and prefix.value in (
                "",
                None,
            )
        if missing_prefix:
            yield (
                f"  {_display_path(path)}:{node.lineno}: {target}(..., quant_config=...) "
                "is missing a non-empty prefix"
            )


def main(argv) -> int:
    warnings.simplefilter("ignore", SyntaxWarning)
    paths = [Path(arg).resolve() for arg in argv if arg.endswith(".py")]
    if not argv or Path(__file__).resolve() in paths:
        paths = sorted(MODELS_DIR.rglob("*.py"))
        if not paths:
            print(f"ERROR: no Python files under {MODELS_DIR}")
            return 1
    errors = [error for path in paths for error in check_file(path)]
    if errors:
        print(
            "ERROR: VocabParallelEmbedding / ParallelLMHead calls with quant_config "
            "must pass a non-empty prefix:"
        )
        print("\n".join(errors))
        print(
            'Pass `prefix=add_prefix("<layer_name>", prefix)` matching the '
            "checkpoint weight name."
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
