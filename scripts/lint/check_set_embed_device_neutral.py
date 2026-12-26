#!/usr/bin/env python3
"""
Pre-commit hook: reject `torch.cuda.*()` calls in model `set_embed*` methods.

The EAGLE-family draft worker calls `set_embed_and_head` / `set_embed` on the
draft model at init, on every device. A `torch.cuda.synchronize()` there raises
"Torch not compiled with CUDA enabled" on XPU, CPU and other non-CUDA builds and
kills NEXTN/MTP draft init. Use `current_platform.empty_cache()` /
`current_platform.synchronize()` instead.

Calls inside an `if` count: an `else` after `if _is_npu:` is the branch XPU takes,
and `if torch.cuda.is_available():` skips the cache release on every other device.

With file arguments, only those files are checked; with none, every Python file
under python/sglang/srt/models/ is.
"""

import ast
import sys
import warnings
from pathlib import Path

MODELS_ROOT = Path("python/sglang/srt/models")


def check_file(path: Path):
    try:
        tree = ast.parse(path.read_text(), filename=str(path))
    except (OSError, SyntaxError):
        return
    for fn in ast.walk(tree):
        if not (
            isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef))
            and fn.name.startswith("set_embed")
        ):
            continue
        for node in ast.walk(fn):
            if not isinstance(node, ast.Call):
                continue
            callee = ast.unparse(node.func)
            if callee.startswith("torch.cuda."):
                yield f"{path}:{node.lineno}: {fn.name} calls {callee}()"


def main(argv) -> int:
    # Old escape sequences in some sources are not this check's business.
    warnings.simplefilter("ignore", SyntaxWarning)
    if argv:
        files = [Path(f) for f in argv if f.endswith(".py")]
    else:
        files = sorted(MODELS_ROOT.rglob("*.py"))
    errors = [e for f in files for e in check_file(f)]
    if errors:
        print("ERROR: torch.cuda calls in model set_embed* methods:")
        for error in errors:
            print(f"  {error}")
        print(
            "The draft worker runs these on every device. Use "
            "current_platform.empty_cache() / current_platform.synchronize() "
            "from sglang.srt.platforms."
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
