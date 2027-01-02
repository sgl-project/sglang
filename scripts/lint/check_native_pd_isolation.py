# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Keep SCALA selection in the PD factory and out of the native transfer path."""

import ast
import re
from pathlib import Path

PD = Path("python/sglang/srt/disaggregation")
NATIVE_MODULES = (
    "base/conn.py",
    "common/utils.py",
    "decode.py",
    "prefill.py",
    "nixl/conn.py",
)
SCALA_NAME = re.compile(r"^(enable_scala$|scala(?:_|$)|Scala[A-Z]|SCALA(?:_|$))")


def referenced_names(node):
    if isinstance(node, ast.ImportFrom) and node.module:
        yield from node.module.split(".")
    elif isinstance(node, ast.alias):
        yield from node.name.split(".")
    elif isinstance(node, ast.Name):
        yield node.id
    elif isinstance(node, ast.Attribute):
        yield node.attr


def main() -> int:
    failed = False
    for module in NATIVE_MODULES:
        path = PD / module
        tree = ast.parse(path.read_bytes(), filename=str(path))
        for node in ast.walk(tree):
            for name in referenced_names(node):
                if SCALA_NAME.match(name):
                    print(f"{path}:{node.lineno}: native PD must not depend on {name}")
                    failed = True
    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
