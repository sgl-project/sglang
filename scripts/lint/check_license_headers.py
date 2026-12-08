#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
"""Ratchet-style SPDX license header check for SGLang source files.

Policy (see docs/docs/developer_guide/contribution_guide.mdx):

* Every touched Python / CUDA / C++ / Rust source file must carry an SPDX
  header within its first HEADER_LINES lines:

      # SPDX-License-Identifier: Apache-2.0
      # SPDX-FileCopyrightText: Copyright contributors to the SGLang project

  (``//`` for CUDA/C++/Rust.) The copyright line is recommended but
  optional; a license-only SPDX line is accepted. Files that predate this
  policy are grandfathered until modified; empty files are skipped.

* The license identifier must be in ALLOWED_LICENSES.
* Every copyright holder named in the header must match
  ALLOWED_COPYRIGHT_HOLDERS. The list covers holders already present in the
  tree; adding a NEW third-party holder (e.g. a company copyright on a file
  that is not a genuine third-party import) fails the check. Genuine
  third-party imports: add the holder here with a one-line justification.

Modes:
  check_license_headers.py FILES...   check the given files (pre-commit)
  check_license_headers.py --diff REF check files changed vs merge-base(REF)
  check_license_headers.py --all      check every tracked source file
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from itertools import islice

SOURCE_EXTENSIONS = {".py", ".pyi", ".cu", ".cuh", ".cpp", ".cc", ".h", ".hpp", ".rs"}

# Vendored trees/files exempt from the header policy (mirrors the top-level
# exclude in .pre-commit-config.yaml).
EXCLUDED_PREFIXES = (
    "python/sglang/multimodal_gen/csrc/",
    "python/sglang/kernels/ops/diffusion/render/",
    "python/sglang/kernels/ops/attention/flash_attn/cute/",
    "python/sglang/kernels/jit/csrc/diffusion/vsa_block_sparse_sm100/",
)
EXCLUDED_FILES = {
    f"python/sglang/kernels/ops/{name}.py"
    for name in (
        "gemm/tlx_mm",
        "gemm/tlx_mm_invariance",
        "gemm/tlx_router_gemm",
        "layernorm/tlx_rmsnorm",
        "layernorm/tlx_norm_residual_norm",
        "attention/tlx_qk_norm_rope_kv_cache",
        "moe/tlx_moe",
    )
}

HEADER_LINES = 30

ALLOWED_LICENSES = {
    "Apache-2.0",
    "MIT",
    "BSD-2-Clause",
    "BSD-3-Clause",
    "MPL-2.0",
    "LicenseRef-NvidiaProprietary",
}

# Copyright holders already present in the tree (case-insensitive substring
# match). New third-party holders require a maintainer-approved entry here.
ALLOWED_COPYRIGHT_HOLDERS = [
    "sglang",
    "vllm",
    "nvidia",
    "huggingface",
    "eleutherai",
    "qwen",
    "alibaba",
    "baidu",
    "ernie",
    "antgroup",
    "liquid ai",
    "flashinfer",
    "tri dao",
    "albert gu",
    "songlin yang",
    "yu zhang",
    "advanced micro devices",
    "marlin",
    "elias frantar",
    "xunhaolai",
    "hunyuan",
    "moore threads",
    "colfax",
    "lightseek",
    "xdit",
    "swissai",
    "moonshot",
    "deepseek",
    "lg ai",
    "tsail",
    "paddlepaddle",
    "black forest",
    "instantx",
    "codeplay",
    "intel",
    "deepmind",
    "naver",
    "clova",
    "meta platforms",
    "wentao guo",
    "ted zadouri",
    "zhipuai",
    "torchtune",
    "flydsl",
    "ross wightman",
    "sony research",
    "fastvideo",
    "xinntao",
    "zhewei huang",
    "orionstar",
]

_LICENSE_RE = re.compile(r"SPDX-License-Identifier:\s*(.+?)\s*$")
_COPYRIGHT_RE = re.compile(
    r"(?:SPDX-FileCopyrightText:\s*)?Copyright\s+(?:\(c\)\s+)?(.+?)\s*$",
    re.IGNORECASE,
)
_COMMENT_PREFIX_RE = re.compile(r"^\s*(?:#|//|/\*|\*)\s?")


def _strip_comment(line: str) -> str:
    return _COMMENT_PREFIX_RE.sub("", line)


def suggested_header(path: str) -> str:
    mark = (
        "//"
        if path.rsplit(".", 1)[-1] in {"cu", "cuh", "cpp", "cc", "h", "hpp", "rs"}
        else "#"
    )
    return (
        f"{mark} SPDX-License-Identifier: Apache-2.0\n"
        f"{mark} SPDX-FileCopyrightText: Copyright contributors to the SGLang project"
    )


def check_file(path: str) -> list[str]:
    """Return a list of policy violations for one file (empty = pass)."""
    try:
        with open(path, encoding="utf-8", errors="replace") as f:
            head = list(islice(f, HEADER_LINES))
    except OSError as e:
        return [f"unreadable: {e}"]

    if not any(line.strip() for line in head):
        return []  # empty file (e.g. marker __init__.py)

    lines = [_strip_comment(line) for line in head]
    errors = []

    licenses = [m.group(1) for line in lines if (m := _LICENSE_RE.search(line))]
    if not licenses:
        errors.append(
            "missing SPDX-License-Identifier; add this header at the top of the file:\n"
            + suggested_header(path)
        )
    else:
        for lic in licenses:
            if lic not in ALLOWED_LICENSES:
                errors.append(
                    f"license {lic!r} is not allowed; expected one of: "
                    + ", ".join(sorted(ALLOWED_LICENSES))
                )

    # Copyright lines are optional (license-only SPDX headers are common
    # in-tree), but any holder named must be allowlisted. Lines are only
    # treated as attributions if they carry a year, name "contributors to",
    # or match a known holder — this skips reproduced license text such as
    # "the above Copyright notice, this list of conditions ...".
    holders = []
    for line in lines:
        m = _COPYRIGHT_RE.search(line)
        if not m:
            continue
        holder = m.group(1)
        if (
            re.search(r"\d{4}", holder)
            or "contributors to" in holder.lower()
            or any(allowed in holder.lower() for allowed in ALLOWED_COPYRIGHT_HOLDERS)
        ):
            holders.append(holder)
    for holder in holders:
        if not any(allowed in holder.lower() for allowed in ALLOWED_COPYRIGHT_HOLDERS):
            errors.append(
                f"copyright holder {holder!r} is not in the allowlist. New files should "
                "use 'Copyright contributors to the SGLang project'; do not add company "
                "copyright to existing SGLang files. Genuine third-party imports: add "
                "the holder to ALLOWED_COPYRIGHT_HOLDERS in scripts/lint/"
                "check_license_headers.py with a justification comment."
            )
    return errors


def _git(*args: str) -> str:
    return subprocess.run(
        ["git", *args], check=True, capture_output=True, text=True
    ).stdout


def diff_files(ref: str) -> list[str]:
    merge_base = _git("merge-base", ref, "HEAD").strip()
    out = _git("diff", "--name-only", "--diff-filter=ACMR", merge_base, "HEAD")
    return [line for line in out.splitlines() if line]


def all_files() -> list[str]:
    return _git("ls-files").splitlines()


def wants_check(path: str) -> bool:
    return (
        path.rsplit(".", 1)[-1] in {e.lstrip(".") for e in SOURCE_EXTENSIONS}
        and not path.startswith(EXCLUDED_PREFIXES)
        and path not in EXCLUDED_FILES
    )


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("files", nargs="*")
    parser.add_argument(
        "--diff", metavar="REF", help="check files changed vs merge-base(REF)"
    )
    parser.add_argument(
        "--all", action="store_true", help="check every tracked source file"
    )
    args = parser.parse_args(argv)

    if args.all:
        candidates = all_files()
    elif args.diff:
        candidates = diff_files(args.diff)
    else:
        candidates = args.files

    failures = {}
    for path in candidates:
        if not wants_check(path):
            continue
        errors = check_file(path)
        if errors:
            failures[path] = errors

    for path, errors in failures.items():
        for error in errors:
            print(f"{path}: {error}\n")
    if failures:
        print(f"license header check failed for {len(failures)} file(s)")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
