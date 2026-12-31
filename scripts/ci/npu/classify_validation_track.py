#!/usr/bin/env python3
"""Classify changed files into the NPU CI validation track.

Implements the dual-track isolation rule for sgl-project/sglang#50927 while
preserving #50560's checkout-by-default semantics for product code:

- ``product`` (default, ``use_image_sglang=false``, ``product_health_eligible=true``):
  Used whenever any changed file touches product code, packaging/dependency
  specs, CI workflows/scripts, multimodal_gen (which does not use the
  image-sglang overlay), or when the diff is empty/unavailable.
- ``test-only`` (``use_image_sglang=true``, ``product_health_eligible=false``):
  Used automatically when every changed file is a test, benchmark, or doc file
  and at least one test/benchmark file was changed. Tests/helpers run from the
  checkout while product code comes from the preinstalled image.
- ``image-sglang`` (``use_image_sglang=true``, ``product_health_eligible=false``):
  Explicit manual opt-in (e.g. ``use_image_sglang=true`` for image qualification
  or scoped nightly dispatch).

Any ambiguous, unrecognized, or empty diff fails closed to ``product``.
"""

from __future__ import annotations

import argparse
import json
import posixpath
import sys
from pathlib import Path
from typing import Iterable, NamedTuple

# Paths taken from the checkout even in image-sglang mode:
# - test/ and benchmark/ are executed directly from the checkout
# - python/sglang/test/ and python/sglang/benchmark/ are synced over the
#   image's installed sglang package by the NPU stage templates and
#   run_npu_testcase.sh.
#
# python/sglang/multimodal_gen/test/ is intentionally excluded because the NPU
# multimodal_gen jobs do not use the image-sglang overlay.
_TEST_OR_BENCHMARK_PREFIXES = (
    "test/",
    "python/sglang/test/",
    "python/sglang/benchmark/",
    "benchmark/",
)

_DOC_PREFIXES = ("docs/",)


class TrackDecision(NamedTuple):
    validation_track: str
    use_image_sglang: bool
    product_health_eligible: bool
    reason: str
    track_label: str
    test_files: tuple[str, ...]
    doc_files: tuple[str, ...]
    product_or_infra_files: tuple[str, ...]


def normalize_repo_path(raw_path: str) -> str | None:
    """Normalize a changed-file path to repo-relative POSIX form.

    Returns None for blank lines. Leading ``./`` and ``/`` are stripped and
    ``..`` segments are resolved with ``posixpath.normpath`` so traversal paths
    such as ``test/../python/sglang/srt/foo.py`` cannot masquerade as tests.
    """
    cleaned = raw_path.strip().replace("\\", "/")
    if not cleaned:
        return None
    while cleaned.startswith("./") or cleaned.startswith("/"):
        cleaned = cleaned[2:] if cleaned.startswith("./") else cleaned[1:]
    if not cleaned:
        return None
    normalized = posixpath.normpath(cleaned)
    if normalized == ".":
        return None
    return normalized


def is_doc_only_path(path: str) -> bool:
    """True for non-runtime documentation files that may accompany a test PR."""
    return path.startswith(_DOC_PREFIXES) or path.lower().endswith(".md")


def is_test_or_benchmark_path(path: str) -> bool:
    """True for test/benchmark paths overlaid or executed from the checkout."""
    if path.startswith("..") or is_doc_only_path(path):
        return False
    return path.startswith(_TEST_OR_BENCHMARK_PREFIXES)


def format_image_short(image: str) -> str:
    """Extract a concise ``repo:tag`` or ``repo@digest`` label from an image ref."""
    cleaned = image.strip()
    if not cleaned:
        return "unknown"
    return cleaned.rsplit("/", 1)[-1]


def format_track_label(
    *,
    use_image_sglang: bool,
    image: str = "",
    checkout_sha: str = "",
) -> str:
    """Build the auditable ``product=..., test=...`` provenance label."""
    short_sha = checkout_sha.strip()[:12] or "unknown"
    if use_image_sglang:
        return f"product=image:{format_image_short(image)}, test={short_sha}"
    return f"product=checkout:{short_sha}, test={short_sha}"


def classify_changed_files(
    files: Iterable[str],
    *,
    force_checkout: bool = False,
    force_image: bool = False,
    image: str = "",
    checkout_sha: str = "",
) -> TrackDecision:
    """Classify changed repo paths into ``product``, ``test-only``, or ``image-sglang``."""
    if force_checkout and force_image:
        raise ValueError("force_checkout and force_image cannot both be true")

    test_files: list[str] = []
    doc_files: list[str] = []
    product_or_infra_files: list[str] = []

    for raw in files:
        path = normalize_repo_path(raw)
        if path is None:
            continue
        if is_doc_only_path(path):
            doc_files.append(path)
        elif is_test_or_benchmark_path(path):
            test_files.append(path)
        else:
            product_or_infra_files.append(path)

    if force_checkout:
        track = "product"
        use_image = False
        eligible = True
        reason = "checkout forced by explicit override"
    elif force_image:
        track = "image-sglang"
        use_image = True
        eligible = False
        reason = "image sglang requested by explicit opt-in"
    elif product_or_infra_files:
        track = "product"
        use_image = False
        eligible = True
        sample = ", ".join(product_or_infra_files[:3])
        extra = (
            f" (+{len(product_or_infra_files) - 3} more)"
            if len(product_or_infra_files) > 3
            else ""
        )
        reason = f"diff touches product/infra files: {sample}{extra}"
    elif test_files:
        track = "test-only"
        use_image = True
        eligible = False
        reason = (
            f"diff changes only test/benchmark files ({len(test_files)} test/bench"
            + (f", {len(doc_files)} doc" if doc_files else "")
            + "; no product code under python/sglang/)"
        )
    else:
        track = "product"
        use_image = False
        eligible = True
        if doc_files:
            reason = (
                "diff has no test/benchmark files (doc-only); defaulting to checkout"
            )
        else:
            reason = (
                "changed-file list is empty or unavailable; failing closed to checkout"
            )

    label = format_track_label(
        use_image_sglang=use_image,
        image=image,
        checkout_sha=checkout_sha,
    )
    return TrackDecision(
        validation_track=track,
        use_image_sglang=use_image,
        product_health_eligible=eligible,
        reason=reason,
        track_label=label,
        test_files=tuple(test_files),
        doc_files=tuple(doc_files),
        product_or_infra_files=tuple(product_or_infra_files),
    )


def _write_github_output(path: Path, decision: TrackDecision) -> None:
    lines = [
        f"validation_track={decision.validation_track}",
        f"use_image_sglang={'true' if decision.use_image_sglang else 'false'}",
        f"product_health_eligible={'true' if decision.product_health_eligible else 'false'}",
        f"track_label={decision.track_label}",
        f"track_reason={decision.reason}",
    ]
    with path.open("a", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def _write_github_summary(
    path: Path,
    decision: TrackDecision,
    *,
    image: str,
) -> None:
    accounting = (
        "counted toward product-code health"
        if decision.product_health_eligible
        else "NOT counted toward product-code health (isolated track)"
    )
    lines = [
        "### NPU Validation Track",
        "",
        f"- **Track:** `{decision.validation_track}` (`{decision.track_label}`)",
        f"- **Product code source:** `{'image' if decision.use_image_sglang else 'checkout'}`",
        f"- **Health accounting:** {accounting}",
        f"- **Reason:** {decision.reason}",
    ]
    if decision.use_image_sglang and image:
        lines.append(f"- **Image:** `{image}`")
    lines.append("")
    with path.open("a", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Classify changed files into the NPU CI validation track."
    )
    parser.add_argument(
        "--changed-files",
        type=Path,
        default=None,
        help="Path to a newline-delimited list of changed repo-relative paths.",
    )
    parser.add_argument(
        "--force-checkout",
        action="store_true",
        help="Force checkout (product) track regardless of diff.",
    )
    parser.add_argument(
        "--force-image",
        action="store_true",
        help="Force image-sglang track (explicit manual opt-in).",
    )
    parser.add_argument(
        "--image",
        default="",
        help="Container image reference used when running on the image track.",
    )
    parser.add_argument(
        "--checkout-sha",
        default="",
        help="Checked-out commit SHA for provenance annotation.",
    )
    parser.add_argument(
        "--github-output",
        type=Path,
        default=None,
        help="Append GitHub Actions outputs to this file.",
    )
    parser.add_argument(
        "--github-summary",
        type=Path,
        default=None,
        help="Append a Markdown track summary to this file.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="emit_json",
        help="Print the classification result as JSON to stdout.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(argv)
    files: list[str] = []
    if args.changed_files is not None and args.changed_files.is_file():
        files = args.changed_files.read_text(encoding="utf-8").splitlines()

    try:
        decision = classify_changed_files(
            files,
            force_checkout=args.force_checkout,
            force_image=args.force_image,
            image=args.image,
            checkout_sha=args.checkout_sha,
        )
    except ValueError as exc:
        print(f"::error::{exc}", file=sys.stderr)
        return 1

    if args.github_output is not None:
        _write_github_output(args.github_output, decision)
    if args.github_summary is not None:
        _write_github_summary(args.github_summary, decision, image=args.image)

    if args.emit_json:
        print(
            json.dumps(
                {
                    "validation_track": decision.validation_track,
                    "use_image_sglang": decision.use_image_sglang,
                    "product_health_eligible": decision.product_health_eligible,
                    "track_label": decision.track_label,
                    "reason": decision.reason,
                    "test_files": list(decision.test_files),
                    "doc_files": list(decision.doc_files),
                    "product_or_infra_files": list(decision.product_or_infra_files),
                },
                indent=2,
            )
        )
    else:
        print(
            f"validation_track={decision.validation_track} "
            f"use_image_sglang={'true' if decision.use_image_sglang else 'false'} "
            f"product_health_eligible={'true' if decision.product_health_eligible else 'false'} "
            f"({decision.track_label}): {decision.reason}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
