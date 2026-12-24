# SPDX-License-Identifier: Apache-2.0
"""multimodal_gen takes media code from srt only through shared_media.

The diffusion lanes run on a shared_media change (_pr-test-detect-changes.yml),
so a media module multimodal_gen reaches outside that list could change with no
diffusion test run. Shared media lives in sglang.media_input and
sglang.kernels.ops.mm; the srt modules below hold what has not moved yet.
"""

import functools
import sys

import pytest

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.ci.path_routing import (
    imported_modules,
    load_filters,
    matcher,
    module_paths,
    string_constants,
    under,
)

register_cpu_ci(est_time=35, suite="base-a-test-cpu")

SHARED_PACKAGES = ("sglang.media_input", "sglang.kernels.ops.mm")
UNMOVED_MEDIA = (
    "sglang.srt.multimodal",
    "sglang.srt.utils.nvjpeg_decoder",
    "sglang.srt.utils.video_decoder",
)
CONSUMERS = ("sglang.multimodal_gen", "sglang.srt.multimodal")


def _is_media(module: str) -> bool:
    return any(under(module, package) for package in SHARED_PACKAGES + UNMOVED_MEDIA)


@functools.lru_cache(maxsize=1)
def _reached_media_modules() -> frozenset:
    """Media modules multimodal_gen imports, closed over their own media imports
    and the packages whose __init__ those imports run; get_kernel("mm.*") reaches
    the mm kernel package."""
    paths = module_paths()
    frontier = set()
    for module in paths:
        if under(module, "sglang.multimodal_gen"):
            frontier |= {d for d in imported_modules(module) if _is_media(d)}
            if any(s.startswith("mm.") for s in string_constants(module)):
                frontier.add("sglang.kernels.ops.mm")
    reached = set()
    while frontier:
        module = frontier.pop()
        reached.add(module)
        parents = {module.rsplit(".", i)[0] for i in range(1, module.count("."))}
        deps = {d for d in imported_modules(module) if _is_media(d)}
        frontier |= {m for m in parents | deps if _is_media(m) and m in paths}
        frontier -= reached
    return frozenset(reached)


def test_multimodal_gen_reaches_media_only_through_shared_media():
    is_shared = matcher(load_filters()["shared_media"])
    paths = module_paths()
    outside = sorted(
        paths[m] for m in _reached_media_modules() if not is_shared(paths[m])
    )
    assert outside == [], (
        "multimodal_gen reaches these media modules outside shared_media in "
        ".github/workflows/_pr-test-detect-changes.yml; move them into "
        "python/sglang/media_input/, or list them there and in the multimodal_gen "
        f"filter of pr-test-amd.yml: {outside}"
    )


def test_shared_media_lists_no_unmoved_module_multimodal_gen_left():
    reached = {module_paths()[m] for m in _reached_media_modules()}
    stale = []
    for glob in load_filters()["shared_media"]:
        is_listed = matcher([glob])
        listed = [
            path
            for module, path in module_paths().items()
            if is_listed(path) and any(under(module, p) for p in UNMOVED_MEDIA)
        ]
        stale += [path for path in listed if path not in reached]
    assert stale == [], (
        "shared_media still lists srt media multimodal_gen no longer reaches; drop "
        f"them from both workflows so srt edits stop running diffusion: {stale}"
    )


def test_media_input_imports_neither_consumer():
    inverted = sorted(
        f"{module} -> {dep}"
        for module in module_paths()
        if under(module, "sglang.media_input")
        for dep in imported_modules(module)
        if any(under(dep, consumer) for consumer in CONSUMERS)
    )
    assert inverted == [], (
        "sglang.media_input is shared by srt and multimodal_gen and must not "
        f"import either side's media code: {inverted}"
    )


def test_diffusion_filters_include_shared_media():
    filters = load_filters()
    for name in ("multimodal_gen", "multimodal_gen_server"):
        missing = [g for g in filters["shared_media"] if g not in filters[name]]
        assert missing == [], f"{name} lacks shared_media globs: {missing}"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
