# SPDX-License-Identifier: Apache-2.0
"""multimodal_gen takes media code from srt only through shared_media.

The diffusion lanes run on a shared_media change (_pr-test-detect-changes.yml),
so an srt/multimodal or kernels/ops/mm module multimodal_gen reaches outside
that list could change with no diffusion test run.
"""

from sglang.test.ci.path_routing import (
    imported_modules,
    load_filters,
    matcher,
    module_paths,
    string_constants,
    under,
)

SHARED_PACKAGES = ("sglang.srt.multimodal", "sglang.kernels.ops.mm")


def _in_shared_packages(module: str) -> bool:
    return any(under(module, package) for package in SHARED_PACKAGES)


def _reached_media_modules() -> set:
    """srt media modules multimodal_gen imports, closed over their own imports
    within those packages; get_kernel("mm.*") reaches the mm kernel package."""
    frontier = set()
    for module in module_paths():
        if under(module, "sglang.multimodal_gen"):
            frontier |= {d for d in imported_modules(module) if _in_shared_packages(d)}
            if any(s.startswith("mm.") for s in string_constants(module)):
                frontier.add("sglang.kernels.ops.mm")
    reached = set()
    while frontier:
        module = frontier.pop()
        reached.add(module)
        frontier |= {
            d for d in imported_modules(module) if _in_shared_packages(d)
        } - reached
    return reached


def test_multimodal_gen_reaches_srt_media_only_through_shared_media():
    is_shared = matcher(load_filters()["shared_media"])
    paths = module_paths()
    outside = sorted(
        paths[m] for m in _reached_media_modules() if not is_shared(paths[m])
    )
    assert outside == [], (
        "multimodal_gen reaches these srt media modules outside shared_media in "
        ".github/workflows/_pr-test-detect-changes.yml; add them there and to the "
        f"multimodal_gen filter of pr-test-amd.yml: {outside}"
    )


def test_diffusion_filters_include_shared_media():
    filters = load_filters()
    for name in ("multimodal_gen", "multimodal_gen_server"):
        missing = [g for g in filters["shared_media"] if g not in filters[name]]
        assert missing == [], f"{name} lacks shared_media globs: {missing}"
