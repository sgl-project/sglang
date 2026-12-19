# SPDX-License-Identifier: Apache-2.0
"""An edit to an srt model or attention layer multimodal_gen runs on runs the
diffusion lanes.

multimodal_gen builds text and vision encoders from srt models, so those files
are listed in diffusion_srt_models of _pr-test-detect-changes.yml. The checks
below keep that list equal to what multimodal_gen imports. The other srt layers
these models use are not listed: they reach most srt models, and listing them
would run diffusion on most srt layer changes.
"""

import sys

import pytest

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.ci.path_routing import (
    expand_braces,
    imported_modules,
    load_filters,
    matcher,
    module_paths,
    under,
)

register_cpu_ci(est_time=25, suite="base-a-test-cpu")

ROUTED_PACKAGES = ("sglang.srt.models", "sglang.srt.layers.attention")


def _is_routed(module: str) -> bool:
    return any(under(module, package) for package in ROUTED_PACKAGES)


def _reached_srt_modules() -> set:
    """Routed srt modules multimodal_gen imports, closed over their own routed
    imports and the packages whose __init__ those imports run."""
    paths = module_paths()
    frontier = set()
    for module in paths:
        if under(module, "sglang.multimodal_gen"):
            frontier |= {d for d in imported_modules(module) if _is_routed(d)}
    reached = set()
    while frontier:
        module = frontier.pop()
        reached.add(module)
        parents = {module.rsplit(".", i)[0] for i in range(1, module.count("."))}
        deps = {d for d in imported_modules(module) if _is_routed(d)}
        frontier |= {m for m in parents | deps if _is_routed(m) and m in paths}
        frontier -= reached
    return reached


def test_srt_modules_multimodal_gen_reaches_are_listed():
    is_listed = matcher(load_filters()["diffusion_srt_models"])
    paths = module_paths()
    unlisted = sorted(
        paths[m] for m in _reached_srt_modules() if not is_listed(paths[m])
    )
    assert unlisted == [], (
        "multimodal_gen imports these srt modules, so add them to "
        "diffusion_srt_models in .github/workflows/_pr-test-detect-changes.yml: "
        f"{unlisted}"
    )


def test_diffusion_srt_models_lists_only_reached_modules():
    reached = {module_paths()[m] for m in _reached_srt_modules()}
    stale = []
    for glob in load_filters()["diffusion_srt_models"]:
        for alternative in expand_braces(glob):
            is_listed = matcher([alternative])
            listed = [p for p in module_paths().values() if is_listed(p)]
            if not listed or any(p not in reached for p in listed):
                stale.append(alternative)
    assert stale == [], (
        "diffusion_srt_models lists srt files multimodal_gen no longer imports; "
        f"drop them so their edits stop running diffusion: {stale}"
    )


def test_diffusion_filters_include_diffusion_srt_models():
    filters = load_filters()
    for name in ("multimodal_gen", "multimodal_gen_gpu", "multimodal_gen_server"):
        missing = [g for g in filters["diffusion_srt_models"] if g not in filters[name]]
        assert missing == [], f"{name} lacks diffusion_srt_models globs: {missing}"


def test_metrics_smoke_excludes_direct_diffusion_imports():
    # the smoke covers indirect SRT dependencies of LLaDA, not shared server code
    filters = load_filters()
    smoke = matcher(filters["diffusion_metrics"])
    paths = module_paths()
    directly_used = {
        paths[dep]
        for module in paths
        if under(module, "sglang.multimodal_gen")
        for dep in imported_modules(module)
        if under(dep, "sglang.srt.observability")
    }
    smoke_paths = {p for p in paths.values() if smoke(p)}
    assert "python/sglang/srt/observability/metrics_collector.py" in smoke_paths
    assert not directly_used & smoke_paths
    for name in ("multimodal_gen_gpu", "multimodal_gen_server"):
        routed = matcher(filters[name])
        assert all(routed(path) for path in directly_used | smoke_paths)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
