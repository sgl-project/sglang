# SPDX-License-Identifier: Apache-2.0
"""Keep diffusion's observability exclusions out of its import paths."""

from sglang.test.ci.path_routing import (
    imported_modules,
    load_filters,
    matcher,
    module_paths,
    under,
)


def test_diffusion_observability_routing():
    filters = load_filters()
    root = "python/sglang/srt/observability/"
    text = matcher(filters["main_package"])
    for lane in ("multimodal_gen", "multimodal_gen_server"):
        runs = matcher(filters[lane])
        for name in (
            "cpu_monitor.py",
            "mooncake_trace.py",
            "ray_wrappers.py",
            "request_dump.py",
            "request_metrics_exporter.py",
        ):
            assert text(root + name), name
            assert not runs(root + name), (lane, name)
        for name in (
            "trace.py",
            "request_logger.py",
            "req_time_stats.py",
            "new_module.py",
            "nested/request_dump.py",
        ):
            assert runs(root + name), (lane, name)


def test_diffusion_observability_imports_stay_covered():
    paths = module_paths()
    covered = matcher(load_filters()["diffusion_observability"])
    # Include Req because LLaDA Image constructs it during conditioning.
    sources = {"sglang.srt.managers.req"}
    sources.update(m for m in paths if under(m, "sglang.multimodal_gen"))
    sources.update(
        m
        for m in paths
        if under(m, "sglang.srt.observability") and covered(paths[m])
    )
    missing = {
        paths[dep]
        for module in sources
        for dep in imported_modules(module)
        if under(dep, "sglang.srt.observability") and not covered(paths[dep])
    }
    assert not missing, f"Remove these diffusion exclusions: {sorted(missing)}"
