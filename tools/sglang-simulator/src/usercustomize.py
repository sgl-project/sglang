"""Early CPU-simulation compatibility for spawned SGLang workers."""

import os


def _is_cpu_engine_enabled() -> bool:
    if os.environ.get("SGLANG_USE_CPU_ENGINE") == "1":
        return True
    if os.environ.get("SGLANG_PLATFORM"):
        return False
    from importlib.metadata import PackageNotFoundError, distribution

    try:
        # Must match [project].name in python/pyproject_cpu.toml.
        distribution("sglang-cpu")
    except PackageNotFoundError:
        return False
    return True


if os.environ.get("SGLANG_SIMULATOR_BOOTSTRAP") == "1" and _is_cpu_engine_enabled():
    import torch

    # Some model-specific import-time checks probe the target GPU even though
    # SGLang Simulator never executes a real model forward. Spawned workers reach those
    # imports before the simulator target wrapper can run. CPU simulation is
    # explicit, so physical GPU visibility must not affect this shim.
    torch.cuda.get_device_capability = lambda *_args, **_kwargs: (10, 0)
