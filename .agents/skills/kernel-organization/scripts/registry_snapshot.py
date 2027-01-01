"""Print comparable kernel metadata and selector outcomes from a checkout root."""

import json
from importlib import reload
from pathlib import Path
from unittest.mock import patch

from sglang.kernels import ops, registry, selector
from sglang.kernels.spec import DeviceType, KernelBackend, PlatformInfo


def emit(*fields):
    print(json.dumps(fields, sort_keys=True))


def exports():
    groups = {}
    for name in ops.__all__:
        namespace = vars(getattr(ops, name))
        groups[name] = (namespace.get("__all__"), namespace.get("_EXPORTS"))
    return groups


def select(op, backend=None):
    try:
        selected = selector.select_kernel(op, backend)
    except (KeyError, ValueError) as exc:
        return type(exc).__name__, str(exc)
    return selected.backend.value, selected.target


def main():
    expected = Path("python/sglang/kernels/ops/__init__.py").resolve()
    if Path(ops.__file__).resolve() != expected:
        raise RuntimeError(f"Expected {expected}, imported {ops.__file__}")

    groups = exports()
    specs = registry.all_specs()
    for name in reversed(ops.__all__):
        reload(getattr(ops, name))
    if specs != registry.all_specs() or groups != exports():
        raise RuntimeError("Reloading operator groups changed the inventory")

    for name, group in groups.items():
        emit("exports", name, group)
    for item in specs:
        emit(
            "spec",
            item.op,
            item.backend.value,
            item.target,
            sorted(map(repr, item.capabilities)),
        )

    names = [*registry.ops(), "missing.op"]
    for op in names:
        for backend in KernelBackend:
            emit("explicit", op, backend.value, select(op, backend))

    platforms = [PlatformInfo(device.value) for device in DeviceType]
    platforms.extend(
        PlatformInfo("cuda", major, minor)
        for major in range(8, 14)
        for minor in range(10)
    )
    for platform in platforms:
        device = (
            platform.device_type,
            platform.cuda_arch_major,
            platform.cuda_arch_minor,
        )
        with patch.object(selector, "_platform", return_value=platform):
            for op in names:
                eligible = [
                    s.backend.value
                    for s in registry.get(op)
                    if s.is_available(platform)
                ]
                emit("auto", device, op, eligible, select(op))


if __name__ == "__main__":
    main()
