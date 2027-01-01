"""Platform predicates and the import-time fallback selector.

Several diffusion Triton kernels have no Triton on the live device (Ascend
NPU, Apple MPS, MUSA, CPU) and must resolve to a pure-``torch`` implementation.
That choice is made once at import time,
which used to mean a hand-rolled four-branch ``if`` block repeated in every
such module, each importing ``current_platform`` directly.

This module owns both halves of that:

- :func:`platform_key` — the one place the diffusion kernels ask what device
  they are on;
- :func:`select_impl` — the one place the Triton-vs-fallback choice is made.

Layering note: the authority on "what platform is this" is the
``multimodal_gen`` platform plugin registry, because it is the only one that
consults out-of-tree vendor plugins (NPU/MUSA).  ``kernels.spec.PlatformInfo``
cannot replace it until it grows MPS/MUSA members and plugin support (see the
``DeviceType`` TODO in ``kernels/spec.py``).  Until then the dependency is
deliberately confined to this single file and resolved lazily, so no other
kernel module imports upward.
"""

from __future__ import annotations

import functools
from typing import Callable, TypeVar

F = TypeVar("F", bound=Callable)


def platform_key() -> str:
    """Return the live device family: ``cuda``/``hip``/``npu``/``mps``/``musa``/``xpu``/``cpu``.

    Deliberately *not* memoized: :func:`select_impl` calls it at module import
    time, and latching that first answer would freeze the choice before the
    platform plugin has resolved. Use :func:`is_cuda` / :func:`is_hip` on hot
    paths -- they delegate straight to the platform's own cached predicates.
    """
    from sglang.multimodal_gen.runtime.platforms import current_platform

    for name in ("cuda", "hip", "npu", "mps", "musa", "xpu"):
        if getattr(current_platform, f"is_{name}")():
            return name
    return "cpu"


def is_cuda() -> bool:
    """Cheap enough for a per-call kernel guard.

    Delegates to ``current_platform.is_cuda``, which is ``lru_cache``d on the
    platform object -- the same call the pre-refactor guards made. Going
    through :func:`platform_key` instead would add an import plus a chain of
    ``getattr`` lookups to every fused-elementwise dispatch.
    """
    from sglang.multimodal_gen.runtime.platforms import current_platform

    return current_platform.is_cuda()


def is_hip() -> bool:
    """See :func:`is_cuda`; delegates to the platform's cached predicate."""
    from sglang.multimodal_gen.runtime.platforms import current_platform

    return current_platform.is_hip()


def is_xpu() -> bool:
    from sglang.multimodal_gen.runtime.platforms import current_platform

    return current_platform.is_xpu()


def cuda_device_capability(device=None) -> tuple[int, int] | None:
    """Return ``(major, minor)`` ONLY on NVIDIA CUDA devices; ``None`` on ROCm/CPU/etc.

    ROCm exposes GCN arch versions through ``torch.cuda.get_device_capability``
    (for example MI355X ``gfx950`` reports ``(9, 5)`` and RDNA4 ``gfx1250``
    reports ``(12, 5)``), which collide with NVIDIA Hopper (SM90) and Blackwell
    (SM100+/SM120) capability checks unless HIP is explicitly excluded.
    """
    import torch

    if (
        is_hip()
        or getattr(torch.version, "hip", None) is not None
        or not torch.cuda.is_available()
    ):
        return None
    if (
        device is not None
        and not isinstance(device, int)
        and torch.device(device).type != "cuda"
    ):
        return None
    major, minor = torch.cuda.get_device_capability(device)
    return (int(major), int(minor))


def is_cuda_sm(major: int, device=None) -> bool:
    """True iff ``device`` is an NVIDIA CUDA GPU with compute capability major == ``major``."""
    cap = cuda_device_capability(device)
    return cap is not None and cap[0] == major


def is_cuda_sm_at_least(major: int, device=None) -> bool:
    """True iff ``device`` is an NVIDIA CUDA GPU with compute capability major >= ``major``."""
    cap = cuda_device_capability(device)
    return cap is not None and cap[0] >= major


def is_cuda_cap(major: int, minor: int, device=None) -> bool:
    """True iff ``device`` is an NVIDIA CUDA GPU with exact capability ``(major, minor)``."""
    return cuda_device_capability(device) == (major, minor)


@functools.lru_cache(maxsize=None)
def _gcn_arch_base(index: int) -> str:
    import torch

    return torch.cuda.get_device_properties(index).gcnArchName.partition(":")[0]


def _gcn_arch(device) -> str:
    import torch

    if torch.version.hip is None or (device is not None and device.type != "cuda"):
        return ""
    if not torch.cuda.is_available():
        return ""
    index = None if device is None else device.index
    if index is None:
        index = torch.cuda.current_device()
    return _gcn_arch_base(index)


def is_gfx95_device(device) -> bool:
    return _gcn_arch(device).startswith("gfx95")


def is_gfx950_device(device=None) -> bool:
    return _gcn_arch(device) == "gfx950"


def lazy_fallback(kind: str, name: str) -> Callable:
    """Name a fallback without importing its module.

    ``select_impl`` is handed every candidate at once, so a plain import here
    would pull in *all* fallback modules on every platform.  The returned shim
    imports ``common.fallback_<kind>`` on its
    first call instead, which for the unselected candidates never happens.
    """

    def _call(*args, **kwargs):
        from importlib import import_module

        impl = getattr(
            import_module(f"sglang.kernels.ops.diffusion.common.fallback_{kind}"), name
        )
        return impl(*args, **kwargs)

    _call.__name__ = name
    _call.__qualname__ = f"{kind}_fallback.{name}"
    return _call


def select_impl(triton_impl: F, **fallbacks: F) -> F:
    """Pick ``triton_impl`` on CUDA/HIP, else the fallback for this platform.

    Callers pass the fallbacks they actually have, keyed by platform
    (``npu=``, ``mps=``, ``musa=``, ``cpu=``); an unlisted platform keeps the
    Triton implementation, which is what the pre-existing per-module ``if``
    chains did.  Keeping the whole decision in one call means a module's
    exported name is bound exactly once, so the fallback wiring stays greppable
    and can later be replaced wholesale by a ``BaseFusedOp`` dispatch without
    touching call sites.
    """
    return fallbacks.get(platform_key(), triton_impl)
