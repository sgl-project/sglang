"""
SGLang Platform Discovery and Lazy Initialization.

Provides `current_platform` as a module-level lazy singleton. On first access,
it discovers platform plugins via entry_points and instantiates the appropriate
SRTPlatform subclass.

Usage:
    from sglang.srt.platforms import current_platform
    print(current_platform.device_name)
"""

import logging
import pkgutil
from importlib.metadata import PackageNotFoundError, distribution, entry_points

import torch

from sglang.srt.environ import envs
from sglang.srt.platforms.cpu import CpuSRTPlatform
from sglang.srt.platforms.cuda import CudaSRTPlatform
from sglang.srt.platforms.device_mixin import CpuArchEnum
from sglang.srt.platforms.interface import SRTPlatform
from sglang.srt.platforms.mlu import MluSRTPlatform
from sglang.srt.platforms.mps import MpsSRTPlatform
from sglang.srt.platforms.musa import MusaSRTPlatform
from sglang.srt.platforms.npu import NPUSRTPlatform
from sglang.srt.platforms.rocm import RocmSRTPlatform
from sglang.srt.platforms.sail import SailSRTPlatform, is_sail_available
from sglang.srt.platforms.xpu import XpuSRTPlatform
from sglang.srt.plugins import PLATFORM_PLUGINS_GROUP, load_plugins_by_group

logger = logging.getLogger(__name__)

_current_platform: SRTPlatform | None = None


def _is_cuda_available() -> bool:
    return bool(torch.cuda.is_available() and torch.version.hip is None)


def _is_rocm_available() -> bool:
    return bool(torch.cuda.is_available() and torch.version.hip is not None)


def _is_cpu_available() -> bool:
    if (
        CpuSRTPlatform.get_cpu_architecture()
        not in (
            CpuArchEnum.X86,
            CpuArchEnum.ARM,
        )
        or not torch.cpu.is_available()
    ):
        return False
    if envs.SGLANG_USE_CPU_ENGINE.get() == "1":
        logger.info("Using CPU SRTPlatform defaults (SGLANG_USE_CPU_ENGINE=1).")
        return True
    try:
        # Must match [project].name in python/pyproject_cpu.toml.
        cpu_dist = distribution("sglang-cpu")
    except PackageNotFoundError:
        return False
    logger.info("Using CPU SRTPlatform defaults (sglang-cpu==%s).", cpu_dist.version)
    return True


def _is_npu_available() -> bool:
    return hasattr(torch, "npu") and torch.npu.is_available()


def _is_xpu_available() -> bool:
    return torch.xpu.is_available()


def _is_musa_available() -> bool:
    if not hasattr(torch.version, "musa") or torch.version.musa is None:
        return False
    try:
        import torchada  # noqa: F401
    except ImportError:
        return False
    return True


def _is_mps_available() -> bool:
    return bool(getattr(torch, "mps", None) is not None and torch.mps.is_available())


def _is_mlu_available() -> bool:
    return hasattr(torch, "mlu") and torch.mlu.is_available()


def _resolve_platform() -> SRTPlatform:
    """
    Discover and instantiate the active platform.

    Discovery flow:
    1. Branch on SGLANG_PLATFORM:

       SGLANG_PLATFORM set (front-loading filter):
         - Enumerate entry_points without importing any plugin modules
         - Only ep.load() + activate() the named plugin
         - Other plugins are never imported (avoids pulling their dependencies)
         - Plugin name not found → RuntimeError
         - activate() returns None → RuntimeError (hardware unavailable)

       SGLANG_PLATFORM unset (auto-discover):
         - Import and activate all discovered plugins
         - 0 activated + supported CPU + (sglang-cpu installed or SGLANG_USE_CPU_ENGINE=1)
           → fallback CpuSRTPlatform (checked before CUDA/ROCm)
         - 0 activated + SAIL available → fallback SailSRTPlatform
           (checked before CUDA; SAIL also reports torch.cuda.is_available())
         - 0 activated + CUDA available → fallback CudaSRTPlatform
         - 0 activated + NPU available  → fallback NPUSRTPlatform
         - 0 activated + ROCm available → fallback RocmSRTPlatform
         - 0 activated + XPU available  → fallback XpuSRTPlatform
         - 0 activated + MUSA available → fallback MusaSRTPlatform
         - 0 activated + MPS available  → fallback MpsSRTPlatform
         - 0 activated + MLU available  → fallback MluSRTPlatform
         - 0 activated + none of the above → fallback base SRTPlatform
         - 1 activated → use it
         - N activated → RuntimeError (must set SGLANG_PLATFORM)

       SGLANG_PLATFORM matches against entry_point names.
    """
    selected = envs.SGLANG_PLATFORM.get()

    if selected:
        # Front-loading filter: only import and activate the specified plugin.
        # Other plugins' modules are never loaded — avoids pulling their deps.
        discovered = entry_points(group=PLATFORM_PLUGINS_GROUP)
        ep_map = {ep.name: ep for ep in discovered}

        if selected not in ep_map:
            available = ", ".join(f"'{n}'" for n in ep_map) if ep_map else "none"
            raise RuntimeError(
                f"SGLANG_PLATFORM={selected!r} not found in discovered platform plugins "
                f"(available: {available}). Install the plugin with 'pip install -e' "
                f"to register its entry_points."
            )

        try:
            plugin_fn = ep_map[selected].load()
            result = plugin_fn()
        except Exception:
            logger.exception("Failed to activate platform plugin: %s", selected)
            raise

        if result is None:
            raise RuntimeError(
                f"Platform plugin {selected!r} is installed but activate() returned None "
                f"(hardware not available on this machine?)."
            )
        logger.info("OOT platform plugin activated: %s -> %s", selected, result)
        return _load_platform_class(result)()

    # Auto-discover: import and activate all plugins, expect exactly one
    all_plugins = load_plugins_by_group(PLATFORM_PLUGINS_GROUP)

    activated: dict[str, str] = {}
    for name, (plugin_fn, _dist) in all_plugins.items():
        try:
            result = plugin_fn()
            if result is not None:
                activated[name] = result
                logger.info("OOT platform plugin activated: %s -> %s", name, result)
        except Exception:
            logger.exception("Failed to activate platform plugin: %s", name)

    if len(activated) == 0:
        if _is_cpu_available():
            return CpuSRTPlatform()
        if is_sail_available():
            logger.debug(
                "No platform plugin detected. Using SAIL SRTPlatform defaults."
            )
            return SailSRTPlatform()
        if _is_cuda_available():
            logger.debug(
                "No platform plugin detected. Using CUDA SRTPlatform defaults."
            )
            return CudaSRTPlatform()
        if _is_npu_available():
            logger.debug("No platform plugin detected. Using NPU SRTPlatform defaults.")
            return NPUSRTPlatform()
        if _is_rocm_available():
            logger.debug(
                "No platform plugin detected. Using ROCm SRTPlatform defaults."
            )
            return RocmSRTPlatform()
        if _is_xpu_available():
            logger.debug("No platform plugin detected. Using XPU SRTPlatform defaults.")
            return XpuSRTPlatform()
        if _is_musa_available():
            logger.debug(
                "No platform plugin detected. Using MUSA SRTPlatform defaults."
            )
            return MusaSRTPlatform()
        if _is_mps_available():
            logger.debug("No platform plugin detected. Using MPS SRTPlatform defaults.")
            return MpsSRTPlatform()
        if _is_mlu_available():
            logger.debug("No platform plugin detected. Using MLU SRTPlatform defaults.")
            return MluSRTPlatform()
        logger.debug("No platform detected. Using base SRTPlatform.")
        return SRTPlatform()

    if len(activated) == 1:
        name, qualname = next(iter(activated.items()))
        return _load_platform_class(qualname)()

    # Multiple activated without SGLANG_PLATFORM
    names_str = ", ".join(f"'{n}'" for n in activated)
    raise RuntimeError(
        f"Multiple platform plugins activated: {names_str}. "
        f"Set SGLANG_PLATFORM to select one."
    )


def _load_platform_class(qualname: str) -> type:
    """Load an SRTPlatform subclass from its fully-qualified class name."""
    cls = pkgutil.resolve_name(qualname)
    if not isinstance(cls, type) or not issubclass(cls, SRTPlatform):
        raise TypeError(
            f"Expected an SRTPlatform subclass, got {type(cls)}: {qualname}"
        )
    return cls


current_platform: SRTPlatform


def __getattr__(name: str):
    """Lazy initialization of current_platform on first access."""
    if name == "current_platform":
        global _current_platform
        if _current_platform is None:
            _current_platform = _resolve_platform()
        return _current_platform
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
