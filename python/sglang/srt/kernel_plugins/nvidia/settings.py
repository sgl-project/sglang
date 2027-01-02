# SPDX-License-Identifier: Apache-2.0
"""Launch settings for the NVIDIA megakernel provider."""

from importlib.metadata import entry_points

from sglang.srt.environ import envs
from sglang.srt.platforms import current_platform
from sglang.srt.plugins import GENERAL_PLUGINS_GROUP
from sglang.srt.runtime_context import get_context, get_exec

ENTRY_POINT = "nvidia_megakernel"
FLAG = "--enable-megakernel"
PLUGIN_URL = "https://github.com/sgl-project/sgl-nvidia-mega"


def plugin_reasons() -> list[str]:
    """Why the plugin that registers the specs will not load ([] when it will)."""
    if ENTRY_POINT not in {ep.name for ep in entry_points(group=GENERAL_PLUGINS_GROUP)}:
        return [
            f"the {ENTRY_POINT!r} plugin is not installed; install sgl-nvidia-mega "
            f"({PLUGIN_URL})"
        ]
    allowed = envs.SGLANG_PLUGINS.get()
    if allowed and ENTRY_POINT not in {x.strip() for x in allowed.split(",")}:
        return [f"SGLANG_PLUGINS={allowed!r} does not list the {ENTRY_POINT!r} plugin"]
    return []


def megakernel_enabled() -> bool:
    """Whether this server uses the in-tree megakernel path."""
    # the model loader also runs without a server's config (tools, unit tests)
    if not get_context().is_config_namespace_published("exec"):
        return False
    return get_exec().kernel.enable_megakernel and current_platform.is_cuda()


def load_binding(cfg):
    """Import only the enabled CUDA plugin, after excluding MSA launches."""
    reasons = plugin_reasons()
    if reasons:
        for flag in ("enable_amd_monokernel", "enable_xpu_monokernel"):
            if getattr(cfg, flag, False):
                reasons.append(
                    f"--{flag.replace('_', '-')} is also set; use one of the two"
                )
        raise ValueError(
            f"{FLAG} cannot run this setup:\n  - " + "\n  - ".join(reasons)
        )
    try:
        from sgl_nvidia_mega.binding import BINDING
    except ModuleNotFoundError as exc:
        if exc.name not in {"sgl_nvidia_mega", "sgl_nvidia_mega.binding"}:
            raise
        raise ValueError(
            f"{FLAG} requires an updated sgl-nvidia-mega with provider binding support"
        ) from exc
    # Early v6 providers relied on SGLang to reject unsupported launch options.
    if not getattr(BINDING, "validates_launch_options", False):
        raise ValueError(
            f"{FLAG} requires an updated sgl-nvidia-mega with provider-side "
            "launch validation"
        )
    return BINDING
