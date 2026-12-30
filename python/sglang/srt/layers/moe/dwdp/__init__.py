"""DWDP (Distributed Weight Data Parallelism): MoE prefill with tokens kept on-rank and peer expert weights prefetched into a composite VMM address space."""

from sglang.srt.runtime_context import (
    get_global_dwdp_manager,
    set_global_dwdp_manager,
)

__all__ = [
    "DwdpManager",
    "get_global_dwdp_manager",
    "set_global_dwdp_manager",
]


def __getattr__(name: str):
    if name == "DwdpManager":
        from sglang.srt.platforms import current_platform

        return current_platform.get_dwdp_manager_cls()
    raise AttributeError(name)
