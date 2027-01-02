"""Dispatch table of the ``mxfp4_sparse_mla`` DeepSeek-V4.1 attention backend.

The table records the implementation of every MXFP4 kernel family by GPU
architecture and shape bucket. Implementations are chosen only by this source;
there are no launch flags or environment overrides.
"""

from __future__ import annotations

BACKEND_NAME = "mxfp4_sparse_mla"
DISPATCH_VERSION = "dsv41-mxfp4-dispatch-v4"

_TABLE = {
    "gfx950": {
        "target_store": {"all": "hip-jit:norm_rope_store+store"},
        "target_prefill": {"all": "hip:dsv41_mx_prefill"},
        "target_decode": {
            "compressed": "hip:dsv41_mx_decode(split)+combine",
            "swa_only": "hip:dsv41_mx_decode(split for 3+ tiles)+combine",
        },
        "draft_store_inject": {"all": "hip-jit:norm_rope_store"},
        "draft_attention": {"all": "hip:dsv41_mx_decode(split for 3+ tiles)"},
    },
}
FAMILIES = tuple(_TABLE["gfx950"])


def arch() -> str:
    import torch

    name = (
        torch.cuda.get_device_properties(0).gcnArchName
        if torch.cuda.is_available()
        else ""
    )
    return name.split(":", 1)[0]


def describe(arch_name: str | None = None) -> dict:
    """Startup / server_info report: table version and choice per family."""
    key = arch_name or arch()
    if key not in _TABLE:
        raise ValueError(f"{BACKEND_NAME} has no dispatch table for {key!r}")
    return {
        "backend": BACKEND_NAME,
        "dispatch_version": DISPATCH_VERSION,
        "arch": key,
        "families": _TABLE[key],
    }
