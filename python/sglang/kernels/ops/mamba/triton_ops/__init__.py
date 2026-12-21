from .ssu_dispatch import (
    initialize_mamba_selective_state_update_backend,
    selective_state_update,
)

_LAZY_EXPORTS = {
    "PAD_SLOT_ID": (".mamba_ssm", "PAD_SLOT_ID"),
    "mamba_chunk_scan_combined": (".ssd_combined", "mamba_chunk_scan_combined"),
}


def __getattr__(name: str):
    spec = _LAZY_EXPORTS.get(name)
    if spec is not None:
        import importlib

        rel_mod, attr_name = spec
        value = getattr(importlib.import_module(rel_mod, __name__), attr_name)
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "PAD_SLOT_ID",
    "selective_state_update",
    "mamba_chunk_scan_combined",
    "initialize_mamba_selective_state_update_backend",
]
