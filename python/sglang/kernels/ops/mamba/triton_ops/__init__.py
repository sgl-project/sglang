from .ssu_dispatch import (
    initialize_mamba_selective_state_update_backend,
    selective_state_update,
)

_LAZY_EXPORTS = {
    "PAD_SLOT_ID": (".mamba_ssm", "PAD_SLOT_ID"),
    "mamba_chunk_scan_combined": (".ssd_combined", "mamba_chunk_scan_combined"),
}


from sglang._lazy_import import lazy_exports

__getattr__ = lazy_exports(__name__, _LAZY_EXPORTS, globals())

__all__ = [
    "PAD_SLOT_ID",
    "selective_state_update",
    "mamba_chunk_scan_combined",
    "initialize_mamba_selective_state_update_backend",
]
