from sglang.srt.layers.attention.qsa.config import QSAProfile


def _supports_npu_qsa_cann_version() -> bool:
    """Check whether the active CANN SDK provides GBSA and LightningIndexerV2."""
    try:
        from sgl_kernel_npu.operators.utils.cann import detect_cann_version

        return detect_cann_version().startswith(("9.2.", "9.3."))
    except (ImportError, RuntimeError):
        return False


def supports_npu_qsa_block_path(profile: QSAProfile) -> bool:
    """Check whether the NPU QSA kernels support this block layout."""
    return (
        _supports_npu_qsa_cann_version()
        # LightningIndexerV2 takes 128-wide Q/K and 1 to 64 query heads.
        and profile.head_dim == 128
        and profile.n_heads <= 64
        # KV compression and the FIA mask both group four tokens per block.
        and profile.compress_ratio == 4
        # qsa_sort_count_groups takes exactly 512 block IDs per query.
        and profile.block_topk == 512
    )
