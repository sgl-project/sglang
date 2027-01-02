from typing import Any, Optional

import msgspec


class MultimodalProcessorConfig(msgspec.Struct, frozen=True, kw_only=True):
    """Settings a multimodal processor reads once while it initializes."""

    image_processor_backend: str = "auto"
    mm_process_config: dict[str, Any] = {}
    mm_processor_worker_num: int = 0
    mm_io_worker_num: int = 0
    mm_decode_slots: int = 0
    allowed_media_domains: list[str] = []
    media_url_max_file_size_mb: int = 64
    media_url_timeout: Optional[float] = None
    allow_local_media_files: bool = True
    allow_private_media_hosts: bool = False
    allowed_local_media_paths: Optional[list[str]] = None
    # Keep preprocessed features on the GPU; serving sets it for GPU transports.
    keep_mm_features_on_device: bool = False
    # Run preprocessing synchronously on the caller's thread instead of using
    # MultimodalProcessorExecutor (e.g. when skip_mm_pool=True).
    run_mm_processor_inline: bool = False
