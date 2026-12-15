import logging
from typing import Optional

import numpy as np
import pybase64
import torch

from sglang.srt.configs.model_config import ModelConfig, get_num_indexer_layers
from sglang.srt.runtime_context import (
    get_exec,
    get_resources,
    get_schedule,
    get_spec,
    is_scheduler_io_rank,
    max_prefill_buffer_tokens,
)
from sglang.srt.state_capturer.base import BaseTopkCapturer
from sglang.srt.state_capturer.indexer_topk_codec import (
    ZSTD,
    decode_indexer_topk,
    is_zstd_indexer_topk,
)

logger = logging.getLogger(__name__)


class IndexerTopkCapturer(BaseTopkCapturer):
    def __init__(
        self,
        num_tokens: int,
        num_indexer_layers: int,
        index_topk: int,
        max_running_requests: int,
        device: str,
    ):
        self.num_indexer_layers = num_indexer_layers
        self.index_topk = index_topk
        self.sort_rows = (
            getattr(get_exec().features, "indexer_topk_encoding", "base64_int32")
            == ZSTD
        )

        draft_tokens = get_spec().speculative_num_draft_tokens or 1
        chunked = get_schedule().chunked_prefill_size or 0
        max_batch_size = max(
            max_prefill_buffer_tokens(),
            chunked,
            max_running_requests * draft_tokens,
        )

        # Every attention-TP rank scores replicated indexers identically; only the
        # scheduler I/O rank sends outputs and needs device/host capture buffers.
        keeps_rows = is_scheduler_io_rank()
        super().__init__(
            num_tokens=num_tokens,
            max_batch_size=max_batch_size,
            num_layers=self.num_indexer_layers,
            topk_size=self.index_topk,
            device=device,
            name="indexer_topk",
            allocate_host_cache=keeps_rows,
            allocate_device_cache=keeps_rows,
        )

    def capture(self, layer_id: int, topk_indices: torch.Tensor):
        if self.device_cache is None:
            return
        super().capture(layer_id, topk_indices)

    def _canonicalize_rows(self, slice_gpu: torch.Tensor) -> torch.Tensor:
        if not self.sort_rows or slice_gpu.numel() == 0:
            return slice_gpu
        pad = torch.iinfo(torch.int32).max
        masked = slice_gpu.masked_fill(slice_gpu < 0, pad)
        ordered = torch.sort(masked, dim=-1).values
        return ordered.masked_fill_(ordered == pad, -1)


def get_global_indexer_capturer() -> Optional[IndexerTopkCapturer]:
    return get_resources().indexer_capturer


def set_global_indexer_capturer(capturer: Optional[IndexerTopkCapturer]):
    get_resources().indexer_capturer = capturer


def destroy_global_indexer_capturer():
    if (capturer := get_resources().indexer_capturer) is not None:
        capturer.destroy()
    get_resources().indexer_capturer = None


def maybe_capture_indexer_topk(
    layer_id: int, topk_indices: Optional[torch.Tensor]
) -> Optional[torch.Tensor]:
    """Capture topk for layer_id if a capturer is set; pass through unchanged."""
    if topk_indices is None:
        return None
    if (cap := get_global_indexer_capturer()) is not None:
        cap.capture(layer_id=layer_id, topk_indices=topk_indices)
    return topk_indices


def extract_indexer_topk_from_meta_info(data):
    indexer_topk_b64 = data["meta_info"].get("indexer_topk", None)
    if indexer_topk_b64 is None:
        return None
    if is_zstd_indexer_topk(indexer_topk_b64):
        return decode_indexer_topk(indexer_topk_b64).reshape(-1)
    return np.frombuffer(
        pybase64.b64decode(indexer_topk_b64.encode("utf-8")), dtype=np.int32
    )


def create_indexer_capturer(
    *,
    model_config: ModelConfig,
    num_tokens: int,
    max_running_requests: int,
    device: str,
) -> Optional[IndexerTopkCapturer]:
    enable = get_exec().features.enable_return_indexer_topk
    if enable and device != "cuda" and device != "npu":
        logger.warning(
            "indexer-topk capture is not wired for %s backend. Disabling capturer.",
            device,
        )
        return None

    hf_text_config = model_config.hf_text_config
    num_indexer_layers = get_num_indexer_layers(hf_text_config)
    index_topk = getattr(hf_text_config, "index_topk", 0)
    return _create_indexer_capturer_raw(
        enable=enable,
        num_indexer_layers=num_indexer_layers,
        index_topk=index_topk,
        num_tokens=num_tokens,
        max_running_requests=max_running_requests,
        device=device,
    )


def _create_indexer_capturer_raw(
    enable: bool,
    num_indexer_layers: int,
    index_topk: int,
    num_tokens: int,
    max_running_requests: int,
    device: str,
) -> Optional[IndexerTopkCapturer]:
    if not enable:
        return None
    if num_indexer_layers <= 0:
        logger.warning("No indexer layers found, IndexerTopkCapturer disabled")
        return None
    if index_topk <= 0:
        logger.warning(
            "Invalid index_topk=%s, IndexerTopkCapturer disabled", index_topk
        )
        return None
    return IndexerTopkCapturer(
        num_tokens=num_tokens,
        num_indexer_layers=num_indexer_layers,
        index_topk=index_topk,
        max_running_requests=max_running_requests,
        device=device,
    )
