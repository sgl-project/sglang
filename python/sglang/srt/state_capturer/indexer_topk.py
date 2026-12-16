import logging
from typing import List, Optional

import numpy as np
import pybase64
import torch

from sglang.srt.configs.model_config import (
    ModelConfig,
    get_num_indexer_layers,
    is_deepseek_dsa,
    kimi_indexer_layer_ids,
)
from sglang.srt.runtime_context import (
    get_exec,
    get_parallel,
    get_resources,
    get_schedule,
    is_scheduler_io_rank,
)
from sglang.srt.state_capturer.base import BaseTopkCapturer
from sglang.srt.utils import is_hip

logger = logging.getLogger(__name__)


class IndexerTopkCapturer(BaseTopkCapturer):
    def __init__(
        self,
        num_tokens: int,
        num_indexer_layers: int,
        index_topk: int,
        max_running_requests: int,
        device: str,
        layer_ids: Optional[List[int]] = None,
    ):
        self.num_indexer_layers = num_indexer_layers
        self.index_topk = index_topk
        # None: stream i is layer i; otherwise stream i is layer_ids[i].
        self._stream_of_layer = (
            None
            if layer_ids is None
            else {layer_id: i for i, layer_id in enumerate(layer_ids)}
        )

        # The output rank stores one local batch: its own under DP attention, the
        # whole one under plain attention TP, where the other ranks store nothing.
        max_batch_size = max(get_schedule().chunked_prefill_size, max_running_requests)

        super().__init__(
            num_tokens=num_tokens,
            max_batch_size=max_batch_size,
            num_layers=self.num_indexer_layers,
            topk_size=self.index_topk,
            device=device,
            name="indexer_topk",
            no_copy_to_cpu=get_schedule().launches_before_result,
            allocate_host_cache=is_scheduler_io_rank(),
            allocate_device_cache=is_scheduler_io_rank(),
        )

    def stream_of(self, layer_id: int) -> int:
        if self._stream_of_layer is None:
            return layer_id
        return self._stream_of_layer[layer_id]

    def capture(self, layer_id: int, topk_indices: torch.Tensor):
        if self.device_cache is not None:
            super().capture(
                layer_id=self.stream_of(layer_id), topk_indices=topk_indices
            )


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
    """Capture topk for layer_id if a capturer is set; pass through unchanged.

    Works in both expression context (`return maybe_capture_indexer_topk(...)`)
    and statement context (call for side-effect, ignore return).
    """
    if topk_indices is None:
        return None
    if (cap := get_global_indexer_capturer()) is not None:
        cap.capture(layer_id=layer_id, topk_indices=topk_indices)
    return topk_indices


def maybe_capture_shared_indexer_topk(
    layer_id: int, topk_indices: Optional[torch.Tensor]
) -> Optional[torch.Tensor]:
    """Capture for a layer that reuses the previous layer's top-k; pass through unchanged.

    topk_indices holds the indices attention reads, not sequence positions, so
    the layer's slot takes the previous layer's captured rows instead.
    """
    if topk_indices is not None:
        maybe_capture_previous_layer_topk(layer_id, num_rows=topk_indices.shape[0])
    return topk_indices


def maybe_capture_previous_layer_topk(layer_id: int, num_rows: int) -> None:
    """Capture the previous layer's rows of this forward as layer_id's own."""
    cap = get_global_indexer_capturer()
    if cap is not None and cap.device_cache is not None:
        previous_stream = cap.stream_of(layer_id) - 1
        previous = cap.device_cache.buffer[:num_rows, previous_stream, :]
        cap.capture(layer_id=layer_id, topk_indices=previous)


def extract_indexer_topk_from_meta_info(data):
    # Mirrors extract_routed_experts_from_meta_info: indices are returned as
    # base64-encoded int32 bytes. Caller reshapes to (seqlen-1, num_indexer_layers,
    # index_topk).
    indexer_topk_base64 = data["meta_info"].get("indexer_topk", None)
    indexer_topk = np.frombuffer(
        pybase64.b64decode(indexer_topk_base64.encode("utf-8")), dtype=np.int32
    )
    return indexer_topk


def create_indexer_capturer(
    *,
    model_config: ModelConfig,
    num_tokens: int,
    max_running_requests: int,
    device: str,
) -> Optional[IndexerTopkCapturer]:

    enable = get_exec().features.enable_return_indexer_topk
    # Producer wiring is CUDA/NPU-only; other backends
    # would create a capturer but never feed it.
    if enable and device != "cuda" and device != "npu":
        logger.warning(
            "indexer-topk capture is not wired for %s backend. Disabling capturer.",
            device,
        )
        return None

    hf_text_config = model_config.hf_text_config
    if enable:
        _check_attention_layout(hf_text_config, device)
    num_indexer_layers = get_num_indexer_layers(hf_text_config)
    index_topk = getattr(hf_text_config, "index_topk", 0)
    return _create_indexer_capturer_raw(
        enable=enable,
        num_indexer_layers=num_indexer_layers,
        index_topk=index_topk,
        num_tokens=num_tokens,
        max_running_requests=max_running_requests,
        device=device,
        layer_ids=kimi_indexer_layer_ids(hf_text_config),
    )


def _check_attention_layout(hf_text_config, device: str) -> None:
    """The output rank must see every row's top-k: DP attention gives it its own
    batch, plain CUDA attention TP on DSA the whole batch via rank 0's broadcast."""
    parallel = get_parallel()
    if parallel.attn_tp_size == 1:
        return
    broadcasts_rank0_topk = (
        device == "cuda"
        and not is_hip()
        and is_deepseek_dsa(hf_text_config)
        and not parallel.attn_dp_enabled
        and parallel.attn_dcp_size == 1
    )
    if not broadcasts_rank0_topk:
        raise ValueError(
            "--enable-return-indexer-topk with attention TP "
            f"(attn_tp_size={parallel.attn_tp_size}) is supported for DSA models on "
            "CUDA without DP attention or DCP only; otherwise use DP attention "
            "with attn_tp_size 1."
        )


def _create_indexer_capturer_raw(
    enable: bool,
    num_indexer_layers: int,
    index_topk: int,
    num_tokens: int,
    max_running_requests: int,
    device: str,
    layer_ids: Optional[List[int]] = None,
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
        layer_ids=layer_ids,
    )
