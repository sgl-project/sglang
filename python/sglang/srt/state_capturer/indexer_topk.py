import logging
from typing import Optional

import numpy as np
import pybase64
import torch

from sglang.srt.configs.model_config import (
    ModelConfig,
    get_dsa_index_kpool,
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
from sglang.srt.utils.device import is_hip

logger = logging.getLogger(__name__)


class IndexerTopkCapturer(BaseTopkCapturer):
    def __init__(
        self,
        num_tokens: int,
        num_indexer_layers: int,
        index_topk: int,
        max_running_requests: int,
        device: str,
        layer_ids: Optional[list[int]] = None,
        supports_tp_broadcast: bool = True,
    ):
        self.num_indexer_layers = num_indexer_layers
        self.index_topk = index_topk
        # None: stream i is layer i; otherwise stream i is layer_ids[i].
        self._stream_of_layer = (
            None
            if layer_ids is None
            else {layer: i for i, layer in enumerate(layer_ids)}
        )

        # Plain TP attention runs the replicated indexer over the whole batch on every
        # rank and broadcasts rank 0's top-k; attention TP inside DP attention and
        # attention CP (interleaved token rows across ranks) would need gathers that
        # are not implemented.
        parallel = get_parallel()
        assert parallel.attn_cp_size == 1 and (
            parallel.attn_tp_size == 1
            or (
                supports_tp_broadcast
                and device == "cuda"
                and not is_hip()
                and not parallel.attn_dp_enabled
                and parallel.attn_dcp_size == 1
            )
        ), (
            "IndexerTopkCapturer supports attn_cp_size 1 with DP attention (attn_tp_size 1) "
            "or plain CUDA TP attention on DSA models with rank-0 top-k broadcast"
        )

        # The output rank stores one local batch. Other ranks still participate in the top-k broadcast.
        chunked_prefill_size = get_schedule().chunked_prefill_size
        if chunked_prefill_size <= 0:
            raise ValueError(
                "IndexerTopkCapturer requires chunked prefill (chunked_prefill_size > 0) "
                "to bound the device capture buffer."
            )
        max_batch_size = max(chunked_prefill_size, max_running_requests)

        super().__init__(
            num_tokens=num_tokens,
            max_batch_size=max_batch_size,
            num_layers=self.num_indexer_layers,
            topk_size=self.index_topk,
            device=device,
            name="indexer_topk",
            # Every attention-TP rank attends rank 0's broadcast top-k; only rank 0's rows
            # reach the client.
            allocate_host_cache=is_scheduler_io_rank(),
            allocate_device_cache=is_scheduler_io_rank(),
        )

    def capture(self, layer_id: int, topk_indices: torch.Tensor):
        if self.device_cache is None:
            return
        stream = (
            layer_id
            if self._stream_of_layer is None
            else self._stream_of_layer[layer_id]
        )
        super().capture(layer_id=stream, topk_indices=topk_indices)

    def mirror_previous_layer(self, layer_id: int, num_tokens: int) -> None:
        """Mirror the previous stream's captured rows into layer_id's slot (skip_topk reuse)."""
        if self.device_cache is None or layer_id <= 0 or num_tokens <= 0:
            return
        if self._stream_of_layer is None:
            src_stream, dst_stream = layer_id - 1, layer_id
        else:
            dst_stream = self._stream_of_layer[layer_id]
            if dst_stream <= 0:
                return
            src_stream = dst_stream - 1
        self.device_cache.buffer[:num_tokens, dst_stream, :] = self.device_cache.buffer[
            :num_tokens, src_stream, :
        ]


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
    if enable and get_dsa_index_kpool(hf_text_config) > 1:
        raise ValueError(
            "enable_return_indexer_topk is not supported with DSA IndexerKPool (index_kpool > 1)."
        )
    num_indexer_layers = get_num_indexer_layers(hf_text_config)
    layer_ids = kimi_indexer_layer_ids(hf_text_config)
    supports_tp_broadcast = layer_ids is not None or is_deepseek_dsa(hf_text_config)
    index_topk = getattr(hf_text_config, "index_topk", 0)
    return _create_indexer_capturer_raw(
        enable=enable,
        num_indexer_layers=num_indexer_layers,
        index_topk=index_topk,
        num_tokens=num_tokens,
        max_running_requests=max_running_requests,
        device=device,
        layer_ids=layer_ids,
        supports_tp_broadcast=supports_tp_broadcast,
    )


def _create_indexer_capturer_raw(
    enable: bool,
    num_indexer_layers: int,
    index_topk: int,
    num_tokens: int,
    max_running_requests: int,
    device: str,
    layer_ids: Optional[list[int]] = None,
    supports_tp_broadcast: bool = True,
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
        supports_tp_broadcast=supports_tp_broadcast,
    )
