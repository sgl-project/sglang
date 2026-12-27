from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, List, Optional

import torch
from torch.distributed import ReduceOp, all_reduce, barrier

from sglang.srt.managers.io_struct import (
    MMInputsProcessError,
    tokenized_requests,
)
from sglang.srt.managers.mm_utils import (
    classify_shm_features,
    discard_shm_features,
    unwrap_shm_features,
)
from sglang.srt.managers.req_types import MultimodalInputs, MultimodalProcessorOutput
from sglang.srt.multimodal.mm_input_validation import resolve_mm_input_validator
from sglang.srt.runtime_context import get_parallel

if TYPE_CHECKING:
    from sglang.srt.configs.model_config import ModelConfig
    from sglang.srt.disaggregation.encoder.receiver import MMReceiverBase
    from sglang.srt.multimodal.mm_input_validation import MultimodalInputValidator

logger = logging.getLogger(__name__)


def _shm_consensus_groups(parallel) -> List:
    """CPU groups whose ranks open the same SHM segments, in collective order."""
    if parallel.attn_dp_enabled:
        groups = []
        if parallel.attn_tp_size > 1:
            groups.append(parallel.attn_tp_group.cpu_group)
        if parallel.attn_cp_size > 1:
            groups.append(parallel.attn_cp_group.cpu_group)
        return groups
    if parallel.tp_size > 1:
        return [parallel.tp_group.cpu_group]
    return []


@dataclass(kw_only=True, slots=True, frozen=True)
class MultimodalRequestProcessor:
    mm_receiver: Optional[MMReceiverBase] = None
    mm_input_validator: Optional[MultimodalInputValidator] = None

    @classmethod
    def from_config(
        cls,
        *,
        model_config: ModelConfig,
        mm_receiver: Optional[MMReceiverBase] = None,
    ) -> Optional[MultimodalRequestProcessor]:
        if not model_config.is_multimodal and mm_receiver is None:
            return None
        return cls(
            mm_receiver=mm_receiver,
            mm_input_validator=resolve_mm_input_validator(model_config),
        )

    @property
    def keeps_input_text(self) -> bool:
        return self.mm_receiver is not None

    def process_epd_requests(self, recv_reqs: List) -> List:
        if self.mm_receiver is None or get_parallel().pp_rank != 0:
            return recv_reqs
        return self.mm_receiver.process_waiting_requests(recv_reqs)

    def prepare_features(self, recv_reqs: List) -> None:
        if not recv_reqs:
            return

        tokenized_reqs = [
            sub_req
            for req in recv_reqs
            for sub_req in tokenized_requests(req)
            if isinstance(
                sub_req.mm_inputs, (MultimodalProcessorOutput, MultimodalInputs)
            )
        ]
        if not tokenized_reqs:
            return
        shm, has_oneshot = classify_shm_features(tokenized_reqs)
        if not shm and self.mm_input_validator is None:
            return

        # Validation reads broadcast metadata, so every rank reaches the same
        # verdict; only SHM opening can diverge and needs the rank consensus.
        groups = _shm_consensus_groups(get_parallel()) if shm else []

        # 1. wait until every rank has opened one-shot SHM segments before unlink;
        # cached SHM segments are sender-pinned and never unlinked by receivers
        if groups and has_oneshot:
            for group in groups:
                barrier(group=group)

        # 2. materialize independently so one bad VLM request does not stop the loop
        failed = torch.zeros(len(tokenized_reqs), dtype=torch.int32)
        for index, req in enumerate(tokenized_reqs):
            try:
                if shm:
                    unwrap_shm_features(req)
                if self.mm_input_validator is not None and isinstance(
                    req.mm_inputs, (MultimodalProcessorOutput, MultimodalInputs)
                ):
                    self.mm_input_validator(req.mm_inputs)
            except Exception:
                logger.exception(
                    "Failed to prepare multimodal features for rid=%s",
                    req.rid,
                )
                discard_shm_features(req)
                failed[index] = 1

        # 3. all ranks reject the same requests before entering model collectives
        for group in groups:
            all_reduce(failed, op=ReduceOp.MAX, group=group)

        error = MMInputsProcessError(
            "Failed to prepare multimodal features on a scheduler rank."
        )
        for index, req in enumerate(tokenized_reqs):
            if failed[index].item():
                discard_shm_features(req)
                if isinstance(
                    req.mm_inputs, (MultimodalProcessorOutput, MultimodalInputs)
                ):
                    for item in req.mm_inputs.mm_items:
                        item.release_transport_proxies()
                req.mm_inputs = error
