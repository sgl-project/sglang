from __future__ import annotations

import logging
from dataclasses import dataclass
from http import HTTPStatus
from typing import TYPE_CHECKING, Any, List, Optional

import torch
from torch.distributed import ReduceOp, all_reduce, barrier

from sglang.srt.disaggregation.utils import prepare_abort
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
from sglang.srt.runtime_context import get_disagg, get_parallel

if TYPE_CHECKING:
    from sglang.srt.managers.scheduler_components.request_retirer import (
        RequestRetirer,
    )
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
class MultimodalRequestIngress:
    """Multimodal request preparation on scheduler ranks: EPD disaggregation
    handoff, shared-memory feature materialization, VLM metadata validation,
    and cross-rank failure consensus."""

    is_multimodal: bool = False
    mm_receiver: Any = None
    request_retirer: Optional[RequestRetirer] = None
    mm_input_validator: Optional[MultimodalInputValidator] = None

    def process_epd_requests(self, recv_reqs: List) -> List:
        # Process MM requests under EPD-disaggregation mode
        if get_parallel().pp_rank != 0:
            return recv_reqs
        disagg = get_disagg()
        if not disagg.language_only or disagg.encoder_transfer_backend not in (
            "zmq_to_scheduler",
            "mooncake",
        ):
            return recv_reqs
        recv_reqs, abort_reqs = self.mm_receiver.process_waiting_requests(recv_reqs)
        for req, error_msg, error_code in abort_reqs:
            if error_code is None:
                status_code = HTTPStatus.INTERNAL_SERVER_ERROR
            elif isinstance(error_code, HTTPStatus):
                status_code = error_code
            else:
                status_code = HTTPStatus(int(error_code))
            prepare_abort(req, error_msg, status_code=status_code)
            self.request_retirer.retire_unadmitted(req)
        return recv_reqs

    def finalize_shm_features(self, recv_reqs: Optional[List]) -> None:
        """Prepare features and reject malformed inputs before model collectives."""
        if not recv_reqs or not self.is_multimodal:
            return

        tokenized_reqs = [
            sub_req for req in recv_reqs for sub_req in tokenized_requests(req)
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
