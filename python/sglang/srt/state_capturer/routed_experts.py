from typing import Any, Optional

import numpy as np
import pybase64
import torch
import torch.nn.functional as F

from sglang.srt.configs.model_config import ModelConfig
from sglang.srt.layers.cp.zigzag import get_zigzag_extend_metadata
from sglang.srt.layers.dp_attention import (
    attn_tp_all_gather_into_tensor,
    dp_slot_in,
    get_dp_global_num_tokens,
    get_dp_local_slice_cpu,
    is_dp_attention_enabled,
)
from sglang.srt.layers.moe import (
    get_moe_a2a_backend,
    is_moe_input_scattered_across_dp_ranks,
)
from sglang.srt.layers.moe.utils import current_shared_experts
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_context import (
    get_forward_context,
    has_forward_context,
)
from sglang.srt.runtime_context import (
    get_exec,
    get_forward,
    get_parallel,
    get_resources,
    get_schedule,
    is_scheduler_io_rank,
)
from sglang.srt.state_capturer.base import BaseTopkCapturer, TopkCaptureOutput
from sglang.srt.utils.common import ceil_align
from sglang.srt.utils.device import async_d2h, is_npu

_is_npu = is_npu()

# Key of the routed-expert rows in the tensor dicts pipeline stages exchange.
PP_ROUTED_EXPERTS_KEY = "routed_experts"


def _is_scattered_a2a_backend() -> bool:
    """Return whether routed tokens are scattered across attention-TP ranks."""
    # Every A2A backend routes on DP-local rows, as in
    # is_moe_input_scattered_across_dp_ranks.
    return not get_moe_a2a_backend().is_none()


def _zigzag_strategy(batch):
    meta = get_zigzag_extend_metadata(batch)
    if meta is not None and get_parallel().attn_tp_size == 1:
        return getattr(meta, "npu_zigzag_cp", None)
    return None


class RoutedExpertsCapturer(BaseTopkCapturer):
    """Capturer for routed experts with host buffer.

    Routed experts share a global device buffer across DP ranks (indexed by
    dp_rank), so `_get_local_slice` overrides the default to apply DP-rank-aware
    slicing. The device cache also holds extra columns for any fused shared
    experts; the host cache and user-facing return drop them via the
    [:topk_size] truncation.

    Only the rank that sends outputs keeps a host cache. Under pipeline
    parallelism each stage appends its layers' rows to the relayed ones; the
    first stage stores the full rows once the last stage sends them back.
    """

    @staticmethod
    def create(
        *,
        model_config: ModelConfig,
        num_tokens: int,
        max_running_requests: int,
        stage_start_layer: int,
        stage_end_layer: int,
        device: str,
        max_decode_tokens: int = 0,
    ) -> Optional["RoutedExpertsCapturer"]:
        if not get_exec().features.enable_return_routed_experts:
            return None
        # Created inside the served model's scope: its own layout.
        num_shared_columns = current_shared_experts().num_captured_shared_columns
        return RoutedExpertsCapturer(
            model_config,
            num_tokens=num_tokens,
            max_running_requests=max_running_requests,
            num_shared_columns=num_shared_columns,
            stage_start_layer=stage_start_layer,
            stage_end_layer=stage_end_layer,
            device=device,
            max_decode_tokens=max_decode_tokens,
        )

    def __init__(
        self,
        model_config: ModelConfig,
        num_tokens: int,
        max_running_requests: int,
        num_shared_columns: int,
        stage_start_layer: int,
        stage_end_layer: int,
        device: str,
        max_decode_tokens: int = 0,
    ):
        # Shared-expert columns of a captured row, after the routed ones.
        self.num_shared_columns = num_shared_columns
        # Global ids [start, end) of this pipeline stage's layers; the whole
        # model without PP.
        self.stage_start_layer = stage_start_layer
        self.stage_end_layer = stage_end_layer
        self.is_pipelined = get_parallel().pp_size > 1
        topk_size = model_config.hf_text_config.num_experts_per_tok
        num_layers = model_config.hf_text_config.num_hidden_layers

        # Scale by num_dp_ranks so the buffer covers the full DP-concatenated batch.
        # _get_local_slice indexes into [attention_dp_rank * cuda_graph_batch, ...)
        # and otherwise overflows on dp_rank > 0 when max_running_requests >
        # chunked_prefill_size.
        schedule = get_schedule()
        chunked_prefill_size = schedule.chunked_prefill_size
        if chunked_prefill_size is not None and chunked_prefill_size > 0:
            max_prefill_tokens = chunked_prefill_size
        else:
            # Chunked prefill disabled (<= 0): an unchunked batch can reach
            # max_prefill_tokens or a single full-context prompt up to num_tokens.
            configured_max = getattr(schedule, "max_prefill_tokens", None) or 0
            context_len = getattr(model_config, "context_len", None) or 0
            if configured_max or context_len:
                max_prefill_tokens = min(max(configured_max, context_len), num_tokens)
            else:
                max_prefill_tokens = num_tokens
        max_per_dp_tokens = max(
            max_prefill_tokens,
            max_running_requests,
            max_decode_tokens,
        )
        if is_dp_attention_enabled() or _is_scattered_a2a_backend():
            max_per_dp_tokens = ceil_align(
                max_per_dp_tokens, get_parallel().attn_tp_size
            )
        max_batch_size = max_per_dp_tokens * get_parallel().num_dp_ranks

        super().__init__(
            num_tokens=num_tokens,
            max_batch_size=max_batch_size,
            num_layers=num_layers,
            topk_size=topk_size,
            device=device,
            name="routed_experts",
            # Under PP the rows ride to the next stage instead of the host cache.
            no_copy_to_cpu=get_schedule().launches_before_result or self.is_pipelined,
            device_topk_size=topk_size + num_shared_columns,
            # Other ranks compute the same ids (or join the gather below) and
            # send nothing, so they keep no rows. Under PP every rank sends its
            # slice of the rows to the next stage, so all keep a device cache.
            allocate_host_cache=is_scheduler_io_rank(),
            allocate_device_cache=is_scheduler_io_rank() or self.is_pipelined,
        )

        # Rebuild the full token batch before routed-expert readback.
        if _is_scattered_a2a_backend():
            attn_tp_size = (
                get_parallel().attn_tp_size if is_dp_attention_enabled() else 1
            )
            self.gather_buffer = torch.empty(
                (max_batch_size * attn_tp_size, self.device_topk_size),
                dtype=torch.int32,
                device=device,
            )

    def capture(self, layer_id: int, topk_indices: torch.Tensor):
        batch = get_forward().forward_batch if _is_npu else None
        strategy = _zigzag_strategy(batch)
        gather_tp = strategy is None and _is_scattered_a2a_backend()
        if strategy is not None:
            if is_moe_input_scattered_across_dp_ranks():
                # All CP peers must join, even those without a device cache.
                topk_indices = strategy.gather_hidden_states(topk_indices, batch)
            elif self.device_cache is not None:
                # The FFN already gathered full physical shards in rank order.
                topk_indices = batch.attn_cp_metadata.restore_gathered_rows(
                    topk_indices
                )
        if self.device_cache is None and not gather_tp:
            return
        device_width = self.device_topk_size
        if topk_indices.shape[1] != device_width:
            # Routes whose shared columns are appended after capture pass routed ids only.
            if topk_indices.shape[1] != device_width - self.num_shared_columns:
                raise ValueError(
                    f"Captured top-k width {topk_indices.shape[1]} is neither the "
                    f"device width {device_width} nor its routed part "
                    f"{device_width - self.num_shared_columns}"
                )
            topk_indices = F.pad(topk_indices, (0, self.num_shared_columns), value=-1)
        if gather_tp:
            local_topk = topk_indices
            topk_indices = self.gather_buffer[
                : local_topk.size(0) * get_parallel().attn_tp_size
            ]
            attn_tp_all_gather_into_tensor(topk_indices, local_topk)
        if self.device_cache is None:
            # Joined the all-gather; the output rank keeps the rows.
            return
        context = get_forward_context() if has_forward_context() else None
        if context is None or context.tbo_parent_token_range is None:
            super().capture(layer_id, topk_indices)
            return
        # TBO children share this buffer and are padded to a common length.
        start, end = context.tbo_parent_token_range
        source, target = 0, 0
        if context.tbo_parent_dp_offset is not None:
            # Non-EP MoE sees every DP rank's padded rows; readback uses parent offsets.
            child_sizes = get_dp_global_num_tokens()
            source = sum(child_sizes[: dp_slot_in(child_sizes)])
            target = context.tbo_parent_dp_offset
        self.device_cache.buffer[target + start : target + end, layer_id] = (
            topk_indices[source : source + end - start]
        )

    def _get_local_slice(
        self,
        forward_batch: ForwardBatch,
        can_run_graph: bool,
        cuda_graph_batch: Optional[int],
    ) -> torch.Tensor:
        # Gathered rows start at buffer offset zero on every DP rank.
        if (
            is_dp_attention_enabled()
            and _zigzag_strategy(forward_batch) is None
            and not _is_scattered_a2a_backend()
        ):
            # GPU->CPU sync would break overlap; operate on CPU directly.
            local_start_pos, local_num_tokens = get_dp_local_slice_cpu(
                forward_batch, can_run_graph, cuda_graph_batch
            )
            local_end_pos = local_start_pos + local_num_tokens
        else:
            local_start_pos, local_end_pos = 0, forward_batch.out_cache_loc.shape[0]
        return self.device_cache.buffer[
            local_start_pos:local_end_pos,
            self.stage_start_layer : self.stage_end_layer,
            : self.topk_size,
        ]


def merge_pipeline_stage_rows(
    *,
    relayed: Optional[torch.Tensor],
    local: torch.Tensor,
    stage_start_layer: int,
) -> torch.Tensor:
    """Rows are [num_tokens, layers, topk]; relayed covers the stages before
    this one, local this stage's own layers."""
    if relayed is None:
        assert stage_start_layer == 0, "no routed experts from the previous stage"
        return local
    assert relayed.shape[1] == stage_start_layer, (
        f"relayed {relayed.shape[1]} layers, stage starts at {stage_start_layer}"
    )
    return torch.cat((relayed, local), dim=1)


def merge_relayed_routed_experts(
    *,
    output: Optional[TopkCaptureOutput],
    relayed: Optional[torch.Tensor],
) -> Optional[TopkCaptureOutput]:
    if output is None:
        return None
    output.topk = merge_pipeline_stage_rows(
        relayed=relayed,
        local=output.topk,
        stage_start_layer=get_global_experts_capturer().stage_start_layer,
    )
    return output


def returned_routed_experts_output(
    *,
    rows: Optional[torch.Tensor],
    slots: Optional[torch.Tensor],
) -> Optional[TopkCaptureOutput]:
    """Rows the last pipeline stage sent back, at the KV slots the first stage
    recorded at launch; only the rank with the host cache records slots."""
    if slots is None:
        return None
    output = TopkCaptureOutput(
        out_cache_loc=slots,
        topk=rows,
        host_cache=get_global_experts_capturer().host_cache,
    )
    output.map_device_tensors(async_d2h)
    return output


def get_global_experts_capturer() -> Optional[RoutedExpertsCapturer]:

    return get_resources().experts_capturer


def set_global_experts_capturer(capturer: Optional[RoutedExpertsCapturer]):

    get_resources().experts_capturer = capturer


def destroy_global_experts_capturer():
    if (capturer := get_resources().experts_capturer) is not None:
        capturer.destroy()
    get_resources().experts_capturer = None


def extract_routed_experts_from_meta_info(data):
    # To solve the performance issue, we return the experts_ids in base64
    # We left this function for user to change it back to normal int32
    # See detokenizer_manager::_extract_routed_experts
    routed_experts_base64 = data["meta_info"].get("routed_experts", None)
    routed_experts = np.frombuffer(
        pybase64.b64decode(routed_experts_base64.encode("utf-8")), dtype=np.int32
    )
    return routed_experts


def disable_routed_experts_capture_for_draft(model: Any) -> None:
    """Opt every draft MoE ``TopK`` out of routed-experts (R3) capture.

    Capture is target-only; a draft ``TopK`` must never write the target's
    process-global buffer. ``HashTopK`` has no ``topk_config`` and never
    captures, so it is left untouched.
    """
    # Lazy import: ``layers.moe.topk`` imports ``get_global_experts_capturer``
    # from this module, so a top-level import here would be circular.
    from sglang.srt.layers.moe.topk import TopK

    for module in model.modules():
        if isinstance(module, TopK):
            module.topk_config.allow_routed_experts_capture = False
