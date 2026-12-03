from typing import Any, Optional

import numpy as np
import pybase64
import torch
import torch.nn.functional as F

from sglang.srt.configs.model_config import ModelConfig
from sglang.srt.eplb.expert_location import get_global_expert_location_metadata
from sglang.srt.layers.dp_attention import (
    attn_tp_all_gather_into_tensor,
    dp_slot_in,
    get_dp_global_num_tokens,
    get_dp_local_slice_cpu,
    is_dp_attention_enabled,
)
from sglang.srt.layers.moe import get_moe_a2a_backend
from sglang.srt.layers.moe.utils import is_moe_input_scattered_across_dp_ranks
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_context import (
    get_forward_context,
    has_forward_context,
)
from sglang.srt.runtime_context import (
    get_exec,
    get_parallel,
    get_resources,
    get_schedule,
    is_scheduler_io_rank,
)
from sglang.srt.state_capturer.base import BaseTopkCapturer, TopkCaptureOutput
from sglang.srt.state_capturer.routed_experts_codec import (
    ZSTD,
    decode_routed_experts,
    is_zstd_routed_experts,
)
from sglang.srt.utils.device import async_d2h

# Key of the routed-expert rows in the tensor dicts pipeline stages exchange.
PP_ROUTED_EXPERTS_KEY = "routed_experts"


def _host_dtype() -> torch.dtype:
    """Narrowest dtype holding every captured id: capture records logical ids, whose
    count, unlike the physical one, never changes at runtime."""
    metadata = get_global_expert_location_metadata()
    if metadata is None:
        return torch.int32
    if metadata.num_logical_experts <= 1 << 8:
        return torch.uint8
    if metadata.num_logical_experts <= 1 << 15:
        return torch.int16  # CPU indexing has no uint16 kernels
    return torch.int32


def _is_scattered_a2a_backend() -> bool:
    """Return whether routed tokens are scattered across attention-TP ranks."""
    backend = get_moe_a2a_backend()
    return backend.is_deepep() or backend.is_deepep_v2() or backend.is_ascend_ops()


class RoutedExpertsCapturer(BaseTopkCapturer):
    """Capturer for routed experts with host buffer.

    DP-concatenated routing needs a DP-rank offset at readback; DP-local routing
    already starts at buffer offset zero. The device cache holds extra columns
    for fused shared experts; the host cache and user-facing return drop them via the
    [:topk_size] truncation.

    Only the rank that sends outputs keeps a host cache. Under pipeline
    parallelism each stage appends its layers' rows to the relayed ones; the
    first stage stores the full rows once the last stage sends them back.
    """

    @staticmethod
    def create(
        *,
        model: torch.nn.Module,
        model_config: ModelConfig,
        num_tokens: int,
        max_running_requests: int,
        stage_start_layer: int,
        stage_end_layer: int,
        device: str,
    ) -> Optional["RoutedExpertsCapturer"]:
        if not get_exec().features.enable_return_routed_experts:
            return None
        # The loader attaches this to every entry model, including wrappers.
        # Size from the owner, independent of which runner is currently active.
        num_fused_shared_experts = model.shared_experts_config.num_fused_shared_experts
        return RoutedExpertsCapturer(
            model_config,
            num_tokens=num_tokens,
            max_running_requests=max_running_requests,
            num_fused_shared_experts=num_fused_shared_experts,
            stage_start_layer=stage_start_layer,
            stage_end_layer=stage_end_layer,
            device=device,
        )

    def __init__(
        self,
        model_config: ModelConfig,
        num_tokens: int,
        max_running_requests: int,
        num_fused_shared_experts: int,
        stage_start_layer: int,
        stage_end_layer: int,
        device: str,
    ):
        self.num_fused_shared_experts = num_fused_shared_experts
        # Global ids [start, end) of this pipeline stage's layers; the whole
        # model without PP.
        self.stage_start_layer = stage_start_layer
        self.stage_end_layer = stage_end_layer
        self.is_pipelined = get_parallel().pp_size > 1
        # Sorting and narrowing change the rows clients see, so only zstd does them.
        self.sort_rows = get_exec().features.routed_experts_encoding == ZSTD
        # Every pipeline stage emits this dtype; only the output rank holds a host cache.
        self.host_dtype = _host_dtype() if self.sort_rows else torch.int32
        topk_size = model_config.hf_text_config.num_experts_per_tok
        num_layers = model_config.hf_text_config.num_hidden_layers

        # Scale by num_dp_ranks so the buffer covers the full DP-concatenated batch.
        # _get_local_slice indexes into [attention_dp_rank * cuda_graph_batch, ...)
        # and otherwise overflows on dp_rank > 0 when max_running_requests >
        # chunked_prefill_size.
        # FIXME: spec decoding's num_verify_tokens is still not accounted for.
        max_batch_size = max(
            get_schedule().chunked_prefill_size * get_parallel().num_dp_ranks,
            max_running_requests * get_parallel().num_dp_ranks,
        )

        super().__init__(
            num_tokens=num_tokens,
            max_batch_size=max_batch_size,
            num_layers=num_layers,
            topk_size=topk_size,
            device=device,
            name="routed_experts",
            device_topk_size=topk_size + num_fused_shared_experts,
            # Other ranks compute the same ids (or join the gather below) and
            # send nothing, so they keep no rows. Under PP every rank sends its
            # slice of the rows to the next stage, so all keep a device cache.
            allocate_host_cache=is_scheduler_io_rank(),
            allocate_device_cache=is_scheduler_io_rank() or self.is_pipelined,
            host_dtype=self.host_dtype,
            # A retraction pins at most the rows of the requests then running, which
            # the KV pool bounds; forcing also pins the rows its sessions hold.
            num_spare_host_rows=(
                num_tokens
                if get_exec().features.enable_replay_routed_experts_on_retraction
                else 0
            )
            + (
                get_exec().features.routed_experts_forcing_max_tokens
                if get_exec().features.enable_routed_experts_forcing
                else 0
            ),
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
        if self.device_cache is None and not _is_scattered_a2a_backend():
            return
        device_width = self.device_topk_size
        if topk_indices.shape[1] != device_width:
            # Routes whose shared columns are appended after capture pass routed ids only.
            if topk_indices.shape[1] != device_width - self.num_fused_shared_experts:
                raise ValueError(
                    f"Captured top-k width {topk_indices.shape[1]} is neither the "
                    f"device width {device_width} nor its routed part "
                    f"{device_width - self.num_fused_shared_experts}"
                )
            topk_indices = F.pad(
                topk_indices, (0, self.num_fused_shared_experts), value=-1
            )
        if _is_scattered_a2a_backend():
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

    def on_forward_end(
        self,
        forward_batch: ForwardBatch,
        can_run_graph: bool,
        cuda_graph_batch: Optional[int],
        no_copy_to_cpu: bool = False,
    ) -> Optional[TopkCaptureOutput]:
        # Under PP the rows ride to the next stage instead of the host cache.
        return super().on_forward_end(
            forward_batch=forward_batch,
            can_run_graph=can_run_graph,
            cuda_graph_batch=cuda_graph_batch,
            no_copy_to_cpu=no_copy_to_cpu or self.is_pipelined,
        )

    def _canonicalize_rows(self, slice_gpu: torch.Tensor) -> torch.Tensor:
        # replay needs only the expert set; sorted rows compress far better. Only the
        # padded rows hold -1, and they are sliced off before this, so narrowing is exact.
        if self.sort_rows:
            slice_gpu = slice_gpu.sort(dim=-1).values
        return slice_gpu.to(self.host_dtype)

    def _get_local_slice(
        self,
        forward_batch: ForwardBatch,
        can_run_graph: bool,
        cuda_graph_batch: Optional[int],
    ) -> torch.Tensor:
        # DP-local routing and attention-TP gathered rows both start at zero.
        if is_dp_attention_enabled() and not is_moe_input_scattered_across_dp_ranks():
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
    """Flat int32 routed experts from a response, in either encoding."""
    payload = data["meta_info"]["routed_experts"]
    if not is_zstd_routed_experts(payload):
        return np.frombuffer(pybase64.b64decode(payload, validate=True), dtype=np.int32)
    return decode_routed_experts(payload).astype(np.int32).reshape(-1)


def disable_routed_experts_capture_for_draft(model: Any) -> None:
    """Opt every draft MoE ``TopK`` out of routed-experts (R3) capture.

    Capture is target-only; draft ``TopK`` and ``HashTopK`` modules must never
    write the target's process-global buffer.
    """
    # Lazy imports avoid circular dependencies with the capture call sites.
    from sglang.srt.layers.moe.hash_topk import HashTopK
    from sglang.srt.layers.moe.topk import TopK

    for module in model.modules():
        if isinstance(module, (TopK, HashTopK)):
            module.topk_config.allow_routed_experts_capture = False
