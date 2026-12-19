"""Optional dynamic expert routing for DeepSeek V4.1 on Ascend."""

from typing import TYPE_CHECKING, Optional

import torch

from sglang.srt.hardware_backend.npu.dsv4.fused_ops import get_dsv41_fused_op
from sglang.srt.hardware_backend.npu.dsv4.replica_maps import compact_replica_map
from sglang.srt.model_executor.runner_utils.capture_mode import get_is_capture_mode
from sglang.srt.runtime_context import get_context, process_model_config

if TYPE_CHECKING:
    from sglang.srt.eplb.expert_distribution import ExpertDistributionRecorder
    from sglang.srt.eplb.expert_location_dispatch import ExpertLocationDispatchInfo


def try_dsv41_dynamic_eplb_map(
    ids: torch.Tensor,
    weights: torch.Tensor,
    info: "ExpertLocationDispatchInfo",
    num_token_non_padded: Optional[torch.Tensor],
    recorder: "ExpertDistributionRecorder",
    layer_id: Optional[int] = None,
) -> Optional[tuple[torch.Tensor, torch.Tensor, bool]]:
    """Fuse captured routing or eager counting, before advancing the RNG.

    Without a counter, eager dispatch does not amortize the Triton launch.
    """
    counts = recorder.get_current_pass_count_buffer()
    if counts is None and not get_is_capture_mode():
        return None
    operator = get_dsv41_fused_op(ids.device.type, "moe", "dynamic_eplb_map")
    if operator is None or not get_context().is_config_namespace_published("model"):
        return None
    config = getattr(process_model_config(), "hf_config", None)
    if getattr(config, "model_type", None) != "deepseek_v41":
        return None

    mapping = info.partial_logical_to_all_physical_map
    replicas = info.partial_logical_to_all_physical_map_num_valid
    integers = (torch.int32, torch.int64)
    if (
        ids.ndim != 2
        or not 0 < ids.numel() < 2**31
        or not 1 <= ids.shape[1] <= 16
        or not isinstance(info.rank_invariant, bool)
        or ids.dtype != torch.int32
        or weights.dtype != torch.float32
        or weights.requires_grad
        or weights.shape != ids.shape
        or mapping.ndim != 2
        or not mapping.numel()
        or mapping.dtype not in integers
        or replicas.dtype not in integers
        or replicas.shape != (mapping.shape[0],)
        or not replicas.is_contiguous()
        or replicas.device != ids.device
    ):
        return None
    for matrix in (ids, weights, mapping):
        if (
            matrix.device != ids.device
            or matrix.stride(1) != 1
            or (matrix.shape[0] - 1) * matrix.stride(0) + matrix.shape[1] >= 2**31
        ):
            return None
    if num_token_non_padded is not None and (
        num_token_non_padded.device != ids.device
        or num_token_non_padded.dtype not in integers
        or num_token_non_padded.numel() != 1
    ):
        return None

    if counts is not None and (
        not counts.numel()
        or counts.shape != (info.num_physical_experts,)
        or counts.dtype != torch.int32
        or counts.device != ids.device
        or not counts.is_contiguous()
    ):
        return None
    compact = None
    if (
        layer_id is not None
        and not info.rank_invariant
        and ids.shape[1] == 6
        and 128 <= ids.shape[0] <= 256
        and get_is_capture_mode()
    ):
        compact = compact_replica_map(
            mapping, replicas, layer_id, info.num_physical_experts
        )
    samples = None
    if not info.rank_invariant:
        samples = torch.randint(
            0, 65536, (ids.numel(),), dtype=torch.int32, device=ids.device
        )
    mapped, weights = operator(
        ids,
        weights,
        mapping if compact is None else compact[0],
        replicas,
        rank_invariant=info.rank_invariant,
        samples=samples,
        num_token_non_padded=num_token_non_padded,
        count_buf=counts,
        **({"replica_offsets": compact[1]} if compact is not None else {}),
    )
    return mapped, weights, counts is not None
