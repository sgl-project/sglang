from __future__ import annotations

from typing import TYPE_CHECKING, List, Optional

import torch

from sglang.srt.distributed.utils import all_gather_single
from sglang.srt.environ import envs
from sglang.srt.layers.dp_attention import DpPaddingMode, set_dp_buffer_len_from_batch
from sglang.srt.layers.moe import get_moe_a2a_backend
from sglang.srt.model_executor.forward_batch_info import (
    compute_local_num_token_non_padded,
)
from sglang.srt.runtime_context import get_disagg, get_exec, get_parallel, get_platform
from sglang.srt.utils.device import async_h2d

if TYPE_CHECKING:
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch


def rebind_eager_tail_moe_counts(
    forward_batch: ForwardBatch, extend_seq_lens_cpu: list[int]
) -> None:
    parallel = get_parallel()
    non_padded = forward_batch.global_num_token_non_padded
    if (
        non_padded is None
        or parallel.attn_tp_size <= 1
        or get_moe_a2a_backend().is_none()
    ):
        return

    # The eager tail has a new row layout, split like MoE transport's
    # tensor_split.
    rows = sum(extend_seq_lens_cpu)
    bound = non_padded.clamp(max=rows)
    forward_batch.global_num_token_non_padded_cpu = min(
        forward_batch.global_num_token_non_padded_cpu, rows
    )
    forward_batch.global_num_token_non_padded = bound
    forward_batch.num_token_non_padded = compute_local_num_token_non_padded(
        bound, rows, sharded=True
    )


def clip_decoder_tail_enabled() -> bool:
    if not envs.SGLANG_OPT_DSV41_CLIP_DECODER_TAIL.get():
        return False
    from sglang.srt.model_executor.cuda_graph_config import (
        Backend,
        Phase,
        check_cuda_graph_backend,
    )

    parallel = get_parallel()
    return (
        get_platform().is_sm90
        and get_exec().features.enable_decoder_swa_bounded_replay
        and not get_exec().features.enable_encoder_swa_bounded_replay
        and not get_exec().overlap.enable_two_batch_overlap
        and get_disagg().disaggregation_mode == "null"
        and parallel.attn_dp_size == parallel.attn_cp_size == parallel.pp_size == 1
        and check_cuda_graph_backend(Phase.PREFILL, Backend.DISABLED)
    )


def late_layer_dp_counts(
    forward_batch: ForwardBatch, local_late_rows: int, *, in_graph: bool
) -> Optional[List[int]]:
    # The TP-MoE gather / combine in the late layers spans every DP rank, so each
    # rank needs all ranks' tail row counts.
    early = forward_batch.global_num_tokens_padded_cpu
    if early is None:
        early = forward_batch.global_num_tokens_cpu
    if early is None:
        return None
    if len(early) == 1:
        # Local-only counts (MegaMoE with a DP LM head): no peer geometry to share.
        counts = [local_late_rows]
    elif in_graph:
        # The capture bakes the tail block and replays never run this code. Every
        # rank shares one bucket whenever the graph holds a DP gather.
        counts = [local_late_rows] * len(early)
    elif forward_batch.global_late_layer_num_tokens_cpu is not None:
        # Exchanged in ForwardBatch.prepare_mlp_sync_batch, which a peer replaying
        # the prefill graph reaches too; a gather here would wait for it forever.
        counts = forward_batch.global_late_layer_num_tokens_cpu
        assert counts[get_parallel().attn_dp_rank] == local_late_rows, (
            counts,
            local_late_rows,
        )
    else:
        # Without the exchange (no extend in the batch) every rank takes this
        # path; the CPU group avoids a device sync.
        counts = torch.empty(len(early), dtype=torch.int64)
        all_gather_single(
            counts,
            torch.tensor([local_late_rows], dtype=torch.int64),
            group=get_parallel().tp_group.cpu_group,
        )
        counts = counts.tolist()
    return None if counts == list(early) else counts


def enter_late_layer_dp(forward_batch: ForwardBatch, counts: List[int]) -> tuple:
    fb = forward_batch
    saved = (
        fb.global_num_tokens_cpu,
        fb.global_num_tokens_gpu,
        fb.global_num_tokens_padded_cpu,
        fb.global_num_tokens_for_logprob_cpu,
        fb.global_num_tokens_for_logprob_gpu,
        fb.global_dp_buffer_len,
        fb.dp_padding_mode,
        fb.dp_local_start_pos,
        fb.dp_local_num_tokens,
        fb.global_num_token_non_padded,
        fb.global_num_token_non_padded_cpu,
        fb.num_token_non_padded,
    )
    fb.global_num_tokens_cpu = counts
    # Device ops only: this runs inside prefill graph capture, where a host copy
    # would be recorded against pageable memory.
    gpu = fb.global_num_tokens_gpu
    if len(set(counts)) == 1:
        fb.global_num_tokens_gpu = torch.full_like(gpu, counts[0])
    else:
        fb.global_num_tokens_gpu = async_h2d(counts, dtype=gpu.dtype, device=gpu.device)
    fb.global_num_tokens_padded_cpu = counts
    # The MoE gatherv reads its sizes from the logprob counts when present.
    fb.global_num_tokens_for_logprob_cpu = counts
    fb.global_num_tokens_for_logprob_gpu = fb.global_num_tokens_gpu
    fb.global_dp_buffer_len = sum(counts)
    # Tail rows are real rows only, so the late layers gather variable lengths.
    fb.dp_padding_mode = DpPaddingMode.SUM_LEN
    fb.dp_local_start_pos = fb.dp_local_num_tokens = None
    # With attention TP=1 the invariant scalar also describes local MoE rows.
    # Preserve an idle peer's zero bound even when it carries fabricated rows.
    local_rows = counts[get_parallel().attn_dp_rank if len(counts) > 1 else 0]
    fb.global_num_token_non_padded_cpu = min(
        local_rows, fb.global_num_token_non_padded_cpu
    )
    if fb.global_num_token_non_padded is not None:
        # Clamp the runner's static scalar so a graph replay rebounds it per batch.
        fb.global_num_token_non_padded = torch.clamp(
            fb.global_num_token_non_padded, max=local_rows
        )
        fb.num_token_non_padded = fb.global_num_token_non_padded
    set_dp_buffer_len_from_batch(fb)
    return saved


def exit_late_layer_dp(forward_batch: ForwardBatch, saved: tuple) -> None:
    fb = forward_batch
    (
        fb.global_num_tokens_cpu,
        fb.global_num_tokens_gpu,
        fb.global_num_tokens_padded_cpu,
        fb.global_num_tokens_for_logprob_cpu,
        fb.global_num_tokens_for_logprob_gpu,
        fb.global_dp_buffer_len,
        fb.dp_padding_mode,
        fb.dp_local_start_pos,
        fb.dp_local_num_tokens,
        fb.global_num_token_non_padded,
        fb.global_num_token_non_padded_cpu,
        fb.num_token_non_padded,
    ) = saved
    set_dp_buffer_len_from_batch(fb)
