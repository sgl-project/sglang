"""A decode batch for the variable-width kernels, with its FP32 reference."""

import math
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.kernels.ops.attention import beam_shared_context_variable_width_stream_k
from sglang.srt.beam_search import shared_context_attention_variable_width
from sglang.srt.beam_search.batch_tail import BeamTailEntry
from sglang.srt.beam_search.shared_context_attention_variable_width import (
    StreamKGrid,
    build_variable_width_metadata,
)

# Split costs that force the stream-K plan's ranges between (tile, head) pairs, or
# as equal ranges.
NEVER_SPLIT = 1 << 20
ALWAYS_SPLIT = -(1 << 20)


def stream_k_split_cost(split_cost_units):
    """Plan with this split cost instead of the measured one."""
    return patch.object(
        beam_shared_context_variable_width_stream_k,
        "_SPLIT_COST_UNITS",
        split_cost_units,
    )


def _kv_buffers(*, num_slots, first_slot, kv_heads, head_dim, device):
    used_slots = torch.randn(
        num_slots, kv_heads, head_dim, dtype=torch.bfloat16, device=device
    )
    if not first_slot:
        return used_slots, torch.randn_like(used_slots)
    # One tensor as both K and V halves the memory of a large offset.
    kv_buffer = torch.empty(
        (first_slot + num_slots, kv_heads, head_dim),
        dtype=torch.bfloat16,
        device=device,
    )
    kv_buffer[first_slot:] = used_slots
    return kv_buffer, kv_buffer


def _fp32_reference(q, k_buffer, v_buffer, row_slots, softmax_scale):
    """Plain softmax attention in FP32 over the KV slots row_slots[row]."""
    q_per_kv = q.shape[1] // k_buffer.shape[1]
    reference = torch.empty(q.shape, dtype=torch.float32, device=q.device)
    for row, slots in enumerate(row_slots):
        k = k_buffer[slots.long()].repeat_interleave(q_per_kv, dim=1).float()
        v = v_buffer[slots.long()].repeat_interleave(q_per_kv, dim=1).float()
        scores = torch.einsum("hd,thd->ht", q[row].float(), k) * softmax_scale
        reference[row] = torch.einsum("ht,thd->hd", scores.softmax(dim=-1), v)
    return reference


def variable_width_case(
    widths,
    prompt_lens,
    decode_lens,
    *,
    q_heads=4,
    kv_heads=2,
    head_dim=64,
    num_slots=1 << 15,
    first_slot=0,
    max_context=1024,
    seed=0,
):
    """One beam request per entry of `widths`, rows laid out as the scheduler does:
    leaders first, then each group's members. Returns the batch view the metadata
    builder reads, the kernel inputs and the FP32 reference."""
    torch.manual_seed(seed)
    device = torch.device("cuda")
    num_groups = len(widths)
    num_rows = sum(widths)
    # Scattered pool rows, with spares unused.
    pool_rows = torch.randperm(num_rows + 16, device=device)[:num_rows]
    req_to_token = torch.zeros(
        (num_rows + 16, max_context), dtype=torch.int32, device=device
    )
    kv_slots = first_slot + torch.randperm(num_slots, device=device).to(torch.int32)
    seq_lens = torch.zeros(num_rows, dtype=torch.int64, device=device)
    entries = []
    next_member_row, next_slot = num_groups, 0
    for leader_row, (width, prompt_len, decode_len) in enumerate(
        zip(widths, prompt_lens, decode_lens, strict=True)
    ):
        member_rows = range(next_member_row, next_member_row + width - 1)
        prompt_slots = kv_slots[next_slot : next_slot + prompt_len]
        next_slot += prompt_len
        for row in (leader_row, *member_rows):
            req_to_token[pool_rows[row], :prompt_len] = prompt_slots
            req_to_token[pool_rows[row], prompt_len : prompt_len + decode_len] = (
                kv_slots[next_slot : next_slot + decode_len]
            )
            next_slot += decode_len
            seq_lens[row] = prompt_len + decode_len
        entries.append(
            BeamTailEntry(
                group=SimpleNamespace(prompt_len=prompt_len),
                leader_idx=leader_row,
                start=member_rows.start - num_groups,
                end=member_rows.stop - num_groups,
            )
        )
        next_member_row = member_rows.stop

    q = torch.randn(num_rows, q_heads, head_dim, dtype=torch.bfloat16, device=device)
    k_buffer, v_buffer = _kv_buffers(
        num_slots=num_slots,
        first_slot=first_slot,
        kv_heads=kv_heads,
        head_dim=head_dim,
        device=device,
    )
    softmax_scale = 1.0 / math.sqrt(head_dim)
    reference = _fp32_reference(
        q=q,
        k_buffer=k_buffer,
        v_buffer=v_buffer,
        row_slots=[
            req_to_token[pool_rows[row], : int(seq_lens[row])]
            for row in range(num_rows)
        ],
        softmax_scale=softmax_scale,
    )

    batch = SimpleNamespace(
        seq_lens=seq_lens,
        seq_lens_cpu=seq_lens.cpu(),
        beam_tail=SimpleNamespace(num_base_rows=num_groups, entries=entries),
        device=device,
    )
    return SimpleNamespace(
        batch=batch,
        q=q,
        k_buffer=k_buffer,
        v_buffer=v_buffer,
        req_to_token=req_to_token,
        req_pool_indices=pool_rows.to(torch.int64),
        seq_lens=seq_lens,
        softmax_scale=softmax_scale,
        reference=reference,
    )


def build_case_metadata(case, *, stream_k, num_ctas=None):
    """The layout as serving builds it; `num_ctas` defaults to the device's."""
    grid = None
    if stream_k:
        grid = StreamKGrid(
            q_heads=case.q.shape[1],
            num_ctas=num_ctas
            or beam_shared_context_variable_width_stream_k.default_num_ctas(),
        )
    return build_variable_width_metadata(case.batch, stream_k_grid=grid)


def forward_variable_width_attention(tensors, metadata):
    """Serving's entry point on a case's or a graph's tensors; stream-K if the
    layout holds a plan. Returns [rows, q_heads, head_dim]."""
    num_rows, q_heads, head_dim = tensors.q.shape
    plan_entries = metadata.parts.plan.numel()
    stream_k_grid = None
    if plan_entries:
        stream_k_grid = StreamKGrid(
            q_heads=q_heads,
            num_ctas=plan_entries
            // beam_shared_context_variable_width_stream_k.plan_len(num_ctas=1),
        )
    layer = SimpleNamespace(
        layer_id=0,
        tp_q_head_num=q_heads,
        head_dim=head_dim,
        scaling=tensors.softmax_scale,
        logit_cap=0,
    )
    kv_layers = SimpleNamespace(
        read=lambda layer_id: SimpleNamespace(
            kv=lambda: (tensors.k_buffer, tensors.v_buffer)
        )
    )
    forward_batch = SimpleNamespace(
        beam=SimpleNamespace(attention_metadata=metadata),
        req_pool_indices=tensors.req_pool_indices,
        seq_lens=tensors.seq_lens,
    )
    output = shared_context_attention_variable_width.forward(
        q=tensors.q.view(num_rows, q_heads * head_dim),
        layer=layer,
        forward_batch=forward_batch,
        kv_layers=kv_layers,
        req_to_token=tensors.req_to_token,
        stream_k_grid=stream_k_grid,
    )
    return output.view(num_rows, q_heads, head_dim)


def assert_rows_match_reference(output, reference, max_row_error=0.01):
    """Each row's RMS error stays below max_row_error of the row's RMS. Measured on
    these tests' batches: 0.16% to 0.27%. Relative, since a row's magnitude falls
    with its prompt's length."""
    error = (output.float() - reference).flatten(1).square().mean(dim=1).sqrt()
    scale = reference.flatten(1).square().mean(dim=1).sqrt()
    worst = int((error / scale).argmax())
    if error[worst] > max_row_error * scale[worst]:
        raise AssertionError(
            f"Row {worst}: RMS error {float(error[worst]):.3e} against a reference "
            f"of RMS {float(scale[worst]):.3e}, more than {max_row_error:.0%}"
        )
