from typing import Optional, Tuple

import torch
import triton
import triton.language as tl


@triton.jit
def merge_state_kernel(
    output,  # [NUM_TOKENS, NUM_HEADS, HEAD_SIZE] v_merged
    output_lse,  # [NUM_TOKENS, NUM_HEADS] s_merged
    prefix_output,  # [NUM_TOKENS, NUM_HEADS, HEAD_SIZE] v_a
    prefix_lse,  # [NUM_TOKENS, NUM_HEADS] s_a
    suffix_output,  # [NUM_TOKENS, NUM_HEADS, HEAD_SIZE] v_b
    suffix_lse,  # [NUM_TOKENS, NUM_HEADS] s_b
    HEAD_SIZE: tl.constexpr,
    PADDED_HEAD_SIZE: tl.constexpr,
    OUTPUT_LSE: tl.constexpr,
):
    token_idx = tl.program_id(0)
    head_idx = tl.program_id(1)
    num_heads = tl.num_programs(1)

    p_lse = tl.load(prefix_lse + token_idx * num_heads + head_idx)
    s_lse = tl.load(suffix_lse + token_idx * num_heads + head_idx)
    p_lse = float("-inf") if p_lse == float("inf") else p_lse
    s_lse = float("-inf") if s_lse == float("inf") else s_lse

    max_lse = tl.maximum(p_lse, s_lse)
    # Both splits empty (p_lse == s_lse == -inf): use 0 as the shift so we
    # never compute (-inf) - (-inf) = NaN. The merged state is then empty:
    # out_lse = -inf and out = 0.
    safe_max = tl.where(max_lse == float("-inf"), 0.0, max_lse)
    p_lse = p_lse - safe_max
    s_lse = s_lse - safe_max
    out_se = tl.exp(p_lse) + tl.exp(s_lse)

    if OUTPUT_LSE:
        out_lse = tl.log(out_se) + safe_max
        tl.store(output_lse + token_idx * num_heads + head_idx, out_lse)

    head_arange = tl.arange(0, PADDED_HEAD_SIZE)
    head_mask = head_arange < HEAD_SIZE
    p_out = tl.load(
        prefix_output
        + token_idx * num_heads * HEAD_SIZE
        + head_idx * HEAD_SIZE
        + head_arange,
        mask=head_mask,
        other=0.0,
    )
    s_out = tl.load(
        suffix_output
        + token_idx * num_heads * HEAD_SIZE
        + head_idx * HEAD_SIZE
        + head_arange,
        mask=head_mask,
        other=0.0,
    )

    # out_se is 0 only when both splits are empty; give both scales 0 then.
    empty = out_se == 0.0
    p_scale = tl.where(empty, 0.0, tl.exp(p_lse) / out_se)
    s_scale = tl.where(empty, 0.0, tl.exp(s_lse) / out_se)
    out = p_out * p_scale + s_out * s_scale
    tl.store(
        output + token_idx * num_heads * HEAD_SIZE + head_idx * HEAD_SIZE + head_arange,
        out,
        mask=head_mask,
    )


def merge_state_triton(
    prefix_output: torch.Tensor,
    prefix_lse: torch.Tensor,
    suffix_output: torch.Tensor,
    suffix_lse: torch.Tensor,
    output: Optional[torch.Tensor] = None,
    output_lse: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    # Avoid creating new tensors if they are already provided
    if output is None:
        output = torch.empty_like(prefix_output)
    if output_lse is None:
        output_lse = torch.empty_like(prefix_lse)

    num_tokens = output.shape[0]
    num_query_heads = output.shape[1]
    head_size = output.shape[2]
    padded_head_size = triton.next_power_of_2(head_size)

    merge_state_kernel[(num_tokens, num_query_heads)](
        output,
        output_lse,
        prefix_output,
        prefix_lse,
        suffix_output,
        suffix_lse,
        head_size,
        padded_head_size,
        output_lse is not None,
    )
    return output, output_lse


def merge_state_mlu(
    prefix_output: torch.Tensor,
    prefix_lse: torch.Tensor,
    suffix_output: torch.Tensor,
    suffix_lse: torch.Tensor,
    output: Optional[torch.Tensor] = None,
    output_lse: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
    import torch_mlu_ops

    # Adapt to update_out_and_lse: add a leading batch dimension to output
    # [num_tokens, num_heads, value_head_dim], and transpose LSE from
    # [num_tokens, num_heads] to [1, num_heads, num_tokens].
    lse = prefix_lse.transpose(0, 1).contiguous().unsqueeze(0)
    block_lse = suffix_lse.transpose(0, 1).contiguous().unsqueeze(0)
    if output is None:
        output = torch.empty_like(prefix_output)
    if output_lse is None:
        output_lse = torch.empty_like(lse).squeeze(0).transpose(0, 1)

    result_lse = output_lse.transpose(0, 1).unsqueeze(0)
    copy_lse = not result_lse.is_contiguous()
    if copy_lse:
        result_lse = torch.empty_like(lse)

    _, merged_lse = torch_mlu_ops.update_out_and_lse(
        prefix_output.unsqueeze(0),
        lse,
        suffix_output.unsqueeze(0),
        block_lse,
        result=output.unsqueeze(0),
        result_lse=result_lse,
    )
    if copy_lse:
        output_lse.copy_(merged_lse.squeeze(0).transpose(0, 1))
    return output, output_lse
