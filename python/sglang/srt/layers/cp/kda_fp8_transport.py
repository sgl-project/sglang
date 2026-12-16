"""FP8 transport for opt-in KDA input projections over equal interleave shards."""

import torch


def _cp_kda_fp8_all_gather_fake(
    local_hidden: torch.Tensor, cp_size: int, num_tokens: int
) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        local_hidden.new_empty(
            (num_tokens, local_hidden.shape[1]), dtype=torch.float8_e4m3fn
        ),
        local_hidden.new_empty((num_tokens, 1), dtype=torch.float32),
    )


@torch.library.custom_op(
    "sglang::cp_kda_fp8_all_gather", mutates_args=(), device_types="cuda"
)
def cp_kda_fp8_all_gather(
    local_hidden: torch.Tensor, cp_size: int, num_tokens: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize locally, gather FP8 bytes and scales, then restore token order.

    The caller passes live sequence rows in eager mode or physical Graph rows.
    Equal physical shard shapes keep collective counts uniform across ranks;
    using the global output count preserves the original quantizer's dispatch.
    """
    from sglang.kernels.ops.memory.interleave_rows_fp8 import interleave_rows_fp8
    from sglang.kernels.ops.quantization.per_token_quant_fp8 import (
        per_token_quant_fp8_with_dispatch,
    )
    from sglang.srt.distributed.device_communicators.pynccl_allocator import (
        use_symmetric_memory,
    )
    from sglang.srt.layers.dp_attention import (
        attn_cp_all_gather_into_tensor,
        is_allocation_symmetric,
    )
    from sglang.srt.runtime_context import get_parallel

    assert local_hidden.is_cuda and local_hidden.dtype == torch.bfloat16
    assert local_hidden.ndim == 2 and local_hidden.is_contiguous()
    assert cp_size == get_parallel().attn_cp_size and cp_size > 1
    rows, width = local_hidden.shape
    assert width > 0 and width % 4 == 0
    assert 0 < num_tokens <= rows * cp_size
    local_q = torch.empty_like(local_hidden, dtype=torch.float8_e4m3fn)
    local_scale = local_hidden.new_empty((rows, 1), dtype=torch.float32)
    per_token_quant_fp8_with_dispatch(
        local_hidden, local_q, local_scale, dispatch_num_tokens=num_tokens
    )
    # Keep the same allocation/communicator contract as the BF16 CP gather.
    with use_symmetric_memory(
        get_parallel().attn_cp_group, disabled=not is_allocation_symmetric()
    ):
        gathered_q = local_q.new_empty((rows * cp_size, width))
        gathered_scale = local_scale.new_empty((rows * cp_size, 1))
    attn_cp_all_gather_into_tensor(
        gathered_q.view(torch.uint8), local_q.view(torch.uint8)
    )
    attn_cp_all_gather_into_tensor(gathered_scale, local_scale)
    return interleave_rows_fp8(gathered_q, gathered_scale, cp_size, num_tokens)


cp_kda_fp8_all_gather.register_fake(_cp_kda_fp8_all_gather_fake)
