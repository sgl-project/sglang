# Temporarily adapted from https://github.com/vllm-project/vllm/blob/main/tests/lora/test_fused_moe_lora_kernel.py, will optimize in future refactor
import random
import sys
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from sglang.kernels.ops.lora.moe import fused_moe_lora_kernel as moe_lora_mod
from sglang.kernels.ops.lora.moe.fused_moe_lora_kernel import fused_moe_lora
from sglang.kernels.ops.lora.moe.moe_lora_align import moe_lora_align_block_size
from sglang.srt.lora.lora_moe_runners import (
    _get_moe_lora_block_config,
    _naive_moe_lora_align_block_size,
)
from sglang.srt.utils import get_device, is_xpu, set_random_seed
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=26, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=35, stage="base-a-jit-kernel-unit", runner_config="amd")

# lora_moe_runners launches both the gate/up and the down delta with
# BLOCK_SIZE_M 64 (also the align block size), shrink BLOCK_SIZE_K and expand
# BLOCK_SIZE_N 64, GROUP_SIZE_M 8, 4 warps, 2 stages and no split-K; shrink N
# and expand K follow the rank (_get_moe_lora_block_config).
BLOCK_SIZE_M = 64


def CEILDIV(x, y):
    return (x + y - 1) // y


def assign_loras_to_tokens(num_tokens: int, num_sequences: int, max_loras: int):
    """Split the tokens into sequences, each on one random LoRA index. Returns
    token_lora_mapping [num_tokens], seg_indptr [num_sequences + 1] and
    req_to_lora [num_sequences]."""
    assert num_sequences > 0 and max_loras > 0
    assert num_tokens >= num_sequences, "num_tokens must be >= num_sequences"

    tokens_per_seq = num_tokens // num_sequences
    remainder = num_tokens % num_sequences

    token_lora_mapping = torch.empty(num_tokens, dtype=torch.int32)
    seg_indptr = [0]
    req_to_lora = []

    start = 0
    for seq_idx in range(num_sequences):
        end = start + tokens_per_seq + (1 if seq_idx < remainder else 0)
        lora_id = random.randint(0, max_loras - 1)
        token_lora_mapping[start:end] = lora_id
        seg_indptr.append(end)
        req_to_lora.append(lora_id)
        start = end

    seg_indptr = torch.tensor(seg_indptr, dtype=torch.int32)
    req_to_lora = torch.tensor(req_to_lora, dtype=torch.int32)

    return token_lora_mapping, seg_indptr, req_to_lora


def assign_experts_to_tokens(num_tokens: int, num_experts: int, top_k_num: int):
    """Pick `top_k_num` distinct experts per token with normalized random
    weights. Returns expert_indices and expert_weights, both
    [num_tokens, top_k_num]."""
    assert top_k_num <= num_experts, "top_k_num must be <= num_experts"

    expert_indices = torch.empty((num_tokens, top_k_num), dtype=torch.int32)
    for i in range(num_tokens):
        expert_indices[i] = torch.randperm(num_experts)[:top_k_num]

    expert_weights = torch.rand((num_tokens, top_k_num), dtype=torch.float32)
    expert_weights = expert_weights / expert_weights.sum(dim=1, keepdim=True)

    return expert_indices, expert_weights


def use_fused_moe_lora_kernel(
    topk_ids,
    topk_weights,
    seg_indptr,
    req_to_lora,
    max_lora_rank,
    top_k_num,
    lora_a_stacked,
    lora_b_stacked,
    hidden_states,
    output,
    max_loras,
    num_experts,
    mul_routed_weight,
    offset: int = 0,
):
    block_size = BLOCK_SIZE_M
    max_num_m_blocks = CEILDIV(
        topk_ids.numel() + num_experts * (block_size - 1), block_size
    )
    max_num_tokens_padded = max_num_m_blocks * block_size
    device = topk_ids.device

    sorted_token_ids = torch.empty(
        (max_loras * max_num_tokens_padded,), dtype=torch.int32, device=device
    )
    expert_ids = torch.empty(
        (max_loras * max_num_m_blocks,), dtype=torch.int32, device=device
    )
    num_tokens_post_padded = torch.empty((max_loras,), dtype=torch.int32, device=device)
    adapter_enabled = torch.ones(max_loras + 1, dtype=torch.int32, device=device)
    lora_ids = torch.arange(max_loras, dtype=torch.int32, device=device)

    # The fused align kernel exists only for CUDA; XPU takes the torch one.
    if is_xpu():
        sorted_token_ids, expert_ids, num_tokens_post_padded = (
            _naive_moe_lora_align_block_size(
                topk_ids,
                seg_indptr,
                req_to_lora,
                num_experts,
                block_size,
                max_loras,
                max_num_tokens_padded,
                max_num_m_blocks,
                adapter_enabled,
                device,
            )
        )
    else:
        moe_lora_align_block_size(
            topk_ids,
            seg_indptr,
            req_to_lora,
            num_experts,
            block_size,
            max_loras,
            max_num_tokens_padded,
            max_num_m_blocks,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            adapter_enabled,
            lora_ids,
            None,  # maybe_expert_map
        )

    blk = _get_moe_lora_block_config(max_lora_rank)
    # (BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K, GROUP_SIZE_M, NUM_WARPS,
    #  NUM_STAGES, SPLIT_K), as lora_moe_runners launches them.
    shrink_tiles = (block_size, blk["shrink_block_size_n"], 64, 8, 4, 2, 1)
    expand_tiles = (block_size, 64, blk["expand_block_size_k"], 8, 4, 2, 1)

    expert_ids = expert_ids.view(max_loras, -1)
    sorted_token_ids = sorted_token_ids.view(max_loras, -1)

    fused_moe_lora(
        output,
        hidden_states,
        lora_a_stacked,
        lora_b_stacked,
        topk_weights,
        sorted_token_ids,
        expert_ids,
        num_tokens_post_padded,
        max_lora_rank,
        top_k_num,
        lora_ids,
        adapter_enabled,
        *shrink_tiles,
        *expand_tiles,
        mul_routed_weight,
        offset=offset,
    )


def use_torch(
    hidden_states,
    token_lora_mapping,
    topk_ids,
    topk_weights,
    lora_a_stacked,
    lora_b_stacked,
    top_k_num,
    mul_routed_weight,
):
    """FP32 per-(token, expert) reference. Slices land side by side in the
    output; a row per (token, expert) pair is the down launch's input."""
    outputs = []
    expanded = hidden_states.shape[0] == topk_ids.shape[0] * top_k_num

    orig_dtype = hidden_states.dtype
    for i in range(topk_ids.shape[0]):
        lora_idx = token_lora_mapping[i]
        tensors = []
        for x in range(top_k_num):
            expert = topk_ids[i, x]
            h_f32 = hidden_states[i * top_k_num + x if expanded else i].to(
                torch.float32
            )
            delta = torch.cat(
                [
                    h_f32
                    @ a[lora_idx, expert].to(torch.float32).T
                    @ b[lora_idx, expert].to(torch.float32).T
                    for a, b in zip(lora_a_stacked, lora_b_stacked)
                ]
            )
            if mul_routed_weight:
                delta = delta * topk_weights[i, x]
            tensors.append(delta.to(orig_dtype))
        outputs.append(torch.stack(tensors, dim=0))
    return torch.stack(outputs, dim=0)


# The two production launches, each at the three rank tiles (16 / 32 / 64 select
# distinct shrink-N and expand-K): the gated gate/up delta reads one row per
# token and writes the gate and up slices without the routed weight; the down
# delta reads one row per (token, expert) pair and applies it. Dtype, top-k and
# slot count alternate so each launch sees both values of each.
CASES = [
    pytest.param("gate_up", 16, torch.bfloat16, 6, 4, id="gate_up-r16-bf16"),
    pytest.param("down", 16, torch.float16, 12, 16, id="down-r16-fp16"),
    pytest.param("gate_up", 32, torch.float16, 12, 16, id="gate_up-r32-fp16"),
    pytest.param("down", 32, torch.bfloat16, 6, 4, id="down-r32-bf16"),
    pytest.param("gate_up", 64, torch.bfloat16, 12, 4, id="gate_up-r64-bf16"),
    pytest.param("down", 64, torch.float16, 6, 16, id="down-r64-fp16"),
]


@pytest.mark.parametrize(
    ("launch", "max_lora_rank", "dtype", "top_k_num", "max_loras"), CASES
)
def test_fused_moe_lora_kernel(launch, max_lora_rank, dtype, top_k_num, max_loras):
    device = get_device(0)
    torch.set_default_device(device)
    set_random_seed(42)
    num_tokens, num_sequences, num_experts, N, K = 100, 10, 64, 1408, 2048
    topk_ids, topk_weights = assign_experts_to_tokens(
        num_tokens, num_experts, top_k_num
    )
    token_lora_mapping, seg_indptr, req_to_lora = assign_loras_to_tokens(
        num_tokens, num_sequences, max_loras
    )
    topk_ids = topk_ids.to(device)
    topk_weights = topk_weights.to(device)
    token_lora_mapping = token_lora_mapping.to(device)
    seg_indptr = seg_indptr.to(device)
    req_to_lora = req_to_lora.to(device)

    r = max_lora_rank
    if launch == "gate_up":
        # Gate and up are views into one fused buffer, as the pool lays them out.
        gate_up_a = torch.rand((max_loras, num_experts, 2 * r, K), dtype=dtype)
        gate_up_b = torch.rand((max_loras, num_experts, 2 * N, r), dtype=dtype)
        lora_a_stacked = [gate_up_a[:, :, :r], gate_up_a[:, :, r:]]
        lora_b_stacked = [gate_up_b[:, :, :N], gate_up_b[:, :, N:]]
        hidden_states = torch.rand((num_tokens, K), dtype=dtype)
        mul_routed_weight = False
    else:
        lora_a_stacked = [torch.rand((max_loras, num_experts, r, K), dtype=dtype)]
        lora_b_stacked = [torch.rand((max_loras, num_experts, N, r), dtype=dtype)]
        hidden_states = torch.rand((num_tokens * top_k_num, K), dtype=dtype)
        mul_routed_weight = True

    output = torch.zeros(
        (num_tokens, top_k_num, len(lora_b_stacked) * N), dtype=dtype, device=device
    )

    use_fused_moe_lora_kernel(
        topk_ids,
        topk_weights,
        seg_indptr,
        req_to_lora,
        max_lora_rank,
        top_k_num,
        lora_a_stacked,
        lora_b_stacked,
        hidden_states,
        output,
        max_loras,
        num_experts,
        mul_routed_weight=mul_routed_weight,
    )
    output2 = use_torch(
        hidden_states,
        token_lora_mapping,
        topk_ids,
        topk_weights,
        lora_a_stacked,
        lora_b_stacked,
        top_k_num,
        mul_routed_weight=mul_routed_weight,
    )

    torch.testing.assert_close(output, output2, atol=1e-2, rtol=1e-2)


@pytest.mark.parametrize("launch", ["gate_up", "down"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_direct_add_preserves_nonzero_init_and_guard_columns(launch, dtype):
    device = get_device()
    set_random_seed(42)
    torch.set_default_device(device)
    num_tokens, num_sequences, max_loras, num_experts, top_k_num = 32, 4, 2, 8, 2
    max_lora_rank, N, K, offset, trail = 16, 128, 128, 16, 8

    topk_ids, topk_weights = assign_experts_to_tokens(
        num_tokens, num_experts, top_k_num
    )
    _, seg_indptr, req_to_lora = assign_loras_to_tokens(
        num_tokens, num_sequences, max_loras
    )
    topk_ids, topk_weights = topk_ids.to(device), topk_weights.to(device)
    seg_indptr, req_to_lora = seg_indptr.to(device), req_to_lora.to(device)

    r = max_lora_rank
    if launch == "gate_up":
        gate_up_a = torch.rand((max_loras, num_experts, 2 * r, K), dtype=dtype)
        gate_up_b = torch.rand((max_loras, num_experts, 2 * N, r), dtype=dtype)
        lora_a_stacked = [gate_up_a[:, :, :r], gate_up_a[:, :, r:]]
        lora_b_stacked = [gate_up_b[:, :, :N], gate_up_b[:, :, N:]]
        hidden_states = torch.rand((num_tokens, K), dtype=dtype)
        mul_routed_weight = False
    else:
        lora_a_stacked = [torch.rand((max_loras, num_experts, r, K), dtype=dtype)]
        lora_b_stacked = [torch.rand((max_loras, num_experts, N, r), dtype=dtype)]
        hidden_states = torch.rand((num_tokens * top_k_num, K), dtype=dtype)
        mul_routed_weight = True

    width = len(lora_b_stacked) * N
    output = torch.randn(
        (num_tokens, top_k_num, offset + width + trail), dtype=dtype, device=device
    )
    expected = output.clone()
    zero_output = torch.zeros_like(output)

    use_fused_moe_lora_kernel(
        topk_ids,
        topk_weights,
        seg_indptr,
        req_to_lora,
        max_lora_rank,
        top_k_num,
        lora_a_stacked,
        lora_b_stacked,
        hidden_states,
        output,
        max_loras,
        num_experts,
        mul_routed_weight=mul_routed_weight,
        offset=offset,
    )
    use_fused_moe_lora_kernel(
        topk_ids,
        topk_weights,
        seg_indptr,
        req_to_lora,
        max_lora_rank,
        top_k_num,
        lora_a_stacked,
        lora_b_stacked,
        hidden_states,
        zero_output,
        max_loras,
        num_experts,
        mul_routed_weight=mul_routed_weight,
        offset=offset,
    )
    expected[:, :, offset : offset + width] += zero_output[
        :, :, offset : offset + width
    ]

    assert torch.equal(output[:, :, :offset], expected[:, :, :offset])
    assert torch.equal(output[:, :, offset + width :], expected[:, :, offset + width :])
    assert torch.equal(
        output[:, :, offset : offset + width],
        expected[:, :, offset : offset + width],
    )


@pytest.mark.parametrize("split_k,shared", [(1, False), (2, False), (1, True)])
def test_shrink_scratch(split_k, shared):
    # Two slices, one valid row, one invalid expert and one disabled adapter.
    with torch.device(get_device()):
        x = torch.ones(3, 128, dtype=torch.float16)
        a = torch.ones(2, 1, 16, 128, dtype=x.dtype)
        b = torch.ones(2, 1, 64, 16, dtype=x.dtype)
        out = torch.full((3, 1, 128), 8.0, dtype=x.dtype)
        ids = torch.full((2, 128), 3, dtype=torch.int32)
        ids[0, 0], ids[0, 64], ids[1, 0] = 0, 1, 2
        experts = torch.tensor([[0, -1], [0, -1]], dtype=torch.int32)
        counts = torch.tensor([128, 64], dtype=torch.int32)
        enabled = torch.tensor([1, 0], dtype=torch.int32)
        adapters = torch.arange(2, dtype=torch.int32)
        weights = torch.ones(3, 1)
        dirty = torch.full((2, 3, 1, 16), float("nan"), dtype=x.dtype)
    with mock.patch.object(moe_lora_mod, "torch", wraps=torch) as ops:
        ops.uint64 = torch.uint64
        ops.empty.return_value = dirty
        fused_moe_lora(
            out,
            x,
            [a, a * 2],
            [b, b],
            weights,
            ids,
            experts,
            counts,
            16,
            1,
            adapters,
            enabled,
            *(64, 16, 64, 8, 4, 2, split_k),
            *(64, 64, 16, 8, 4, 2, 1),
            shared_outer=shared,
        )
    assert ops.empty.called == (split_k == 1 and not shared)
    torch.testing.assert_close(out[0, :, :64], torch.full_like(out[0, :, :64], 2056))
    torch.testing.assert_close(out[0, :, 64:], torch.full_like(out[0, :, 64:], 4104))
    torch.testing.assert_close(out[1:], torch.full_like(out[1:], 8))


@pytest.mark.parametrize("supports_pdl", [False, True])
def test_expand_preserves_pdl_launch_flags(supports_pdl):
    captured = {}

    def fake_launch(*args, **kwargs):
        captured["USE_GDC"] = kwargs["USE_GDC"]
        captured["launch_pdl"] = kwargs["launch_pdl"]
        captured["ADD_TO_OUTPUT"] = kwargs["ADD_TO_OUTPUT"]

    fake_kernel = mock.MagicMock()
    fake_kernel.__getitem__.return_value = fake_launch

    M, top_k_num, max_loras, num_experts, r, N = 4, 2, 1, 2, 16, 64
    output = torch.zeros((M, top_k_num, N), dtype=torch.bfloat16)
    a_cache = torch.zeros((1, M, top_k_num, r), dtype=torch.bfloat16)
    lora_b = [torch.zeros((max_loras, num_experts, N, r), dtype=torch.bfloat16)]
    topk_weights = torch.ones((M, top_k_num), dtype=torch.float32)
    sorted_token_ids = torch.zeros((max_loras, 64), dtype=torch.int32)
    expert_ids = torch.zeros((max_loras, 1), dtype=torch.int32)
    num_tokens_post_padded = torch.full((max_loras,), 64, dtype=torch.int32)
    lora_ids = torch.zeros((max_loras,), dtype=torch.int32)
    adapter_enabled = torch.ones((max_loras,), dtype=torch.int32)

    with (
        mock.patch.object(
            moe_lora_mod,
            "current_arch",
            return_value=SimpleNamespace(supports_pdl=supports_pdl),
        ),
        mock.patch.object(moe_lora_mod, "_get_ptr", return_value=torch.zeros(1)),
        mock.patch.object(moe_lora_mod, "_fused_moe_lora_kernel", fake_kernel),
    ):
        moe_lora_mod._fused_moe_lora_expand(
            output,
            a_cache,
            lora_b,
            topk_weights,
            sorted_token_ids,
            expert_ids,
            num_tokens_post_padded,
            top_k_num,
            lora_ids,
            adapter_enabled,
            output.device,
            N,
            M,
            64,
            r,
            M * top_k_num,
            num_experts,
            1,
            r,
            N,
            64,
            64,
            16,
            8,
            4,
            2,
            1,
            False,
            0,
        )

    assert captured == {
        "USE_GDC": supports_pdl,
        "launch_pdl": supports_pdl,
        "ADD_TO_OUTPUT": True,
    }


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
