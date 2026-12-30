# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=12, stage="base-b", runner_config="1-gpu-small")
register_amd_ci(est_time=25, suite="base-b-test-1-gpu-small-amd")

# Adapted from https://github.com/vllm-project/vllm/blob/main/tests/kernels/mamba/test_causal_conv1d.py


from typing import Optional
from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F
from einops import rearrange

from sglang.kernels.fused_op import BaseFusedOp
from sglang.kernels.ops.mamba import causal_conv1d_triton
from sglang.kernels.ops.mamba.causal_conv1d_triton import (
    _CAUSAL_CONV1D_OP,
    PAD_SLOT_ID,
    CausalConv1dOp,
    _causal_conv1d_fn_triton,
    _causal_conv1d_fwd_kernel,
    _flydsl_causal_conv1d,
    causal_conv1d_fn,
    causal_conv1d_update,
)
from sglang.kernels.spec import KernelBackend, PlatformInfo
from sglang.srt.utils import get_device
from sglang.test.test_utils import empty_gpu_cache


def causal_conv1d_ref(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    initial_states: Optional[torch.Tensor] = None,
    return_final_states: bool = False,
    final_states_out: Optional[torch.Tensor] = None,
    activation: Optional[str] = "silu",
):
    """
    x: (batch, dim, seqlen)
    weight: (dim, width)
    bias: (dim,)
    initial_states: (batch, dim, width - 1)
    final_states_out: (batch, dim, width - 1)

    out: (batch, dim, seqlen)
    """
    if activation not in [None, "silu", "swish"]:
        raise NotImplementedError("activation must be None, silu, or swish")
    dtype_in = x.dtype
    x = x.to(weight.dtype)
    seqlen = x.shape[-1]
    dim, width = weight.shape
    if initial_states is None:
        out = F.conv1d(x, weight.unsqueeze(1), bias, padding=width - 1, groups=dim)
    else:
        x = torch.cat([initial_states, x], dim=-1)
        out = F.conv1d(x, weight.unsqueeze(1), bias, padding=0, groups=dim)
    out = out[..., :seqlen]
    if return_final_states:
        final_states = F.pad(x, (width - 1 - x.shape[-1], 0)).to(
            dtype_in
        )  # (batch, dim, width - 1)
        if final_states_out is not None:
            final_states_out.copy_(final_states)
        else:
            final_states_out = final_states
    out = (out if activation is None else F.silu(out)).to(dtype=dtype_in)
    return (out, None) if not return_final_states else (out, final_states_out)


def causal_conv1d_update_ref(
    x, conv_state, weight, bias=None, activation=None, cache_seqlens=None
):
    """
    x: (batch, dim) or (batch, dim, seqlen)
    conv_state: (batch, dim, state_len), where state_len >= width - 1
    weight: (dim, width)
    bias: (dim,)
    cache_seqlens: (batch,), dtype int32.
        If not None, the conv_state is treated as a circular buffer.
        The conv_state will be updated by copying x to the
        conv_state starting at the index
        @cache_seqlens % state_len before performing the convolution.

    out: (batch, dim) or (batch, dim, seqlen)
    """
    if activation not in [None, "silu", "swish"]:
        raise NotImplementedError("activation must be None, silu, or swish")
    dtype_in = x.dtype
    unsqueeze = x.dim() == 2
    if unsqueeze:
        x = x.unsqueeze(-1)
    batch, dim, seqlen = x.shape
    width = weight.shape[1]
    state_len = conv_state.shape[-1]
    assert conv_state.shape == (batch, dim, state_len)
    assert weight.shape == (dim, width)
    if cache_seqlens is None:
        x_new = torch.cat([conv_state, x], dim=-1).to(
            weight.dtype
        )  # (batch, dim, state_len + seqlen)
        conv_state.copy_(x_new[:, :, -state_len:])
    else:
        width_idx = torch.arange(
            -(width - 1), 0, dtype=torch.long, device=x.device
        ).unsqueeze(0) + cache_seqlens.unsqueeze(1)
        width_idx = (
            torch.remainder(width_idx, state_len).unsqueeze(1).expand(-1, dim, -1)
        )
        x_new = torch.cat([conv_state.gather(2, width_idx), x], dim=-1).to(weight.dtype)
        copy_idx = torch.arange(seqlen, dtype=torch.long, device=x.device).unsqueeze(
            0
        ) + cache_seqlens.unsqueeze(1)
        copy_idx = torch.remainder(copy_idx, state_len).unsqueeze(1).expand(-1, dim, -1)
        conv_state.scatter_(2, copy_idx, x)
    out = F.conv1d(x_new, weight.unsqueeze(1), bias, padding=0, groups=dim)[
        :, :, -seqlen:
    ]
    if unsqueeze:
        out = out.squeeze(-1)
    return (out if activation is None else F.silu(out)).to(dtype=dtype_in)


def test_causal_conv1d_branches_from_cloned_query_state():
    device = get_device()
    dtype = torch.bfloat16
    torch.manual_seed(7)
    dim, width = 96, 4
    item_lens = [2, 5, 7]
    total_tokens = sum(item_lens)

    source_state = torch.randn(1, dim, width - 1, device=device, dtype=dtype)
    source_state_before = source_state.clone()
    branch_states = source_state.expand(len(item_lens), -1, -1).contiguous().clone()
    x = torch.randn(dim, total_tokens, device=device, dtype=dtype)
    weight = torch.randn(dim, width, device=device, dtype=dtype)
    bias = torch.randn(dim, device=device, dtype=dtype)
    query_start_loc = torch.tensor(
        [0, *torch.tensor(item_lens).cumsum(0).tolist()],
        dtype=torch.int32,
        device=device,
    )
    cache_indices = torch.arange(len(item_lens), dtype=torch.int32, device=device)

    actual = causal_conv1d_fn(
        x,
        weight,
        bias=bias,
        conv_states=branch_states,
        query_start_loc=query_start_loc,
        seq_lens_cpu=torch.tensor(item_lens),
        cache_indices=cache_indices,
        has_initial_state=torch.ones(len(item_lens), dtype=torch.bool, device=device),
        activation="silu",
        pad_slot_id=PAD_SLOT_ID,
    )

    expected_outputs = []
    expected_states = []
    for item in torch.split(x, item_lens, dim=-1):
        item_output, item_state = causal_conv1d_ref(
            item.unsqueeze(0),
            weight,
            bias,
            initial_states=source_state,
            return_final_states=True,
            activation="silu",
        )
        expected_outputs.append(item_output.squeeze(0))
        expected_states.append(item_state.squeeze(0))

    torch.testing.assert_close(
        actual, torch.cat(expected_outputs, dim=-1), atol=5e-2, rtol=1e-2
    )
    torch.testing.assert_close(
        branch_states, torch.stack(expected_states), atol=5e-2, rtol=1e-2
    )
    assert torch.equal(source_state, source_state_before)


@pytest.mark.parametrize("itype", [torch.bfloat16, torch.float])
@pytest.mark.parametrize("silu_activation", [True])
@pytest.mark.parametrize("has_bias", [True])
def causal_conv1d_opcheck_fn(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor] = None,
    cu_seq_len: Optional[torch.Tensor] = None,
    cache_indices: Optional[torch.Tensor] = None,
    has_initial_state: Optional[torch.Tensor] = None,
    conv_states: Optional[torch.Tensor] = None,
    activation: Optional[str] = "silu",
    pad_slot_id: int = PAD_SLOT_ID,
):
    """
    x: (batch, dim, seqlen)
    weight: (dim, width)
    bias: (dim,)
    seq_idx: (batch, seqlen)
    initial_states: (batch, dim, width - 1)
    final_states_out: (batch, dim, width - 1), to be written to
    activation: either None or "silu" or "swish"

    out: (batch, dim, seqlen)
    """
    if activation not in [None, "silu", "swish"]:
        raise NotImplementedError("activation must be None, silu, or swish")
    if x.stride(-1) != 1:
        x = x.contiguous()
    bias = bias.contiguous() if bias is not None else None


@pytest.mark.parametrize("itype", [torch.bfloat16])
@pytest.mark.parametrize("silu_activation", [False, True])
@pytest.mark.parametrize("has_bias", [False, True])
@pytest.mark.parametrize("seqlen", [1])
@pytest.mark.parametrize("width", [4])
@pytest.mark.parametrize("dim", [2048, 2048 + 16, 4096])
def test_causal_conv1d_update(dim, width, seqlen, has_bias, silu_activation, itype):

    device = get_device()
    rtol, atol = (3e-4, 1e-3) if itype == torch.float32 else (3e-3, 5e-3)
    if itype == torch.bfloat16:
        rtol, atol = 1e-2, 5e-2
    # set seed
    torch.manual_seed(0)
    batch = 2
    x = torch.randn(batch, dim, seqlen, device=device, dtype=itype)
    x_ref = x.clone()
    conv_state = torch.randn(batch, dim, width - 1, device=device, dtype=itype)

    weight = torch.randn(dim, width, device=device, dtype=itype)
    bias = torch.randn(dim, device=device, dtype=itype) if has_bias else None
    conv_state_ref = conv_state.detach().clone()
    activation = None if not silu_activation else "silu"
    out = causal_conv1d_update(x, conv_state, weight, bias, activation=activation)
    out_ref = causal_conv1d_update_ref(
        x_ref, conv_state_ref, weight, bias, activation=activation
    )

    assert torch.equal(conv_state, conv_state_ref)
    assert torch.allclose(out, out_ref, rtol=rtol, atol=atol)


@pytest.mark.parametrize("itype", [torch.float32, torch.float16, torch.bfloat16])
@pytest.mark.parametrize("silu_activation", [False, True])
@pytest.mark.parametrize("has_bias", [False, True])
@pytest.mark.parametrize("seqlen", [1, 3])
@pytest.mark.parametrize("width", [3, 4])
@pytest.mark.parametrize("dim", [2048 + 16, 4096])
# tests correctness in case subset of the sequences are padded
@pytest.mark.parametrize("with_padding", [True, False])
@pytest.mark.parametrize("batch_size", [3])
def test_causal_conv1d_update_with_batch_gather(
    batch_size, with_padding, dim, width, seqlen, has_bias, silu_activation, itype
):

    device = get_device()
    rtol, atol = (3e-4, 1e-3) if itype == torch.float32 else (3e-3, 5e-3)
    if itype == torch.bfloat16:
        rtol, atol = 1e-2, 5e-2

    # set seed
    torch.manual_seed(0)

    padding = 5 if with_padding else 0
    padded_batch_size = batch_size + padding
    # total_entries = number of cache line
    total_entries = 10 * batch_size

    # x will be (batch, dim, seqlen) with contiguous along dim-axis
    x = torch.randn(
        padded_batch_size, seqlen, dim, device=device, dtype=itype
    ).transpose(1, 2)

    x_ref = x.clone()

    conv_state_indices = torch.randperm(total_entries)[:batch_size].to(
        dtype=torch.int32, device=device
    )
    unused_states_bool = torch.ones(total_entries, dtype=torch.bool, device=device)
    unused_states_bool[conv_state_indices] = False
    padded_state_indices = torch.concat(
        [
            conv_state_indices,
            torch.as_tensor([PAD_SLOT_ID] * padding, dtype=torch.int32, device=device),
        ],
        dim=0,
    )

    # conv_state will be (cache_lines, dim, state_len)
    # with contiguous along dim-axis
    conv_state = torch.randn(
        total_entries, width - 1, dim, device=device, dtype=itype
    ).transpose(1, 2)

    conv_state_for_padding_test = conv_state.clone()

    weight = torch.randn(dim, width, device=device, dtype=itype)
    bias = torch.randn(dim, device=device, dtype=itype) if has_bias else None
    conv_state_ref = conv_state[conv_state_indices, :].detach().clone()
    activation = None if not silu_activation else "silu"

    out = causal_conv1d_update(
        x,
        conv_state,
        weight,
        bias,
        activation=activation,
        conv_state_indices=padded_state_indices,
        pad_slot_id=PAD_SLOT_ID,
    )
    out_ref = causal_conv1d_update_ref(
        x_ref[:batch_size], conv_state_ref, weight, bias, activation=activation
    )

    assert torch.equal(conv_state[conv_state_indices, :], conv_state_ref)
    assert torch.equal(
        conv_state[unused_states_bool], conv_state_for_padding_test[unused_states_bool]
    )
    assert torch.allclose(out[:batch_size], out_ref, rtol=rtol, atol=atol)


@pytest.mark.parametrize("itype", [torch.bfloat16])
@pytest.mark.parametrize("silu_activation", [True])
@pytest.mark.parametrize("has_bias", [True])
@pytest.mark.parametrize("width", [2, 3, 4, 5])
@pytest.mark.parametrize("seqlen", [8, 30, 249, 2049, 4096])
@pytest.mark.parametrize("dim", [64, 4096])
@pytest.mark.parametrize("with_padding", [True, False])
@pytest.mark.parametrize("batch", [4, 10])
def test_causal_conv1d_varlen(
    batch, with_padding, dim, seqlen, width, has_bias, silu_activation, itype
):

    device = get_device()
    empty_gpu_cache()
    rtol, atol = (3e-4, 1e-3) if itype == torch.float32 else (3e-3, 5e-3)
    if itype == torch.bfloat16:
        rtol, atol = 1e-2, 5e-2
    # set seed
    torch.manual_seed(0)
    seqlens = []
    batch_size = batch
    padding = 3 if with_padding else 0
    padded_batch_size = batch_size + padding
    nsplits = padded_batch_size - 1

    eos_pos = torch.randperm(seqlen - 1)[:nsplits].sort().values

    seqlens.append(
        torch.diff(
            torch.cat([torch.tensor([-1]), eos_pos, torch.tensor([seqlen - 1])])
        ).tolist()
    )
    assert sum(seqlens[-1]) == seqlen
    assert all(s > 0 for s in seqlens[-1])

    total_entries = batch_size * 10
    cumsum = torch.cumsum(torch.tensor(seqlens[0]), dim=0).to(torch.int32)
    cumsum = torch.concat([torch.tensor([0], dtype=torch.int32), cumsum], dim=0)
    x = rearrange(
        torch.randn(1, seqlen, 4096 + dim + 64, device=device, dtype=itype),
        "b s d -> b d s",
    )[:, 4096 : 4096 + dim, :]

    weight = torch.randn(dim, width, device=device, dtype=itype)

    bias = torch.randn(dim, device=device, dtype=itype) if has_bias else None
    x_ref = x.clone()
    weight_ref = weight.clone()
    bias_ref = bias.clone() if bias is not None else None
    activation = None if not silu_activation else "silu"
    final_states = torch.randn(
        total_entries, width - 1, dim, device=x.device, dtype=x.dtype
    ).transpose(1, 2)
    final_states_ref = final_states.clone()
    has_initial_states = torch.randint(
        0, 2, (cumsum.shape[0] - 1,), dtype=torch.bool, device=x.device
    )
    state_indices = torch.randperm(total_entries, dtype=torch.int32, device=x.device)[
        :batch_size
    ]
    padded_state_indices = torch.concat(
        [
            state_indices,
            torch.as_tensor([PAD_SLOT_ID] * padding, dtype=torch.int32, device=device),
        ],
        dim=-1,
    )
    out = causal_conv1d_fn(
        x.squeeze(0),
        weight,
        bias=bias,
        conv_states=final_states,
        query_start_loc=cumsum.to(get_device()),
        seq_lens_cpu=torch.tensor(seqlens[0]),
        cache_indices=padded_state_indices,
        has_initial_state=has_initial_states,
        activation=activation,
        pad_slot_id=PAD_SLOT_ID,
    )

    out_ref = []
    out_ref_b = []

    splits = [torch.split(var, seqlens[0], dim=-1) for var in (x_ref)]
    for i in range(len(seqlens[0])):
        x_s = [v[i].unsqueeze(0) for v in splits][0]
        if padded_state_indices[i] == PAD_SLOT_ID:
            continue
        out_ref_b.append(
            causal_conv1d_ref(
                x_s,
                weight_ref,
                bias_ref,
                activation=activation,
                return_final_states=True,
                final_states_out=final_states_ref[padded_state_indices[i]].unsqueeze(0),
                initial_states=(
                    final_states_ref[padded_state_indices[i]].unsqueeze(0)
                    if has_initial_states[i]
                    else None
                ),
            )
        )
    out_ref.append(torch.cat([t[0] for t in out_ref_b], dim=2))
    out_ref_tensor = torch.cat(out_ref, dim=0)

    assert torch.allclose(
        final_states[state_indices],
        final_states_ref[state_indices],
        rtol=rtol,
        atol=atol,
    )
    unpadded_out = out[:, : out_ref_tensor.shape[-1]]
    assert torch.allclose(unpadded_out, out_ref_tensor, rtol=rtol, atol=atol)


def test_causal_conv1d_varlen_mixed_input_and_state_dtype():
    """Initial states may be bf16 even when the current hidden states are fp16."""
    device = get_device()
    torch.manual_seed(0)
    dim, width = 64, 4
    seqlens = [7, 9]
    query_start_loc = torch.tensor([0, 7, 16], dtype=torch.int32, device=device)
    x = torch.randn(dim, sum(seqlens), dtype=torch.float16, device=device)
    weight = torch.randn(dim, width, dtype=torch.float16, device=device)
    bias = torch.randn(dim, dtype=torch.float16, device=device)

    conv_states = torch.randn(
        4, width - 1, dim, dtype=torch.bfloat16, device=device
    ).transpose(1, 2)
    conv_states_ref = conv_states.clone()
    cache_indices = torch.tensor([1, 3], dtype=torch.int32, device=device)
    has_initial_state = torch.tensor([True, False], dtype=torch.bool, device=device)

    out = causal_conv1d_fn(
        x,
        weight,
        bias=bias,
        conv_states=conv_states,
        query_start_loc=query_start_loc,
        seq_lens_cpu=torch.tensor(seqlens),
        cache_indices=cache_indices,
        has_initial_state=has_initial_state,
        activation="silu",
    )

    expected = []
    offset = 0
    for i, seqlen in enumerate(seqlens):
        state_idx = cache_indices[i]
        x_i = x[:, offset : offset + seqlen].unsqueeze(0)
        initial_state = (
            conv_states_ref[state_idx].unsqueeze(0).to(x.dtype)
            if has_initial_state[i]
            else None
        )
        out_i, _ = causal_conv1d_ref(
            x_i,
            weight,
            bias,
            initial_states=initial_state,
            return_final_states=True,
            final_states_out=conv_states_ref[state_idx].unsqueeze(0),
            activation="silu",
        )
        expected.append(out_i.squeeze(0))
        offset += seqlen

    torch.testing.assert_close(out, torch.cat(expected, dim=-1), rtol=1e-2, atol=5e-2)
    torch.testing.assert_close(conv_states, conv_states_ref, rtol=1e-2, atol=5e-2)


def test_causal_conv1d_varlen_compiles_once_across_row_and_token_counts():
    """The conv-state rows and the tokens differ from batch to batch; prefill must
    reuse one compiled kernel rather than compile per count."""
    device = get_device()
    torch.manual_seed(0)
    dim, width = 64, 4
    weight = torch.randn(dim, width, device=device, dtype=torch.bfloat16)
    has_initial_state = torch.ones(1, dtype=torch.bool, device=device)

    def run(num_rows, seqlen):
        # Part of a wider token-major projection, as the GDN prefill passes it.
        x = torch.randn(seqlen, dim + 8, device=device, dtype=torch.bfloat16)[:, :dim].T
        conv_states = torch.randn(
            num_rows, width - 1, dim, device=device, dtype=torch.bfloat16
        ).transpose(1, 2)
        causal_conv1d_fn(
            x,
            weight,
            bias=None,
            conv_states=conv_states,
            query_start_loc=torch.tensor([0, seqlen], dtype=torch.int32, device=device),
            seq_lens_cpu=[seqlen],
            cache_indices=torch.tensor(
                [num_rows - 1], dtype=torch.int32, device=device
            ),
            has_initial_state=has_initial_state,
            activation="silu",
        )

    def num_compiled():
        # Each per-device entry of Triton's JIT cache starts with its kernel cache.
        return sum(
            len(caches[0])
            for caches in _causal_conv1d_fwd_kernel.device_caches.values()
        )

    run(1, 2)
    compiled = num_compiled()
    # 1 and 16 cross Triton's default ==1 and divisible-by-16 int specializations.
    for num_rows in range(2, 18):
        run(num_rows, 2)
    for seqlen in (1, 16, 17):
        run(2, seqlen)
    assert num_compiled() == compiled


@pytest.mark.parametrize("itype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize(
    "seqlen, case",
    [
        # T + 2 window columns pad to tiles of 4, 8, 16 and 32; T = 3 is odd.
        (2, "plain"),
        (3, "plain"),
        (8, "plain"),
        (16, "plain"),
        # Row i's prior state starts num_accept_tokens[i] - 1 columns in.
        (4, "accept_offset"),
        # MambaPool's window axis 0: a [T + K - 2, dim] row, seen transposed.
        (4, "window_axis_0"),
    ],
)
@pytest.mark.parametrize("with_padding", [True, False])
def test_causal_conv1d_update_dedup_window_matches_per_token(
    with_padding, case, seqlen, itype
):
    """The deduplicated verify window is written as one tile; it must hold the
    same bytes as the per-token stores into a dense window and leave the slots of
    padded rows untouched."""
    device = get_device()
    torch.manual_seed(0)
    # dim is not a multiple of the 256-channel block, so the last block is partial.
    batch, dim, width, num_slots = 6, 1000, 4, 16
    # Verify tokens are token-major, as in the GDN and Mamba verify reshape.
    x = torch.randn(batch, seqlen, dim, device=device, dtype=itype).transpose(1, 2)
    weight = torch.randn(dim, width, device=device, dtype=itype)
    bias = torch.randn(dim, device=device, dtype=itype)
    num_accept_tokens = None
    state_len = width - 1
    if case == "accept_offset":
        num_accept_tokens = torch.randint(
            1, seqlen + 1, (batch,), device=device, dtype=torch.int32
        )
        state_len += seqlen - 1
    conv_state = torch.randn(num_slots, dim, state_len, device=device, dtype=itype)
    slots = torch.randperm(num_slots, device=device)[: 2 * batch].to(torch.int32)
    conv_state_indices, window_indices = slots[:batch].clone(), slots[batch:]
    if with_padding:
        conv_state_indices[0] = conv_state_indices[-1] = PAD_SLOT_ID
    real = conv_state_indices != PAD_SLOT_ID

    # MambaPool._allocate_deduplicated_conv_window: one row of T + K - 2 columns
    # per slot and channel, viewed as [T, dim, K - 1] windows with step stride ==
    # window stride.
    num_cols = seqlen + width - 2
    if case == "window_axis_0":
        shared = torch.randn(num_slots, num_cols, dim, device=device, dtype=itype)
        col_stride, dim_stride = shared.stride(1), shared.stride(2)
    else:
        shared = torch.randn(num_slots, dim, num_cols, device=device, dtype=itype)
        dim_stride, col_stride = shared.stride(1), shared.stride(2)
    dedup = shared.as_strided(
        (num_slots, seqlen, dim, width - 1),
        (shared.stride(0), col_stride, dim_stride, col_stride),
    )
    dense = torch.randn(num_slots, seqlen, dim, width - 1, device=device, dtype=itype)
    shared_before, dense_before = shared.clone(), dense.clone()

    def run(window):
        state = conv_state.clone()
        out = causal_conv1d_update(
            x,
            state,
            weight,
            bias,
            activation="silu",
            conv_state_indices=conv_state_indices,
            num_accept_tokens=num_accept_tokens,
            intermediate_conv_window=window,
            intermediate_state_indices=window_indices,
            pad_slot_id=PAD_SLOT_ID,
        )
        return out, state

    out_tile, state_tile = run(dedup)
    out_ref, state_ref = run(dense)

    # Each real row's shared window row is [state[o + 1], state[o + 2], x_0, ...,
    # x_{T-1}] with o = num_accept_tokens - 1 (0 without num_accept_tokens).
    offset = torch.zeros(batch, dtype=torch.long, device=device)
    if num_accept_tokens is not None:
        offset = num_accept_tokens.long() - 1
    prior_cols = offset[real, None] + torch.arange(1, width - 1, device=device)
    prior = conv_state[conv_state_indices[real].long()].gather(
        2, prior_cols[:, None, :].expand(-1, dim, -1)
    )
    rows = torch.cat([prior, x[real]], dim=-1)
    written = window_indices[real].long()
    expected_shared = shared_before.clone()
    expected_shared[written] = rows.transpose(1, 2) if case == "window_axis_0" else rows
    expected_dense = dense_before.clone()
    expected_dense[written] = rows.unfold(-1, width - 1, 1).transpose(1, 2)

    # Windows and conv states are copies, so they must match bitwise.
    assert torch.equal(shared, expected_shared)
    assert torch.equal(dense, expected_dense)
    assert torch.equal(dedup[written], dense[written])
    assert torch.equal(state_tile, state_ref)
    rtol, atol = (3e-4, 1e-3) if itype == torch.float32 else (1e-2, 5e-2)
    torch.testing.assert_close(out_tile[real], out_ref[real], rtol=rtol, atol=atol)


@pytest.mark.parametrize("window_axis_first", [False, True])
def test_causal_conv1d_update_window_in_request_entry(window_axis_first):
    """A verify window that is one part of a multi-part, multi-layer request
    entry is written at arbitrary rows exactly as a contiguous window; a padded
    row, whose window row is the row-0 sink, writes nothing."""
    from sglang.srt.mem_cache.kv.decl import TensorPartDecl
    from sglang.srt.mem_cache.kv.layout.parts import TensorEntryLayout

    device = get_device()
    torch.manual_seed(0)
    itype = torch.bfloat16
    batch, seqlen, dim, width, num_slots, units, layer = 4, 4, 1000, 4, 16, 7, 1
    x = torch.randn(batch, seqlen, dim, device=device, dtype=itype).transpose(1, 2)
    weight = torch.randn(dim, width, device=device, dtype=itype)
    bias = torch.randn(dim, device=device, dtype=itype)
    conv_state = torch.randn(num_slots, dim, width - 1, device=device, dtype=itype)
    conv_state_indices = torch.tensor([5, PAD_SLOT_ID, 2, 9], device=device).int()
    rows = torch.tensor([6, 0, 1, 3], device=device, dtype=torch.int32)

    # KDA keeps its window as [T, K - 1, dim] and hands the kernel a transpose.
    window_shape = (width - 1, dim) if window_axis_first else (dim, width - 1)
    layout = TensorEntryLayout(
        (
            TensorPartDecl(
                name="ssm",
                shape=(seqlen, 2, 8, 8),
                dtype=torch.float32,
                layer_ids=(0, 1),
            ),
            TensorPartDecl(
                name="window",
                shape=(seqlen, *window_shape),
                dtype=itype,
                layer_ids=(0, 1),
            ),
        )
    )
    raw = torch.randint(
        0, 256, (units * layout.entry_bytes,), device=device, dtype=torch.uint8
    )
    part = layout.views(raw, units)["window"][layer]
    window = part.transpose(-1, -2) if window_axis_first else part
    dense = torch.zeros(units, seqlen, dim, width - 1, device=device, dtype=itype)
    raw_before = raw.clone()

    def run(intermediate_conv_window):
        state = conv_state.clone()
        out = causal_conv1d_update(
            x,
            state,
            weight,
            bias,
            activation="silu",
            conv_state_indices=conv_state_indices,
            intermediate_conv_window=intermediate_conv_window,
            intermediate_state_indices=rows,
            pad_slot_id=PAD_SLOT_ID,
        )
        return out, state

    out, state = run(window)
    out_ref, state_ref = run(dense)

    real = conv_state_indices != PAD_SLOT_ID
    live = rows[real].long()
    assert torch.equal(window[live], dense[live])
    assert torch.equal(out[real], out_ref[real])
    assert torch.equal(state, state_ref)
    # Only this layer's window bytes of the live rows changed.
    before, after = raw_before.view(units, -1), raw.view(units, -1)
    part_bytes = layout.layer_strides["window"]
    begin = layout.offsets["window"] + layer * part_bytes
    assert torch.equal(after[:, :begin], before[:, :begin])
    assert torch.equal(after[:, begin + part_bytes :], before[:, begin + part_bytes :])
    dead = torch.ones(units, dtype=torch.bool, device=device)
    dead[live] = False
    assert torch.equal(after[dead], before[dead])


def _poison_output_alloc(mp, shape, dtype):
    for name in ("empty", "empty_like"):
        orig = getattr(torch, name)

        def wrapped(*args, _orig=orig, **kwargs):
            t = _orig(*args, **kwargs)
            if tuple(t.shape) == shape and t.dtype == dtype:
                t.fill_(float("nan"))
            return t

        mp.setattr(torch, name, wrapped)


@pytest.mark.parametrize("tree", [False, True])
def test_causal_conv1d_update_zeroes_padded_rows(monkeypatch, tree):
    dev, itype = get_device(), torch.bfloat16
    torch.manual_seed(0)
    bs, dim, width, num_slots, seqlen = 4, 320, 4, 8, (4 if tree else 1)
    slots = torch.tensor(
        [0, PAD_SLOT_ID, 2, PAD_SLOT_ID], dtype=torch.int32, device=dev
    )
    pad = slots == PAD_SLOT_ID
    real = ~pad
    unused = torch.ones(num_slots, dtype=torch.bool, device=dev)
    unused[slots[real].long()] = False

    if tree:
        x = torch.randn(bs, seqlen, dim, device=dev, dtype=itype).transpose(1, 2)
        x_ref = x.transpose(1, 2)[real].transpose(1, 2)
        nt = torch.full((bs, seqlen), PAD_SLOT_ID, dtype=torch.int32, device=dev)
        nt[:, :-1] = torch.arange(1, seqlen, dtype=torch.int32, device=dev)
        ns = torch.full_like(nt, PAD_SLOT_ID)
    else:
        x = torch.randn(bs, dim, device=dev, dtype=itype)
        x_ref, nt, ns = x[real], None, None

    w = torch.randn(dim, width, device=dev, dtype=itype)
    b = torch.randn(dim, device=dev, dtype=itype)
    st0 = torch.randn(num_slots, dim, width - 1, device=dev, dtype=itype)
    w_idx = torch.arange(bs, dtype=torch.int32, device=dev)
    win0 = torch.randn(bs, seqlen, dim, width - 1, device=dev, dtype=itype)

    def run(padded):
        sel = slice(None) if padded else real
        st, win = st0.clone(), win0.clone()
        par = torch.full(
            (bs if padded else int(real.sum()), seqlen),
            123,
            dtype=torch.int32,
            device=dev,
        )
        kw = dict(
            activation="silu",
            conv_state_indices=slots[sel],
            intermediate_conv_window=win,
            intermediate_state_indices=w_idx[sel],
            pad_slot_id=PAD_SLOT_ID,
        )
        if tree:
            kw.update(
                retrieve_next_token=nt[sel],
                retrieve_next_sibling=ns[sel],
                retrieve_parent_token=par,
            )
        out = causal_conv1d_update(x if padded else x_ref, st, w, b, **kw)
        return out, st, win, par

    out_r, st_r, win_r, par_r = run(False)
    with monkeypatch.context() as mp:
        _poison_output_alloc(mp, (bs, dim, seqlen), itype)
        out, st, win, par = run(True)

    assert torch.isfinite(out).all() and torch.all(out[pad] == 0)
    assert torch.equal(out[real], out_r)
    assert torch.equal(st[unused], st0[unused])
    assert torch.equal(st[slots[real].long()], st_r[slots[real].long()])
    assert torch.equal(win[w_idx[pad].long()], win0[w_idx[pad].long()])
    assert torch.equal(win[w_idx[real].long()], win_r[w_idx[real].long()])
    if tree:
        assert torch.all(par[pad] == 0) and torch.equal(par[real], par_r)


def test_causal_conv1d_fn_zeroes_padded_rows(monkeypatch):
    dev, itype = get_device(), torch.bfloat16
    torch.manual_seed(0)
    hidden, width, num_slots, seq_lens = 64, 4, 4, [1, 3, 20, 2]
    dim, total = 3 * hidden, sum(seq_lens)
    cidx = torch.tensor([PAD_SLOT_ID, 0, PAD_SLOT_ID, 1], dtype=torch.int32, device=dev)
    off = torch.tensor([0, 1, 4, 24, 26], dtype=torch.int32, device=dev)
    r_off = torch.tensor([0, 3, 5], dtype=torch.int32, device=dev)
    tids = torch.arange(total, device=dev)
    pad_t = (tids < 1) | ((tids >= 4) & (tids < 24))
    real_t, real_r = ~pad_t, cidx != PAD_SLOT_ID
    r_slots = cidx[real_r].long()
    unused = torch.ones(num_slots, dtype=torch.bool, device=dev)
    unused[r_slots] = False

    x = torch.randn(total, dim, device=dev, dtype=itype).T
    w = torch.randn(dim, width, device=dev, dtype=itype)
    b = torch.randn(dim, device=dev, dtype=itype)
    st0 = torch.randn(num_slots, dim, width - 1, device=dev, dtype=itype)
    h_init = torch.tensor([True, False, True, True], device=dev, dtype=torch.bool)

    for split in (0, hidden):
        kw = dict(activation="silu", pad_slot_id=PAD_SLOT_ID, output_split_size=split)
        st_r, st = st0.clone(), st0.clone()
        out_r = causal_conv1d_fn(
            x[:, real_t],
            w,
            b,
            st_r,
            r_off,
            [3, 2],
            cache_indices=cidx[real_r],
            has_initial_state=h_init[real_r],
            **kw,
        )
        shape = (dim // split, total, split) if split else (dim, total)
        with monkeypatch.context() as mp:
            _poison_output_alloc(mp, shape, itype)
            out = causal_conv1d_fn(
                x,
                w,
                b,
                st,
                off,
                seq_lens,
                cache_indices=cidx,
                has_initial_state=h_init,
                **kw,
            )
        assert torch.isfinite(out).all()
        assert torch.all((out[:, pad_t, :] if split else out[:, pad_t]) == 0)
        assert torch.equal(out[:, real_t, :] if split else out[:, real_t], out_r)
        assert torch.equal(st[unused], st0[unused])
        assert torch.equal(st[r_slots], st_r[r_slots])


def test_causal_conv1d_oot_dispatch(monkeypatch):
    from sglang.kernels import fused_op

    expected = torch.empty(0)

    def forward(_self, *args, **kwargs):
        return expected

    monkeypatch.setattr(fused_op, "_oot_dispatch_key", lambda: "test")
    monkeypatch.setitem(BaseFusedOp._oot_forward_registry, "test", {})
    BaseFusedOp.register_oot_forward(CausalConv1dOp, forward, "test")
    monkeypatch.setattr(_CAUSAL_CONV1D_OP, "_forward_method", None)

    actual = causal_conv1d_fn(expected, expected, None, expected, expected, [])
    assert actual is expected


def test_causal_conv1d_flydsl_dispatch(monkeypatch):
    """FlyDSL serves only the calls it covers and wins: a forced backend, a block
    table, a declined batch and a short prefill reach Triton, and without FlyDSL
    Triton is picked once."""
    from sglang.kernels import fused_op

    flydsl_out, triton_out = torch.empty(1), torch.empty(2)
    flydsl = Mock(return_value=flydsl_out)
    monkeypatch.setattr(fused_op, "_oot_dispatch_key", lambda: None)
    monkeypatch.setattr(fused_op, "_platform", lambda: PlatformInfo(device_type="hip"))
    monkeypatch.setattr(fused_op, "_forced_backend", None)
    monkeypatch.setattr(causal_conv1d_triton, "_flydsl_causal_conv1d", lambda: flydsl)
    monkeypatch.setattr(
        causal_conv1d_triton, "_causal_conv1d_fn_triton", Mock(return_value=triton_out)
    )
    monkeypatch.setattr(_CAUSAL_CONV1D_OP, "_forward_method", None)
    state = torch.zeros(1, 4, 3)
    # 1024 tokens x 4096 channels, [tokens, dim].T as GDN passes it.
    x = torch.empty(1024, 4096, dtype=torch.bfloat16).T

    def conv(x=x, **kwargs):
        return causal_conv1d_fn(x, state, None, state, state, [1], **kwargs)

    assert conv() is flydsl_out
    assert conv(block_table=torch.zeros(1, 2, dtype=torch.int32)) is triton_out
    monkeypatch.setattr(fused_op, "_forced_backend", KernelBackend.TRITON)
    assert conv() is triton_out
    monkeypatch.setattr(fused_op, "_forced_backend", None)

    # The short-prefill cutoff depends on the layout: a contiguous [dim, tokens]
    # input switches to FlyDSL 8x earlier than a channel-contiguous one.
    assert conv(x[:, :-1]) is triton_out
    assert conv(torch.empty(512, 1024, dtype=torch.bfloat16)) is flydsl_out
    assert conv(torch.empty(1024, 512, dtype=torch.bfloat16).T) is triton_out

    flydsl.side_effect = ValueError("unsupported shape")
    assert conv() is triton_out

    monkeypatch.setattr(causal_conv1d_triton, "_flydsl_causal_conv1d", lambda: None)
    monkeypatch.setattr(_CAUSAL_CONV1D_OP, "_forward_method", None)
    assert conv() is triton_out
    assert _CAUSAL_CONV1D_OP._forward_method == _CAUSAL_CONV1D_OP.forward_triton


def test_causal_conv1d_flydsl_off_in_batch_invariant_mode(monkeypatch):
    """The FlyDSL switch depends on the batch's total size, so in batch-invariant mode
    a prefill that would take FlyDSL stays on Triton."""
    from sglang.kernels import fused_op

    flydsl_out, triton_out = torch.empty(1), torch.empty(2)
    monkeypatch.setattr(fused_op, "_oot_dispatch_key", lambda: None)
    monkeypatch.setattr(fused_op, "_platform", lambda: PlatformInfo(device_type="hip"))
    monkeypatch.setattr(fused_op, "_forced_backend", None)
    monkeypatch.setattr(
        causal_conv1d_triton,
        "_flydsl_causal_conv1d",
        lambda: Mock(return_value=flydsl_out),
    )
    monkeypatch.setattr(
        causal_conv1d_triton, "_causal_conv1d_fn_triton", Mock(return_value=triton_out)
    )
    monkeypatch.setattr(_CAUSAL_CONV1D_OP, "_forward_method", None)
    state = torch.zeros(1, 4, 3)
    x = torch.empty(1024, 4096, dtype=torch.bfloat16).T

    def conv():
        return causal_conv1d_fn(x, state, None, state, state, [1])

    assert conv() is flydsl_out
    monkeypatch.setattr(
        causal_conv1d_triton, "is_batch_invariant_mode_enabled", lambda: True
    )
    assert conv() is triton_out


@pytest.mark.parametrize("seq_lens", [[1024], [5, 300, 1, 64, 2048]])
def test_causal_conv1d_flydsl_matches_triton(seq_lens, monkeypatch):
    """FlyDSL keeps the Triton contract on the GDN prefill layout:
    a channel-strided input, a scattered state pool and mixed initial states."""
    if _flydsl_causal_conv1d() is None:
        pytest.skip("needs AITER FlyDSL on gfx950 with SGLANG_USE_AITER")
    torch.manual_seed(0)
    device, dtype, dim, width = get_device(), torch.bfloat16, 10240, 4
    batch = len(seq_lens)
    # [tokens, dim] transposed, as GDN passes mixed_qkv.
    x = torch.randn(sum(seq_lens), dim, device=device, dtype=dtype).T
    weight = torch.randn(dim, width, device=device, dtype=dtype)
    bias = torch.randn(dim, device=device, dtype=dtype)
    states = torch.randn(2 * batch, dim, width - 1, device=device, dtype=dtype)
    starts = torch.tensor(
        [0, *torch.tensor(seq_lens).cumsum(0).tolist()],
        dtype=torch.int32,
        device=device,
    )
    args = dict(
        cache_indices=torch.arange(batch, dtype=torch.int32, device=device) * 2,
        has_initial_state=torch.arange(batch, device=device) % 2 == 0,
        activation="silu",
    )
    expected_states = states.clone()
    expected = _causal_conv1d_fn_triton(
        x, weight, bias, expected_states, starts, seq_lens, **args
    )
    # Fail rather than pass on a silent fallback to Triton.
    monkeypatch.setattr(
        _CAUSAL_CONV1D_OP, "forward_triton", Mock(side_effect=AssertionError)
    )
    actual = _CAUSAL_CONV1D_OP.forward_flydsl(
        x, weight, bias, states, starts, seq_lens, **args
    )
    torch.testing.assert_close(actual, expected, rtol=1e-2, atol=5e-2)
    assert torch.equal(states, expected_states)


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__]))
