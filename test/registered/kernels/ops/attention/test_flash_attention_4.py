# Adapted from https://github.com/Dao-AILab/flash-attention/blob/8ecf128f683266735ba68e3c106ff67a2611886e/tests/cute/test_flash_attn.py

# Copyright (c) 2025, Jay Shah, Ganesh Bikshandi, Ying Zhang, Vijay Thakkar, Pradeep Ramani, Tri Dao.

import itertools
import math
import sys
import unittest

import pytest
import torch
from einops import rearrange, repeat

from sglang.kernels.ops.attention.flash_attention import (
    flash_attn_varlen_func,
    flash_attn_with_kvcache,
)
from sglang.kernels.ops.attention.flash_attention_v4 import (
    flash_attn_with_kvcache as flash_attn_with_kvcache_v4,
)
from sglang.kernels.ops.attention.flash_attention_v4 import (
    make_image_mask_mod,
)
from sglang.kernels.ops.attention.flash_attn.cute.interface import (
    TensorwiseScales,
    _flash_attn_fwd,
)
from sglang.kernels.ops.attention.flash_attn.cute.testing import (
    construct_chunk_mask,
    construct_local_mask,
    generate_qkv,
    pad_input,
    unpad_input,
)
from sglang.srt.utils import is_sm100_or_sm110_supported
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=420, stage="base-b-kernel-unit", runner_config="1-gpu-large")
register_cuda_ci(est_time=120, stage="base-b-kernel-unit", runner_config="4-gpu-b200")

# Existing tests below target SM100+; the SM90 regression class has its own guard.
skip_condition = torch.cuda.get_device_capability() < (10, 0)


def test_shear_bias_workspace_is_stream_local_and_clearable():
    from sglang.kernels.ops.attention.flash_attn.cute_legacy import (
        clear_shear_bias_workspace,
    )
    from sglang.kernels.ops.attention.flash_attn.cute_legacy.interface import (
        _shear_bias_empty,
        _shear_bias_workspace,
    )

    clear_shear_bias_workspace()
    stream_a = torch.cuda.Stream()
    stream_b = torch.cuda.Stream()
    shape = (4096,)
    device = torch.device("cuda", torch.cuda.current_device())

    with torch.cuda.stream(stream_a):
        workspace_a = _shear_bias_empty(shape, torch.uint8, device)
        workspace_a_reused = _shear_bias_empty((shape[0] // 2,), torch.uint8, device)
    with torch.cuda.stream(stream_b):
        workspace_b = _shear_bias_empty(shape, torch.uint8, device)

    assert workspace_a.data_ptr() == workspace_a_reused.data_ptr()
    assert workspace_a.data_ptr() != workspace_b.data_ptr()
    assert len(_shear_bias_workspace) == 2

    # Force B's write between A's write and read. A device-only cache aliases
    # the two workspaces and deterministically changes observed_a to all twos.
    a_ready = torch.cuda.Event()
    b_done = torch.cuda.Event()
    observed_a = torch.empty_like(workspace_a)
    with torch.cuda.stream(stream_a):
        workspace_a.fill_(1)
        a_ready.record()
    with torch.cuda.stream(stream_b):
        stream_b.wait_event(a_ready)
        workspace_b.fill_(2)
        b_done.record()
    with torch.cuda.stream(stream_a):
        stream_a.wait_event(b_done)
        observed_a.copy_(workspace_a)
    torch.cuda.synchronize()

    assert torch.all(observed_a == 1)
    clear_shear_bias_workspace()
    assert not _shear_bias_workspace


def apply_rotary_emb(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    seqlen_offsets: torch.Tensor | int | None = 0,
    interleaved: bool = False,
) -> torch.Tensor:
    rotary_dim = cos.shape[-1] * 2
    x_rot = x[..., :rotary_dim]
    x_pass = x[..., rotary_dim:]

    cos = cos.to(dtype=x.dtype)
    sin = sin.to(dtype=x.dtype)

    if x_rot.dim() < 2:
        raise ValueError(f"apply_rotary_emb expects x.dim() >= 2, got {x_rot.dim()}")

    b = x_rot.shape[0]
    s = x_rot.shape[1]

    if seqlen_offsets is None:
        seqlen_offsets = 0

    if isinstance(seqlen_offsets, int):
        positions = (
            torch.arange(s, device=x_rot.device, dtype=torch.long) + seqlen_offsets
        )
        cos_s = cos.index_select(0, positions)
        sin_s = sin.index_select(0, positions)
        cos_s = cos_s.unsqueeze(0).expand(b, -1, -1)
        sin_s = sin_s.unsqueeze(0).expand(b, -1, -1)
    else:
        if seqlen_offsets.dim() != 1 or seqlen_offsets.shape[0] != b:
            raise ValueError(
                "apply_rotary_emb expects seqlen_offsets to be int or shape [batch]"
            )
        positions = torch.arange(s, device=x_rot.device, dtype=torch.long).unsqueeze(
            0
        ) + seqlen_offsets.to(dtype=torch.long).unsqueeze(1)
        cos_s = cos.index_select(0, positions.reshape(-1)).view(b, s, -1)
        sin_s = sin.index_select(0, positions.reshape(-1)).view(b, s, -1)

    x_rot = x_rot.reshape(b, s, -1, rotary_dim)
    cos_s = cos_s.unsqueeze(2)
    sin_s = sin_s.unsqueeze(2)

    if interleaved:
        x1 = x_rot[..., ::2]
        x2 = x_rot[..., 1::2]
        o1 = x1 * cos_s - x2 * sin_s
        o2 = x2 * cos_s + x1 * sin_s
        x_rot = torch.stack((o1, o2), dim=-1).flatten(-2)
    else:
        x1, x2 = torch.chunk(x_rot, 2, dim=-1)
        o1 = x1 * cos_s - x2 * sin_s
        o2 = x2 * cos_s + x1 * sin_s
        x_rot = torch.cat((o1, o2), dim=-1)

    x_rot = x_rot.reshape_as(x[..., :rotary_dim])
    return torch.cat((x_rot, x_pass), dim=-1)


def generate_random_padding_mask(
    max_seqlen, batch_size, device, mode="random", zero_lengths=False
):
    assert mode in ["full", "random", "third"]
    if mode == "full":
        lengths = torch.full(
            (batch_size, 1), max_seqlen, device=device, dtype=torch.int32
        )
    elif mode == "random":
        lengths = torch.randint(
            max(0 if zero_lengths else 1, max_seqlen - 20),
            max_seqlen + 1,
            (batch_size, 1),
            device=device,
        )
    elif mode == "third":
        lengths = torch.randint(
            max_seqlen // 3, max_seqlen + 1, (batch_size, 1), device=device
        )
    else:
        # This should never happen due to the assertion above, but for linter
        lengths = torch.full(
            (batch_size, 1), max_seqlen, device=device, dtype=torch.int32
        )

    if zero_lengths:
        # Generate zero-lengths every 5 batches and the last batch.
        for i in range(batch_size):
            if i % 5 == 0:
                lengths[i] = 0
        lengths[-1] = 0
    padding_mask = (
        repeat(torch.arange(max_seqlen, device=device), "s -> b s", b=batch_size)
        < lengths
    )
    return padding_mask


def attention_ref(
    q,
    k,
    v,
    query_padding_mask=None,
    key_padding_mask=None,
    key_leftpad=None,
    attn_bias=None,
    dropout_p=0.0,
    dropout_mask=None,
    causal=False,
    qv=None,
    q_descale=None,
    k_descale=None,
    v_descale=None,
    window_size=(None, None),
    attention_chunk=0,
    sink_token_length=0,
    learnable_sink=None,
    softcap=0.0,
    upcast=True,
    reorder_ops=False,
    intermediate_dtype=None,
):
    """
    Arguments:
        q: (batch_size, seqlen_q, nheads, head_dim)
        k: (batch_size, seqlen_k, nheads, head_dim)
        v: (batch_size, seqlen_k, nheads, head_dim_v)
        qv: (batch_size, seqlen_q, nheads, head_dim_v)
        query_padding_mask: (batch_size, seqlen_q)
        key_padding_mask: (batch_size, seqlen_k)
        attn_bias: broadcastable to (batch_size, nheads, seqlen_q, seqlen_k)
        dropout_p: float
        dropout_mask: (batch_size, nheads, seqlen_q, seqlen_k)
        causal: whether to apply causal masking
        upcast: whether to cast all inputs to fp32, do all computation in fp32, then cast
            output back to fp16/bf16.
        reorder_ops: whether to change the order of operations (scaling k instead of scaling k, etc.)
            without changing the math. This is to estimate the numerical error from operation
            reordering.
    Output:
        output: (batch_size, seqlen_q, nheads, head_dim_v)
        attention: (batch_size, nheads, seqlen_q, seqlen_k), softmax after dropout
    """
    if causal:
        window_size = (window_size[0], 0)
    dtype_og = q.dtype
    if upcast:
        q, k, v = q.float(), k.float(), v.float()
        qv = qv.float() if qv is not None else None
    if q_descale is not None:
        q_descale = repeat(q_descale, "b h -> b 1 (h g) 1", g=q.shape[2] // k.shape[2])
        q = (q.float() * q_descale).to(q.dtype)
        qv = (qv.float() * q_descale).to(qv.dtype) if qv is not None else None
    if k_descale is not None:
        k = (k.float() * rearrange(k_descale, "b h -> b 1 h 1")).to(dtype=k.dtype)
    if v_descale is not None:
        v = (v.float() * rearrange(v_descale, "b h -> b 1 h 1")).to(dtype=v.dtype)
    seqlen_q, seqlen_k = q.shape[1], k.shape[1]
    k = repeat(k, "b s h d -> b s (h g) d", g=q.shape[2] // k.shape[2])
    v = repeat(v, "b s h d -> b s (h g) d", g=q.shape[2] // v.shape[2])
    d = q.shape[-1]
    dv = v.shape[-1]
    softmax_scale = 1.0 / math.sqrt(d if qv is None else d + dv)
    if not reorder_ops:
        scores = torch.einsum("bthd,bshd->bhts", q * softmax_scale, k)
    else:
        scores = torch.einsum("bthd,bshd->bhts", q, k * softmax_scale)
    if qv is not None:
        scores = scores + torch.einsum("bthd,bshd->bhts", qv * softmax_scale, v)
    if softcap > 0:
        scores = torch.tanh(scores / softcap) * softcap
    if key_padding_mask is not None:
        scores.masked_fill_(
            rearrange(~key_padding_mask, "b s -> b 1 1 s"), float("-inf")
        )
    local_mask = None
    if window_size[0] is not None or window_size[1] is not None:
        local_mask = construct_local_mask(
            seqlen_q,
            seqlen_k,
            window_size,
            sink_token_length,
            query_padding_mask,
            key_padding_mask,
            key_leftpad=key_leftpad,
            device=q.device,
        )
    if attention_chunk > 0:
        chunk_mask = construct_chunk_mask(
            seqlen_q,
            seqlen_k,
            attention_chunk,
            query_padding_mask,
            key_padding_mask,
            key_leftpad=key_leftpad,
            device=q.device,
        )
        local_mask = (
            torch.logical_or(local_mask, chunk_mask)
            if local_mask is not None
            else chunk_mask
        )
    if local_mask is not None:
        scores.masked_fill_(local_mask, float("-inf"))
    if attn_bias is not None:
        scores = scores + attn_bias
    if learnable_sink is None:
        attention = torch.softmax(scores, dim=-1).to(v.dtype)
    else:
        scores_fp32 = scores.to(torch.float32)
        logits_max = torch.amax(scores_fp32, dim=-1, keepdim=True)
        learnable_sink = rearrange(learnable_sink, "h -> h 1 1")
        logits_or_sinks_max = torch.maximum(learnable_sink, logits_max)
        unnormalized_scores = torch.exp(scores_fp32 - logits_or_sinks_max)
        normalizer = unnormalized_scores.sum(dim=-1, keepdim=True) + torch.exp(
            learnable_sink - logits_or_sinks_max
        )
        attention = (unnormalized_scores / normalizer).to(v.dtype)
    # We want to mask here so that the attention matrix doesn't have any NaNs
    # Otherwise we'll get NaN in dV
    if query_padding_mask is not None:
        attention = attention.masked_fill(
            rearrange(~query_padding_mask, "b s -> b 1 s 1"), 0.0
        )
    # Without this we might get NaN in dv
    if key_padding_mask is not None:
        attention = attention.masked_fill(
            rearrange(~key_padding_mask, "b s -> b 1 1 s"), 0.0
        )
    # Some rows might be completely masked out so we fill them with zero instead of NaN
    if local_mask is not None:
        attention = attention.masked_fill(
            torch.all(local_mask, dim=-1, keepdim=True), 0.0
        )
    dropout_scaling = 1.0 / (1 - dropout_p)
    # attention_drop = attention.masked_fill(~dropout_mask, 0.0) * dropout_scaling
    # output = torch.einsum('bhts,bshd->bthd', attention_drop , v)
    if dropout_mask is not None:
        attention_drop = attention.masked_fill(~dropout_mask, 0.0)
    else:
        attention_drop = attention
    if intermediate_dtype is not None:
        attention_drop = attention_drop.to(intermediate_dtype).to(attention_drop.dtype)
    output = torch.einsum("bhts,bshd->bthd", attention_drop, v * dropout_scaling)
    if query_padding_mask is not None:
        output.masked_fill_(rearrange(~query_padding_mask, "b s -> b s 1 1"), 0.0)
    return output.to(dtype=dtype_og), attention.to(dtype=dtype_og)


@pytest.mark.skipif(
    skip_condition, reason="FA4 Requires compute capability of 10 or above."
)
# @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize("dtype", [torch.bfloat16])
@pytest.mark.parametrize("mha_type", ["mha", "mqa", "gqa"])
# @pytest.mark.parametrize("mha_type", ["mqa"])
@pytest.mark.parametrize("has_learnable_sink", [False, True])
# @pytest.mark.parametrize("has_learnable_sink", [False])
# @pytest.mark.parametrize("has_qv", [False, True])
@pytest.mark.parametrize("has_qv", [False])
# @pytest.mark.parametrize("deterministic", [False, True])
@pytest.mark.parametrize("deterministic", [False])
# @pytest.mark.parametrize("softcap", [0.0, 15.0])
@pytest.mark.parametrize("softcap", [0.0])
# @pytest.mark.parametrize("local", [False, True])
@pytest.mark.parametrize("local", [False])
@pytest.mark.parametrize("causal", [False, True])
# @pytest.mark.parametrize("causal", [False])
# @pytest.mark.parametrize("add_unused_qkv", [False, True])
@pytest.mark.parametrize("add_unused_qkv", [False])
# @pytest.mark.parametrize("d", [32, 64, 96, 128, 160, 192, 224, 256])
# @pytest.mark.parametrize('d', [32, 40, 64, 80, 96, 128, 160, 192, 256])
# @pytest.mark.parametrize('d', [32, 64, 96, 128, 160, 192])
# @pytest.mark.parametrize('d', [56, 80])
# @pytest.mark.parametrize('d', [32, 40, 64, 80, 96, 128])
# @pytest.mark.parametrize("d", [64, 96, 128])
@pytest.mark.parametrize("d", [64, 128])
# @pytest.mark.parametrize("d", [192])
@pytest.mark.parametrize(
    "seqlen_q,seqlen_k",
    [
        # (1, 1),
        # (1, 3),
        # (2, 1),
        (511, 1),
        (3, 513),
        (64, 128),
        (128, 128),
        (256, 256),
        # (113, 203),
        # (128, 217),
        # (113, 211),
        # (108, 256),
        # (256, 512),
        (307, 256),
        (640, 128),
        (512, 256),
        (1024, 1024),
        (1023, 1024),
        (1024, 1023),
        (2048, 2048),
    ],
)
def test_flash_attn_varlen_output(
    seqlen_q,
    seqlen_k,
    d,
    add_unused_qkv,
    causal,
    local,
    softcap,
    deterministic,
    has_qv,
    has_learnable_sink,
    mha_type,
    dtype,
):
    if (
        causal or local
    ):  # Right now we only support causal attention with seqlen_k == seqlen_q
        seqlen_k = seqlen_q
    device = "cuda"
    # set seed
    torch.random.manual_seed(seqlen_q + seqlen_k + d + int(causal) * 2 + int(local))
    batch_size = 49 if seqlen_q <= 1024 else 7
    nheads = 6
    # batch_size = 1
    # nheads = 1
    nheads_kv = nheads if mha_type == "mha" else (3 if mha_type == "gqa" else 1)
    dtype_ref = torch.bfloat16 if dtype == torch.float8_e4m3fn else dtype
    # dv_vals = [128, d] if d > 128 and d <= 192 else ([256, 512, d] if d <= 64 else [d])
    dv_vals = [128] if d == 192 else ([d] if d != 128 else [64, d])
    if dtype == torch.float8_e4m3fn:
        dv_vals = [d]
    # attention_chunk_vals = [torch.randint(1, seqlen_k * 2, (1,)).item(), 0] if seqlen_q <= seqlen_k else [0]
    attention_chunk_vals = [0]
    for dv, attention_chunk in itertools.product(dv_vals, attention_chunk_vals):
        q_ref = torch.randn(
            batch_size, seqlen_q, nheads, d, device=device, dtype=dtype_ref
        )
        if softcap > 0.0:
            # Ensure the values of qk are at least within softcap range.
            q_ref = (q_ref * softcap / 4).detach().requires_grad_()
        q_ref = q_ref.to(dtype).to(dtype_ref).requires_grad_()
        k_ref = (
            torch.randn(
                batch_size, seqlen_k, nheads_kv, d, device=device, dtype=dtype_ref
            )
            .to(dtype)
            .to(dtype_ref)
            .requires_grad_()
        )
        v_ref = (
            torch.randn(
                batch_size, seqlen_k, nheads_kv, dv, device=device, dtype=dtype_ref
            )
            .to(dtype)
            .to(dtype_ref)
            .requires_grad_()
        )
        if has_qv:
            qv_ref = (
                torch.randn(
                    batch_size, seqlen_q, nheads, dv, device=device, dtype=dtype_ref
                )
                .to(dtype)
                .to(dtype_ref)
            )
        else:
            qv_ref = None
        # Put window_size after QKV randn so that window_size changes from test to test
        window_size = (
            (None, None) if not local else torch.randint(0, seqlen_k, (2,)).tolist()
        )
        if has_learnable_sink:
            learnable_sink = torch.randn(nheads, dtype=torch.bfloat16, device=device)
        else:
            learnable_sink = None
        if dtype == torch.float8_e4m3fn:
            q_descale, k_descale, v_descale = [
                torch.rand(batch_size, nheads_kv, device=device, dtype=torch.float32)
                * 2
                for _ in range(3)
            ]
        else:
            q_descale, k_descale, v_descale = None, None, None
        q, k, v = [x.detach().requires_grad_() for x in (q_ref, k_ref, v_ref)]
        qv = qv_ref.detach() if has_qv else None
        query_padding_mask = generate_random_padding_mask(
            seqlen_q, batch_size, device, mode="random", zero_lengths=False
        )
        # TODO: test zero_lengths
        key_padding_mask = generate_random_padding_mask(
            # seqlen_k, batch_size, device, mode="random", zero_lengths=True
            seqlen_k,
            batch_size,
            device,
            mode="random",
            zero_lengths=False,
        )

        def _gen_unused_masks(padding_mask, add_unused, max_seq_len, bs, device):
            if add_unused:
                another_mask = generate_random_padding_mask(max_seq_len, bs, device)
                attn_mask = torch.logical_and(padding_mask, another_mask)
                unused_mask = torch.logical_xor(
                    torch.logical_or(padding_mask, another_mask), attn_mask
                )
            else:
                attn_mask = padding_mask
                unused_mask = None
            return attn_mask, unused_mask

        query_padding_mask, query_unused_mask = _gen_unused_masks(
            query_padding_mask, add_unused_qkv, seqlen_q, batch_size, q.device
        )
        # query_padding_mask[:] = True
        # query_unused_mask = None
        key_padding_mask, key_unused_mask = _gen_unused_masks(
            key_padding_mask, add_unused_qkv, seqlen_k, batch_size, k.device
        )

        if causal or local:
            key_padding_mask = query_padding_mask

        result = generate_qkv(
            q,
            k,
            v,
            query_padding_mask,
            key_padding_mask,
            qv=qv,
            kvpacked=False,
            query_unused_mask=query_unused_mask,
            key_unused_mask=key_unused_mask,
        )
        (
            q_unpad,  # 0
            k_unpad,  # 1
            v_unpad,  # 2
            qv_unpad,  # 3
            cu_seqlens_q,  # 4
            cu_seqlens_k,  # 5
            seqused_q,  # 6
            seqused_k,  # 7
            max_seqlen_q,  # 8
            max_seqlen_k,  # 9
            q,  # 10
            k,  # 11
            v,  # 12
            qv,  # 13
            output_pad_fn,  # 14
            dq_pad_fn,  # 15
            dk_pad_fn,  # 16
        ) = result
        q_unpad, k_unpad, v_unpad = [
            x.detach().to(dtype).requires_grad_() for x in (q_unpad, k_unpad, v_unpad)
        ]
        out_ref, attn_ref = attention_ref(
            q_ref,
            k_ref,
            v_ref,
            query_padding_mask,
            key_padding_mask,
            causal=causal,
            qv=qv_ref,
            q_descale=q_descale,
            k_descale=k_descale,
            v_descale=v_descale,
            window_size=window_size,
            attention_chunk=attention_chunk,
            learnable_sink=learnable_sink,
            softcap=softcap,
        )
        out_pt, attn_pt = attention_ref(
            q_ref,
            k_ref,
            v_ref,
            query_padding_mask,
            key_padding_mask,
            causal=causal,
            qv=qv_ref,
            q_descale=q_descale,
            k_descale=k_descale,
            v_descale=v_descale,
            window_size=window_size,
            attention_chunk=attention_chunk,
            learnable_sink=learnable_sink,
            softcap=softcap,
            upcast=False,
            reorder_ops=True,
            intermediate_dtype=dtype if dtype == torch.float8_e4m3fn else None,
        )

        print(f"Pytorch max diff: {(out_pt - out_ref).abs().max().item()}")
        print(f"Pytorch mean diff: {(out_pt - out_ref).abs().mean().item()}")

        if query_unused_mask is not None:
            q_zero_masking = rearrange(query_unused_mask, "b s -> b s 1 1")

        # Numerical error if we just do any arithmetic on out_ref
        fwd_atol = 2 * (out_ref + 0.3 - 0.3 - out_ref).abs().max().item()
        rtol = 2 if softcap == 0.0 else 3

        pack_gqa_vals = [False, True, None]
        # num_splits_vals = [1, 3]
        num_splits_vals = [1]
        for pack_gqa, num_splits in itertools.product(pack_gqa_vals, num_splits_vals):
            out_unpad, lse = flash_attn_varlen_func(
                q_unpad,
                k_unpad,
                v_unpad,
                cu_seqlens_q=cu_seqlens_q,
                cu_seqlens_k=cu_seqlens_k,
                # max_seqlen_q and max_seqlen_k not needed for FA4
                seqused_q=seqused_q,
                seqused_k=seqused_k,
                causal=causal,
                window_size=window_size,
                softcap=softcap,
                sinks=learnable_sink,  # FA4 uses learnable_sink, not sinks
                pack_gqa=pack_gqa,
                return_softmax_lse=True,
                ver=4,
            )
            out = output_pad_fn(out_unpad)
            if query_unused_mask is not None:
                out.masked_fill_(q_zero_masking, 0.0)
            print(f"Output max diff: {(out - out_ref).abs().max().item()}")
            print(f"Output mean diff: {(out - out_ref).abs().mean().item()}")
            # if not causal:
            #     print(f"LSE max diff: {(lse - lse_ref).abs().max().item()}")
            # breakpoint()

            # Check that FlashAttention's numerical error is at most 3x the numerical error
            # of a Pytorch implementation.
            assert (out - out_ref).abs().max().item() <= rtol * (
                out_pt - out_ref
            ).abs().max().item() + fwd_atol

        if (
            dtype != torch.float8_e4m3fn
            and not has_qv
            and not dv > 256
            and not attention_chunk != 0
            and dv == d
            and not has_learnable_sink
            and False
        ):
            g_unpad = torch.randn_like(out_unpad)
            # import flash_attn_3_cuda
            # dq_unpad, dk_unpad, dv_unpad, softmax_d, dq_accum, lse_log2 = flash_attn_3_cuda.bwd_varlen(
            #     g_unpad,
            #     q_unpad,
            #     k_unpad,
            #     v_unpad,
            #     out_unpad,
            #     lse,
            #     None,
            #     None,
            #     None,
            #     cu_seqlens_q,
            #     cu_seqlens_k,
            #     None, None,
            #     max_seqlen_q,
            #     max_seqlen_k,
            #     d ** (-0.5),
            #     causal,
            #     window_size[0], window_size[1],
            #     softcap,
            #     deterministic,
            #     0,  # sm_margin
            # )
            dq_unpad, dk_unpad, dv_unpad = torch.autograd.grad(
                out_unpad, (q_unpad, k_unpad, v_unpad), g_unpad
            )
            dq = dq_pad_fn(dq_unpad)
            dk = dk_pad_fn(dk_unpad)
            dv = dk_pad_fn(dv_unpad)
            if key_unused_mask is not None:
                k_zero_masking = rearrange(key_unused_mask, "b s -> b s 1 1")
                dk.masked_fill_(k_zero_masking, 0.0)
                dv.masked_fill_(k_zero_masking, 0.0)
            if query_unused_mask is not None:
                dq.masked_fill_(q_zero_masking, 0.0)
            # print(f"dO_O max diff: {(softmax_d - do_o).abs().max().item()}")
            # assert (softmax_d - do_o).abs().max().item() <= 1e-5
            # assert dq_accum.abs().max().item() == 0.0
            g = output_pad_fn(g_unpad)

            # qk = torch.einsum('bthd,bshd->bhts', q / (d ** 0.5), k).float()
            # qk = torch.masked_fill(qk, rearrange(~key_padding_mask, "b s -> b 1 1 s"), float("-inf"))
            # dS = torch.einsum('bthd,bshd->bhts', g.float(), v.float())
            # P = torch.softmax(qk, -1)
            # dP = P * (dS - (g.float() * out.float()).sum(-1).transpose(1, 2).unsqueeze(-1))
            # dQ = torch.einsum('bhts,bshd->bthd', dP, k.float())
            # dV = torch.einsum('bhts,bthd->bshd', P, g.float())
            # dK = torch.einsum('bhts,bthd->bshd', dP, q.float())

            # dq, dk, dv = torch.autograd.grad(out, (q, k, v), g)
            dq_ref, dk_ref, dv_ref = torch.autograd.grad(
                out_ref, (q_ref, k_ref, v_ref), g
            )
            dq_pt, dk_pt, dv_pt = torch.autograd.grad(out_pt, (q_ref, k_ref, v_ref), g)
            print(f"dQ max diff: {(dq - dq_ref).abs().max().item()}")
            print(f"dK max diff: {(dk - dk_ref).abs().max().item()}")
            print(f"dV max diff: {(dv - dv_ref).abs().max().item()}")
            print(f"dQ mean diff: {(dq - dq_ref).abs().mean().item()}")
            print(f"dK mean diff: {(dk - dk_ref).abs().mean().item()}")
            print(f"dV mean diff: {(dv - dv_ref).abs().mean().item()}")
            print(f"dQ Pytorch max diff: {(dq_pt - dq_ref).abs().max().item()}")
            print(f"dK Pytorch max diff: {(dk_pt - dk_ref).abs().max().item()}")
            print(f"dV Pytorch max diff: {(dv_pt - dv_ref).abs().max().item()}")
            print(f"dQ Pytorch mean diff: {(dq_pt - dq_ref).abs().mean().item()}")
            print(f"dK Pytorch mean diff: {(dk_pt - dk_ref).abs().mean().item()}")
            print(f"dV Pytorch mean diff: {(dv_pt - dv_ref).abs().mean().item()}")
            # breakpoint()
            dq_atol = 2 * (dq_ref + 0.3 - 0.3 - dq_ref).abs().max().item() + (
                0 if softcap == 0 else 3e-4
            )
            assert (dq - dq_ref).abs().max().item() <= rtol * (
                dq_pt - dq_ref
            ).abs().max().item() + dq_atol
            dk_atol = 2 * (dk_ref + 0.3 - 0.3 - dk_ref).abs().max().item() + (
                0 if softcap == 0 else 3e-4
            )
            assert (dk - dk_ref).abs().max().item() <= rtol * (
                dk_pt - dk_ref
            ).abs().max().item() + dk_atol
            dv_atol = 2 * (dv_ref + 0.3 - 0.3 - dv_ref).abs().max().item() + (
                0 if softcap == 0 else 3e-4
            )
            assert (dv - dv_ref).abs().max().item() <= rtol * (
                dv_pt - dv_ref
            ).abs().max().item() + dv_atol


@pytest.mark.skipif(
    skip_condition, reason="FA4 Requires compute capability of 10 or above."
)
# @pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize("dtype", [torch.bfloat16])
# @pytest.mark.parametrize("dtype", [torch.float8_e4m3fn])
@pytest.mark.parametrize("mha_type", ["mha", "mqa", "gqa"])
# @pytest.mark.parametrize("mha_type", ["mha"])
@pytest.mark.parametrize("has_learnable_sink", [False, True])
# @pytest.mark.parametrize("has_learnable_sink", [False])
# @pytest.mark.parametrize("new_kv", [False, True])
@pytest.mark.parametrize("new_kv", [False])
# @pytest.mark.parametrize("local", [False, True])
@pytest.mark.parametrize("local", [False])
# @pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("causal", [True])
# @pytest.mark.parametrize("seqlen_new_eq_seqlen_q", [True, False])
@pytest.mark.parametrize("seqlen_new_eq_seqlen_q", [False])
# @pytest.mark.parametrize("has_rotary_seqlens", [False, True])
@pytest.mark.parametrize("has_rotary_seqlens", [False])
# @pytest.mark.parametrize("rotary_interleaved", [False, True])
@pytest.mark.parametrize("rotary_interleaved", [True])
# @pytest.mark.parametrize("rotary_fraction", [0.0, 0.5, 1.0])
@pytest.mark.parametrize("rotary_fraction", [0.0])
# @pytest.mark.parametrize("page_size", [None] + ([1, 4, 128]))
# @pytest.mark.parametrize("page_size", [None, 128])
@pytest.mark.parametrize("page_size", [128])
# @pytest.mark.parametrize("has_leftpad", [False, True])
@pytest.mark.parametrize("has_leftpad", [False])
# @pytest.mark.parametrize("has_batch_idx", [False, True])
@pytest.mark.parametrize("has_batch_idx", [False])
# @pytest.mark.parametrize("varlen_q", [False, True])
@pytest.mark.parametrize("varlen_q", [False])
# @pytest.mark.parametrize("d", [32, 59, 64, 80, 128, 256])
# @pytest.mark.parametrize("d", [32, 64, 96, 128, 160, 192, 224, 256])
# @pytest.mark.parametrize('d', [32, 40, 64, 80, 96, 128, 160, 192])
# @pytest.mark.parametrize('d', [56, 80])
# @pytest.mark.parametrize("d", [128])
@pytest.mark.parametrize("d", [64])
# @pytest.mark.parametrize("d", [192])
@pytest.mark.parametrize(
    "seqlen_q,seqlen_k",
    [
        (1, 128),
        (1, 339),
        (3, 1024),
        (64, 800),
        (64, 256),
        (3, 799),
        (64, 2048),
        (16, 20000),
        # # (1, 128 * 1024),
        # # (16, 128 * 1024),
        # (128, 128),
        # (256, 512),  # To test appending KV with more than 1 block
        # (2048, 3577),  # Enough tile to test persistent scheduler
    ],
)
# @pytest.mark.parametrize('seqlen_q,seqlen_k', [(256, 128)])
def test_flash_attn_kvcache(
    seqlen_q,
    seqlen_k,
    d,
    varlen_q,
    has_batch_idx,
    has_leftpad,
    page_size,
    rotary_fraction,
    rotary_interleaved,
    has_rotary_seqlens,
    seqlen_new_eq_seqlen_q,
    causal,
    local,
    new_kv,
    has_learnable_sink,
    mha_type,
    dtype,
):
    if page_size is not None and seqlen_k % page_size != 0:
        pytest.skip()
    if seqlen_q > seqlen_k and new_kv:
        pytest.skip()
    if not new_kv and rotary_fraction > 0.0:
        pytest.skip()
    if rotary_fraction == 0.0 and has_rotary_seqlens:
        pytest.skip()
    device = "cuda"
    # set seed
    torch.random.manual_seed(0)
    batch_size = 5
    # batch_size = 1
    batch_size_cache = batch_size if not has_batch_idx else batch_size * 2
    nheads = 6
    # nheads = 1
    # rotary_dim must be a multiple of 16, and must be <= d
    rotary_dim = math.floor(int(rotary_fraction * d) / 16) * 16
    nheads_k = nheads if mha_type == "mha" else (1 if mha_type == "mqa" else 3)
    assert nheads % nheads_k == 0
    dtype_ref = torch.bfloat16 if dtype == torch.float8_e4m3fn else dtype
    # dv_vals = [128, d] if d > 128 and d <= 192 else ([256, 512, d] if d <= 64 else [d])
    dv_vals = [d]
    if dtype == torch.float8_e4m3fn:
        dv_vals = [d]
    # attention_chunk_vals = [torch.randint(1, seqlen_k * 2, (1,)).item(), 0] if (causal or local) else [0]
    attention_chunk_vals = [0]
    for dv, attention_chunk in itertools.product(dv_vals, attention_chunk_vals):
        # has_qv = d == 64 and dv >= 256
        has_qv = False
        q = (
            torch.randn(batch_size, seqlen_q, nheads, d, device=device, dtype=dtype_ref)
            .to(dtype)
            .to(dtype_ref)
        )
        if has_qv:
            qv = (
                torch.randn(
                    batch_size, seqlen_q, nheads, dv, device=device, dtype=dtype_ref
                )
                .to(dtype)
                .to(dtype_ref)
            )
        else:
            qv = None
        if varlen_q:
            query_padding_mask = generate_random_padding_mask(
                seqlen_q, batch_size, device, mode="random"
            )
            q_unpad, indices_q, cu_seqlens_q, _, *rest = unpad_input(
                q, query_padding_mask
            )
            output_pad_fn = lambda output_unpad: pad_input(
                output_unpad, indices_q, batch_size, seqlen_q
            )
            qv_unpad = (
                rearrange(qv, "b s ... -> (b s) ...")[indices_q] if has_qv else None
            )
        else:
            query_padding_mask = None
            q_unpad = q
            qv_unpad = qv
            cu_seqlens_q = None
        # Put window_size after QKV randn so that window_size changes from test to test
        window_size = (
            (None, None) if not local else torch.randint(0, seqlen_k, (2,)).tolist()
        )
        if has_learnable_sink:
            learnable_sink = torch.randn(nheads, dtype=torch.bfloat16, device=device)
        else:
            learnable_sink = None

        seqlen_new = (
            seqlen_q
            if seqlen_new_eq_seqlen_q
            else torch.randint(1, seqlen_q + 1, (1,)).item()
        )
        cu_seqlens_k_new = None
        key_new_padding_mask = None
        if new_kv:
            k = (
                torch.randn(
                    batch_size, seqlen_new, nheads_k, d, device=device, dtype=dtype_ref
                )
                .to(dtype)
                .to(dtype_ref)
            )
            v = (
                torch.randn(
                    batch_size, seqlen_new, nheads_k, dv, device=device, dtype=dtype_ref
                )
                .to(dtype)
                .to(dtype_ref)
            )
            if varlen_q:  # k & v are also varlen
                key_new_padding_mask = generate_random_padding_mask(
                    seqlen_new, batch_size, device, mode="random"
                )
                k_unpad, indices_k, cu_seqlens_k_new, *rest = unpad_input(
                    k, key_new_padding_mask
                )
                v_unpad, *rest = unpad_input(v, key_new_padding_mask)
            else:
                k_unpad, v_unpad = k, v
        else:
            k, v, k_unpad, v_unpad = None, None, None, None
        if page_size is None:
            k_cache = (
                torch.randn(
                    batch_size_cache,
                    seqlen_k,
                    nheads_k,
                    d,
                    device=device,
                    dtype=dtype_ref,
                )
                .to(dtype)
                .to(dtype_ref)
            )
            v_cache = (
                torch.randn(
                    batch_size_cache,
                    seqlen_k,
                    nheads_k,
                    dv,
                    device=device,
                    dtype=dtype_ref,
                )
                .to(dtype)
                .to(dtype_ref)
            )
            page_table = None
            num_blocks = None
        else:
            (
                k_cache,
                v_cache,
                page_table,
                k_cache_paged,
                v_cache_paged,
                num_blocks,
            ) = _generate_block_kvcache(
                seqlen_k,
                page_size,
                batch_size_cache,
                nheads_k,
                d,
                dv,
                device,
                dtype,
                dtype_ref,
            )
        cache_seqlens = torch.randint(
            0 if new_kv else 1,
            # If we don't use seqlen_q in the case of causal and rotary, cos/sin won't be long enough
            (
                (
                    seqlen_k
                    - (seqlen_q if (causal or local) and rotary_dim > 1 else seqlen_new)
                    + 1
                )
                if new_kv
                else (seqlen_k + 1)
            ),
            (batch_size,),
            dtype=torch.int32,
            device=device,
        )
        if has_leftpad:
            cache_leftpad = torch.cat(
                [
                    (
                        torch.randint(
                            0,
                            cache_seqlens[i].item(),
                            (1,),
                            dtype=torch.int32,
                            device=device,
                        )
                        if cache_seqlens[i].item() > 0
                        else torch.zeros(1, dtype=torch.int32, device=device)
                    )
                    for i in range(batch_size)
                ]
            )
        else:
            cache_leftpad = None
        if has_batch_idx:
            cache_batch_idx = torch.randperm(
                batch_size_cache, dtype=torch.int32, device=device
            )[:batch_size]
        else:
            cache_batch_idx = None
        arange = rearrange(torch.arange(seqlen_k, device=device), "s -> 1 s")
        cache_seqlens_expanded = rearrange(cache_seqlens, "b -> b 1")
        if not new_kv:
            key_padding_mask = arange < cache_seqlens_expanded
        else:
            k_new_seqlens = (
                key_new_padding_mask.sum(-1, keepdims=True) if varlen_q else seqlen_new
            )
            key_padding_mask = arange < cache_seqlens_expanded + k_new_seqlens
        if has_leftpad:
            key_padding_mask = torch.logical_and(
                key_padding_mask,
                arange >= cache_leftpad.unsqueeze(-1).expand(-1, seqlen_k),
            )
        # cache_seqlens = torch.tensor([64], dtype=torch.int32, device=device)
        rotary_seqlens = cache_seqlens if not has_rotary_seqlens else cache_seqlens // 2
        if rotary_dim > 0:
            angle = (
                torch.rand(
                    seqlen_k if page_size is None else num_blocks * page_size,
                    rotary_dim // 2,
                    device=device,
                )
                * 2
                * math.pi
            )
            cos = torch.cos(angle).to(dtype=dtype_ref).to(dtype).to(dtype_ref)
            sin = torch.sin(angle).to(dtype=dtype_ref).to(dtype).to(dtype_ref)
            if causal or local:
                q_ro = apply_rotary_emb(
                    q,
                    cos,
                    sin,
                    seqlen_offsets=rotary_seqlens,
                    interleaved=rotary_interleaved,
                )
            else:
                q_ro = rearrange(
                    apply_rotary_emb(
                        rearrange(q, "b s h d -> b 1 (s h) d"),
                        cos,
                        sin,
                        seqlen_offsets=rotary_seqlens,
                        interleaved=rotary_interleaved,
                    ),
                    "b 1 (s h) d -> b s h d",
                    s=seqlen_q,
                )
            # q_ro = q
            k_ro = apply_rotary_emb(
                k,
                cos,
                sin,
                seqlen_offsets=rotary_seqlens,
                interleaved=rotary_interleaved,
            )
        else:
            cos, sin = None, None
            q_ro, k_ro = q, k
        # k_cache[:, 64:] = -1
        k_cache_ref = (
            k_cache if not has_batch_idx else k_cache[cache_batch_idx]
        ).clone()
        v_cache_ref = (
            v_cache if not has_batch_idx else v_cache[cache_batch_idx]
        ).clone()
        if new_kv:
            update_mask = torch.logical_and(
                cache_seqlens_expanded <= arange,
                arange < cache_seqlens_expanded + k_new_seqlens,
            )
            k_to_update = rearrange(k_ro, "b s ... -> (b s) ...")
            v_to_update = rearrange(v, "b s ... -> (b s) ...")
            if varlen_q:
                k_to_update = k_to_update[indices_k]
                v_to_update = v_to_update[indices_k]
            k_cache_ref[update_mask] = k_to_update
            v_cache_ref[update_mask] = v_to_update
        k_cache_rep = repeat(
            k_cache_ref, "b s h d -> b s (h g) d", g=nheads // nheads_k
        )
        v_cache_rep = repeat(
            v_cache_ref, "b s h d -> b s (h g) d", g=nheads // nheads_k
        )
        out_ref, _ = attention_ref(
            q_ro,
            k_cache_rep,
            v_cache_rep,
            query_padding_mask,
            key_padding_mask,
            causal=causal,
            qv=qv,
            window_size=window_size,
            learnable_sink=learnable_sink,
            attention_chunk=attention_chunk,
            key_leftpad=cache_leftpad,
        )
        out_pt, _ = attention_ref(
            q_ro,
            k_cache_rep,
            v_cache_rep,
            query_padding_mask,
            key_padding_mask,
            causal=causal,
            qv=qv,
            window_size=window_size,
            learnable_sink=learnable_sink,
            attention_chunk=attention_chunk,
            upcast=False,
            reorder_ops=True,
            key_leftpad=cache_leftpad,
            intermediate_dtype=dtype if dtype == torch.float8_e4m3fn else None,
        )
        q = q.to(dtype)
        q_unpad = q_unpad.to(dtype) if varlen_q else None
        k_cache = k_cache.to(dtype)
        v_cache = v_cache.to(dtype)
        k_cache_paged = k_cache_paged.to(dtype) if page_size is not None else None
        v_cache_paged = v_cache_paged.to(dtype) if page_size is not None else None
        k = k.to(dtype) if k is not None else None
        v = v.to(dtype) if v is not None else None
        k_unpad = k_unpad.to(dtype) if k_unpad is not None else None
        v_unpad = v_unpad.to(dtype) if v_unpad is not None else None
        qv = qv.to(dtype) if qv is not None else None
        qv_unpad = qv_unpad.to(dtype) if (varlen_q and qv is not None) else None
        cos = cos.to(dtype) if cos is not None else None
        sin = sin.to(dtype) if sin is not None else None
        k_cache_saved = k_cache.clone() if page_size is None else k_cache_paged.clone()
        v_cache_saved = v_cache.clone() if page_size is None else v_cache_paged.clone()
        # num_splits_vals = [1, 0]
        num_splits_vals = [1]
        # precompute_metadata_vals = [False, True]
        precompute_metadata_vals = [False]
        for num_splits, precompute_metadata in itertools.product(
            num_splits_vals, precompute_metadata_vals
        ):
            # if precompute_metadata:
            #     scheduler_metadata = get_scheduler_metadata(
            #         batch_size, max_seqlen_q if varlen_q else seqlen_q, seqlen_k, nheads, nheads_k, d,
            #         cache_seqlens, q.dtype, headdim_v=dv, cu_seqlens_q=cu_seqlens_q,
            #         cu_seqlens_k_new=cu_seqlens_k_new, cache_leftpad=cache_leftpad,
            #         max_seqlen_k_new=seqlen_new, page_size=page_size,
            #         causal=causal, window_size=window_size, attention_chunk=attention_chunk,
            #         num_splits=num_splits
            #     )
            # else:
            #     scheduler_metadata = None
            # Repeat to test metadata reuse
            for _ in range(1 if not precompute_metadata else 2):
                if page_size is None:
                    k_cache.copy_(k_cache_saved)
                    v_cache.copy_(v_cache_saved)
                else:
                    k_cache_paged.copy_(k_cache_saved)
                    v_cache_paged.copy_(v_cache_saved)
                # For FA4, use flash_attn_varlen_func directly instead of flash_attn_with_kvcache
                # This matches the pattern from the original FA4 test
                out, lse = flash_attn_varlen_func(
                    q if not varlen_q else q_unpad,
                    k_cache if page_size is None else k_cache_paged,
                    v_cache if page_size is None else v_cache_paged,
                    cu_seqlens_q=cu_seqlens_q,
                    cu_seqlens_k=None,  # FA4 doesn't use cu_seqlens_k for KV cache
                    # max_seqlen_q and max_seqlen_k not needed for FA4
                    seqused_k=cache_seqlens,  # Use cache_seqlens as seqused_k
                    page_table=page_table,
                    causal=causal,
                    window_size=window_size,
                    sinks=learnable_sink,  # FA4 uses learnable_sink, not sinks
                    softcap=0.0,
                    pack_gqa=None,
                    return_softmax_lse=True,
                    ver=4,
                )
                if varlen_q:
                    out = output_pad_fn(out)
                # out = flash_attn_with_kvcache(
                #     q, k_cache, v_cache, cache_seqlens=cache_seqlens, causal=causal, window_size=window_size
                # )
                # out = flash_attn_with_kvcache(q, k_cache, v_cache, causal=causal, window_size=window_size)
                # qk = torch.einsum("bqhd,bkhd->bhqk", q, k_cache_ref)
                # m = qk.amax(-1, keepdim=True)
                # s_tmp = torch.exp((qk - m) / math.sqrt(d))
                # o1 = torch.einsum('bhst,bthd->bshd', s_tmp, v_cache_ref)
                # lse_ref = torch.logsumexp(qk / math.sqrt(d), -1)
                # probs = torch.softmax(qk, dim=-1)
                print(f"Output max diff: {(out - out_ref).abs().max().item()}")
                print(f"Output mean diff: {(out - out_ref).abs().mean().item()}")
                print(f"Pytorch max diff: {(out_pt - out_ref).abs().max().item()}")
                print(f"Pytorch mean diff: {(out_pt - out_ref).abs().mean().item()}")
                # breakpoint()

                # Check that FlashAttention's numerical error is at most twice the numerical error
                # of a Pytorch implementation.
                if new_kv:
                    if page_size is None:
                        k_cache_select = (
                            k_cache.to(dtype_ref)
                            if not has_batch_idx
                            else k_cache.to(dtype_ref)[cache_batch_idx]
                        )
                        v_cache_select = (
                            v_cache.to(dtype_ref)
                            if not has_batch_idx
                            else v_cache.to(dtype_ref)[cache_batch_idx]
                        )
                    else:
                        k_cache_select = rearrange(
                            k_cache_paged.to(dtype_ref)[
                                (
                                    page_table
                                    if not has_batch_idx
                                    else page_table[cache_batch_idx]
                                ).flatten()
                            ],
                            "(b nblocks) block_size ... -> b (nblocks block_size) ...",
                            b=batch_size,
                        )[:, :seqlen_k].to(dtype_ref)
                        v_cache_select = rearrange(
                            v_cache_paged.to(dtype_ref)[
                                (
                                    page_table
                                    if not has_batch_idx
                                    else page_table[cache_batch_idx]
                                ).flatten()
                            ],
                            "(b nblocks) block_size ... -> b (nblocks block_size) ...",
                            b=batch_size,
                        )[:, :seqlen_k].to(dtype_ref)
                    k_cache_ref = k_cache_ref.to(dtype).to(dtype_ref)
                    v_cache_ref = v_cache_ref.to(dtype).to(dtype_ref)
                    if dtype is not torch.float8_e4m3fn:
                        assert torch.equal(v_cache_select, v_cache_ref)
                    else:
                        assert torch.allclose(
                            v_cache_select, v_cache_ref, rtol=1e-3, atol=1e-3
                        )
                    # breakpoint()
                    # if rotary_dim == 0 and dtype is not torch.float8_e4m3fn:
                    if rotary_dim == 0:
                        assert torch.equal(k_cache_select, k_cache_ref)
                    else:
                        # if not torch.allclose(k_cache_select, k_cache_ref, rtol=1e-3, atol=1e-3):
                        #     breakpoint()
                        if dtype is not torch.float8_e4m3fn:
                            assert torch.allclose(
                                k_cache_select, k_cache_ref, rtol=1e-3, atol=1e-3
                            )
                        else:
                            assert torch.allclose(
                                k_cache_select, k_cache_ref, rtol=1e-1, atol=1e-1
                            )
                mult = 4 if dtype == torch.float8_e4m3fn else 2
                assert (out - out_ref).abs().max().item() <= mult * (
                    out_pt - out_ref
                ).abs().max().item() + 1e-5
                mult_mean = 3 if dtype == torch.float8_e4m3fn else 1.5
                assert (out - out_ref).abs().mean().item() <= mult_mean * (
                    out_pt - out_ref
                ).abs().mean().item()


def _generate_block_kvcache(
    seqlen_k, page_size, batch_size, nheads_k, d, dv, device, dtype, dtype_ref
):
    num_blocks = math.ceil(seqlen_k / page_size) * batch_size * 3
    k_cache_paged = (
        torch.randn(num_blocks, page_size, nheads_k, d, device=device, dtype=dtype_ref)
        .to(dtype)
        .to(dtype_ref)
    )
    v_cache_paged = (
        torch.randn(num_blocks, page_size, nheads_k, dv, device=device, dtype=dtype_ref)
        .to(dtype)
        .to(dtype_ref)
    )
    page_table = rearrange(
        torch.randperm(num_blocks, dtype=torch.int32, device=device),
        "(b nblocks) -> b nblocks",
        b=batch_size,
    )
    k_cache = rearrange(
        k_cache_paged[page_table.flatten()],
        "(b nblocks) block_size ... -> b (nblocks block_size) ...",
        b=batch_size,
    )[:, :seqlen_k]
    v_cache = rearrange(
        v_cache_paged[page_table.flatten()],
        "(b nblocks) block_size ... -> b (nblocks block_size) ...",
        b=batch_size,
    )[:, :seqlen_k]
    return k_cache, v_cache, page_table, k_cache_paged, v_cache_paged, num_blocks


@pytest.mark.skipif(
    not is_sm100_or_sm110_supported(),
    reason="flash_attn.cute implements qv on SM100/SM110 only (not SM120).",
)
@pytest.mark.parametrize(
    "seqlen_q,seqlen_k,nheads,nheads_k,num_splits",
    [
        (*sequence_shape, *head_config)
        for sequence_shape, head_config in itertools.product(
            [
                (1, 128),  # plain decode
                (4, 1024),  # speculative decode (multiple q rows per request)
                (64, 800),  # chunked extend
                (16, 20000),  # long context
            ],
            [
                (8, 1, 1),  # DeepSeek-style MQA, tile-compatible head ratio
                (8, 4, 1),  # GQA
                (20, 1, 0),  # GLM-4.7-Flash TP1, padded head ratio
            ],
        )
    ]
    + [
        pytest.param(1, 128, 10, 1, 0, id="glm-tp2"),
        pytest.param(1, 128, 5, 1, 0, id="glm-tp4"),
    ],
)
def test_flash_attn_varlen_qv_deepseek_absorbed(
    seqlen_q, seqlen_k, nheads, nheads_k, num_splits
):
    """Absorbed-MLA FA4 shape: rope q/k head_dim 64, latent v/qv head_dim 512,
    varlen q over a paged KV cache. Mirrors the production calls in
    flashattention_backend.py, where extend (flash_attn_varlen_func) and decode
    (flash_attn_with_kvcache) share this qv-threaded path.

    The (20, 1, 0) case is the GLM-4.7-Flash TP1 shape: a 20:1 head ratio is
    incompatible with the MLA kernel's 128-row cluster tile, so the SGLang
    wrapper must pad each KV group to 32 q heads and crop the output, and must
    coerce num_splits=0 (the production non-deterministic decode default) to 1
    because FA4 MLA has no split-KV. Without the wrapper fix this case dies on
    "split kv not supported with qv" (num_splits=0) or the cluster_tile_m ratio
    assert in flash_fwd_mla_sm100.py (num_splits=1).
    """
    device = "cuda"
    dtype = torch.bfloat16
    torch.random.manual_seed(seqlen_q + seqlen_k)
    batch_size = 5
    d, dv = 64, 512
    page_size = 128

    q = torch.randn(batch_size, seqlen_q, nheads, d, device=device, dtype=dtype)
    qv = torch.randn(batch_size, seqlen_q, nheads, dv, device=device, dtype=dtype)
    k_cache, v_cache, page_table, k_cache_paged, v_cache_paged, _ = (
        _generate_block_kvcache(
            seqlen_k, page_size, batch_size, nheads_k, d, dv, device, dtype, dtype
        )
    )
    cache_seqlens = torch.randint(
        seqlen_q, seqlen_k + 1, (batch_size,), dtype=torch.int32, device=device
    )
    cache_seqlens[0] = seqlen_k
    cu_seqlens_q = (
        torch.arange(batch_size + 1, dtype=torch.int32, device=device) * seqlen_q
    )

    out_unpad, lse_unpad = flash_attn_varlen_func(
        rearrange(q, "b s h d -> (b s) h d"),
        k_cache_paged,
        v_cache_paged,
        qv=rearrange(qv, "b s h d -> (b s) h d"),
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=None,  # KV comes from the paged cache via seqused_k
        seqused_k=cache_seqlens,
        page_table=page_table,
        causal=True,
        num_splits=num_splits,
        return_softmax_lse=True,
        ver=4,
    )
    assert out_unpad.shape == (batch_size * seqlen_q, nheads, dv)
    assert lse_unpad.shape == (batch_size * seqlen_q, nheads)
    out = rearrange(out_unpad, "(b s) h d -> b s h d", b=batch_size)

    # Decode enters through the flash_attn_with_kvcache wrapper; it must
    # thread qv/num_splits down to the same varlen kernel call bit-for-bit.
    out_kvcache, lse_kvcache = flash_attn_with_kvcache(
        q=rearrange(q, "b s h d -> (b s) h d"),
        k_cache=k_cache_paged,
        v_cache=v_cache_paged,
        qv=rearrange(qv, "b s h d -> (b s) h d"),
        page_table=page_table,
        cache_seqlens=cache_seqlens,
        cu_seqlens_q=cu_seqlens_q,
        max_seqlen_q=seqlen_q,
        causal=True,
        num_splits=num_splits,
        return_softmax_lse=True,
        ver=4,
    )
    assert torch.equal(out_kvcache, out_unpad)
    assert torch.equal(lse_kvcache, lse_unpad)

    key_padding_mask = rearrange(
        torch.arange(seqlen_k, device=device), "s -> 1 s"
    ) < rearrange(cache_seqlens, "b -> b 1")
    k_rep = repeat(k_cache, "b s h d -> b s (h g) d", g=nheads // nheads_k)
    v_rep = repeat(v_cache, "b s h d -> b s (h g) d", g=nheads // nheads_k)
    scores = torch.einsum(
        "bthd,bshd->bhts", q.float() / math.sqrt(d + dv), k_rep.float()
    )
    scores += torch.einsum(
        "bthd,bshd->bhts", qv.float() / math.sqrt(d + dv), v_rep.float()
    )
    scores.masked_fill_(rearrange(~key_padding_mask, "b s -> b 1 1 s"), float("-inf"))
    scores.masked_fill_(
        construct_local_mask(
            seqlen_q,
            seqlen_k,
            (None, 0),
            key_padding_mask=key_padding_mask,
            device=device,
        ),
        float("-inf"),
    )
    lse_ref = rearrange(torch.logsumexp(scores, dim=-1), "b h s -> (b s) h")
    torch.testing.assert_close(lse_unpad, lse_ref, rtol=1e-4, atol=1e-4)
    out_ref, _ = attention_ref(
        q, k_rep, v_rep, None, key_padding_mask, causal=True, qv=qv
    )
    out_pt, _ = attention_ref(
        q,
        k_rep,
        v_rep,
        None,
        key_padding_mask,
        causal=True,
        qv=qv,
        upcast=False,
        reorder_ops=True,
    )

    print(f"Output max diff: {(out - out_ref).abs().max().item()}")
    print(f"Pytorch max diff: {(out_pt - out_ref).abs().max().item()}")
    assert (out - out_ref).abs().max().item() <= 2 * (
        out_pt - out_ref
    ).abs().max().item() + 1e-5
    assert (out - out_ref).abs().mean().item() <= 1.5 * (
        out_pt - out_ref
    ).abs().mean().item()


@pytest.mark.skipif(
    not is_sm100_or_sm110_supported(),
    reason="flash_attn.cute implements qv on SM100/SM110 only (not SM120).",
)
def test_flash_attn_qv_paged_decode_cuda_graph():
    device = "cuda"
    dtype = torch.bfloat16
    batch_size, seqlen_q, seqlen_k = 2, 1, 128
    nheads, nheads_k, d, dv = 20, 1, 64, 512
    torch.random.manual_seed(0)

    q = torch.randn(batch_size, nheads, d, device=device, dtype=dtype)
    qv = torch.randn(batch_size, nheads, dv, device=device, dtype=dtype)
    _, _, page_table, k_cache_paged, v_cache_paged, _ = _generate_block_kvcache(
        seqlen_k,
        128,
        batch_size,
        nheads_k,
        d,
        dv,
        device,
        dtype,
        dtype,
    )
    cache_seqlens = torch.full(
        (batch_size,), seqlen_k, dtype=torch.int32, device=device
    )
    cu_seqlens_q = torch.arange(batch_size + 1, dtype=torch.int32, device=device)

    def run(q_input, qv_input):
        return flash_attn_with_kvcache(
            q=q_input,
            k_cache=k_cache_paged,
            v_cache=v_cache_paged,
            qv=qv_input,
            page_table=page_table,
            cache_seqlens=cache_seqlens,
            cu_seqlens_q=cu_seqlens_q,
            max_seqlen_q=seqlen_q,
            causal=True,
            num_splits=0,
            return_softmax_lse=True,
            ver=4,
        )

    warmup_stream = torch.cuda.Stream()
    warmup_stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(warmup_stream):
        run(q, qv)
    torch.cuda.current_stream().wait_stream(warmup_stream)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        graph_out, graph_lse = run(q, qv)

    q_replay = torch.randn_like(q)
    qv_replay = torch.randn_like(qv)
    q.copy_(q_replay)
    qv.copy_(qv_replay)
    graph.replay()
    torch.cuda.synchronize()
    replay_out, replay_lse = graph_out.clone(), graph_lse.clone()

    eager_out, eager_lse = run(q_replay, qv_replay)
    torch.testing.assert_close(replay_out, eager_out, rtol=0, atol=0)
    torch.testing.assert_close(replay_lse, eager_lse, rtol=0, atol=0)


@pytest.mark.skipif(
    not is_sm100_or_sm110_supported(),
    reason="The dedicated hd256 kernel runs on SM100/SM110 only.",
)
@pytest.mark.parametrize("strided_input", ["q", "k", "v"])
def test_flash_attn_hd256_noncontiguous_inputs(strided_input):
    device = "cuda"
    dtype = torch.bfloat16
    batch_size, seqlen_q, seqlen_k, nheads, d = 2, 4, 128, 4, 256
    torch.random.manual_seed(0)

    inputs = {}
    for name, seqlen in (("q", seqlen_q), ("k", seqlen_k), ("v", seqlen_k)):
        fused = torch.randn(
            batch_size * seqlen,
            nheads * 2,
            d,
            device=device,
            dtype=dtype,
        )
        view = fused[:, ::2, :]
        inputs[name] = view if name == strided_input else view.contiguous()

    strided = inputs[strided_input]
    assert not strided.is_contiguous()
    assert strided.stride(-1) == 1

    cu_seqlens_q = (
        torch.arange(batch_size + 1, dtype=torch.int32, device=device) * seqlen_q
    )
    cu_seqlens_k = (
        torch.arange(batch_size + 1, dtype=torch.int32, device=device) * seqlen_k
    )
    dense_inputs = {name: tensor.contiguous() for name, tensor in inputs.items()}

    out, lse = flash_attn_varlen_func(
        inputs["q"],
        inputs["k"],
        inputs["v"],
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        max_seqlen_q=seqlen_q,
        max_seqlen_k=seqlen_k,
        num_splits=1,
        pack_gqa=False,
        return_softmax_lse=True,
        ver=4,
    )
    out_dense, lse_dense = flash_attn_varlen_func(
        dense_inputs["q"],
        dense_inputs["k"],
        dense_inputs["v"],
        cu_seqlens_q=cu_seqlens_q,
        cu_seqlens_k=cu_seqlens_k,
        max_seqlen_q=seqlen_q,
        max_seqlen_k=seqlen_k,
        num_splits=1,
        pack_gqa=False,
        return_softmax_lse=True,
        ver=4,
    )
    assert torch.equal(out, out_dense)
    assert torch.equal(lse, lse_dense)


def _gemma4_fp8_kv_inputs(lengths, q_len, page_size, seed, dim=512):
    """Gemma-4 shapes on an fp8 cache: 32 q heads with 4 kv heads at hd 512
    (full attention) or 16 kv heads at hd 256 (sliding window)."""
    torch.manual_seed(seed)
    batch, q_heads, kv_heads = len(lengths), 32, {512: 4, 256: 16}[dim]
    pages_per_seq = (max(lengths) + page_size - 1) // page_size
    table = torch.randperm(batch * pages_per_seq, device="cuda")
    cache_shape = (batch * pages_per_seq, page_size, kv_heads, dim)
    return dict(
        q=torch.randn(batch * q_len, q_heads, dim, device="cuda").bfloat16() * 0.3,
        k=torch.randn(cache_shape, device="cuda").to(torch.float8_e4m3fn),
        v=torch.randn(cache_shape, device="cuda").to(torch.float8_e4m3fn),
        page_table=table.reshape(batch, -1).int(),
        cache_seqlens=torch.tensor(lengths, device="cuda", dtype=torch.int32),
        cu_seqlens_q=torch.arange(0, (batch + 1) * q_len, q_len, device="cuda").int(),
        # Distinct per (request, kv head), so a wrong descale index fails.
        k_descale=torch.rand(batch, kv_heads, device="cuda") * 0.25 + 0.25,
        v_descale=torch.rand(batch, kv_heads, device="cuda") * 1.5 + 0.5,
    )


def _fp8_kv_reference(inputs, q_lens, window=None, q=None, images=()):
    """fp32 causal (optionally sliding-window) attention over the dequantized
    cache, chunked over queries. q_lens is one length for every request or one
    per request; images lists (begin, end) key ranges of request 0 whose
    tokens see each other bidirectionally, before the window applies."""
    q = inputs["q"] if q is None else q
    k, v, table = (inputs[name] for name in ("k", "v", "page_table"))
    kv_heads, dim = k.shape[-2:]
    group = q.shape[1] // kv_heads
    lengths = inputs["cache_seqlens"].tolist()
    if isinstance(q_lens, int):
        q_lens = [q_lens] * len(lengths)
    outs = []
    q_start = 0
    for b, (length, q_len) in enumerate(zip(lengths, q_lens)):
        # Gather as bytes: advanced indexing has no fp8 kernel.
        kb, vb = [
            x.view(torch.uint8)[table[b].long()]
            .view(x.dtype)
            .reshape(-1, kv_heads, dim)[:length]
            .float()
            * inputs[name][b][None, :, None]
            for x, name in ((k, "k_descale"), (v, "v_descale"))
        ]
        kb = kb.repeat_interleave(group, dim=1)
        vb = vb.repeat_interleave(group, dim=1)
        qb = q[q_start : q_start + q_len].float()
        q_start += q_len
        pos = torch.arange(q_len, device="cuda") + length - q_len
        keys = torch.arange(length, device="cuda")
        for start in range(0, q_len, 512):
            rows = pos[start : start + 512]
            scores = torch.einsum("qhd,khd->hqk", qb[start : start + 512], kb)
            mask = keys[None, :] <= rows[:, None]
            for begin, end in images if b == 0 else ():
                mask[(rows >= begin) & (rows <= end), begin : end + 1] = True
            if window is not None:
                mask &= keys[None, :] >= rows[:, None] - window
            scores.masked_fill_(~mask[None], -torch.inf)
            outs.append(torch.einsum("hqk,khd->qhd", scores.softmax(-1), vb))
    return torch.cat(outs)


def _assert_fp8_kv_close(out, ref, fp8_mma):
    """Bound both peak and mean error for the lower-precision FP8 WGMMA sums."""
    if not fp8_mma:
        torch.testing.assert_close(out.float(), ref, atol=0.01, rtol=0.01)
        return
    err = (out.float() - ref).abs()
    assert err.max().item() <= 0.06, f"max abs error {err.max().item()}"
    assert err.mean().item() <= 2.5e-3, f"mean abs error {err.mean().item()}"


@unittest.skipUnless(
    torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9,
    "Requires Hopper",
)
class TestFlashAttention4SM90(CustomTestCase):
    def test_fp8_kv_cache_matches_dequantized_reference(self):
        """bf16 Q against an fp8 e4m3 cache matches fp32 attention on the dequantized cache.

        Covers both K/V producers (TMA at page 64, cp.async at page 1), both
        consumer schedules, split-KV with empty splits, decode, MTP verify and
        chunked prefill over a cached prefix, at hd 512 (full attention: FP8 MMA
        at page 64 with intra-WG overlap, otherwise V cast per warpgroup half)
        and hd 256 (Gemma-4 sliding window, V cast whole).
        """
        cases = (
            # page_size, q_len, cache lengths, num_splits, intra_wg_overlap
            (1, 1, (7, 1103), 1, True),
            (64, 1, (7, 1103), 3, True),
            (64, 5, (9, 1103), 1, False),
            (1, 5, (9, 1103), 3, False),
            (64, 2048, (2100, 3000), 1, True),
            (1, 2048, (2100, 3000), 1, False),
            (64, 8192, (9000,), 1, True),
        )
        for (dim, window), (
            page_size,
            q_len,
            lengths,
            splits,
            overlap,
        ) in itertools.product(((512, None), (256, 1023)), cases):
            with self.subTest(
                dim=dim, page=page_size, q_len=q_len, splits=splits, overlap=overlap
            ):
                inputs = _gemma4_fp8_kv_inputs(
                    lengths, q_len, page_size, seed=q_len, dim=dim
                )
                out, *_ = _flash_attn_fwd(
                    inputs["q"],
                    inputs["k"],
                    inputs["v"],
                    cu_seqlens_q=inputs["cu_seqlens_q"],
                    seqused_k=inputs["cache_seqlens"],
                    max_seqlen_q=q_len,
                    page_table=inputs["page_table"],
                    softmax_scale=1.0,
                    causal=True,
                    window_size_left=window,
                    scales=TensorwiseScales(
                        k=inputs["k_descale"], v=inputs["v_descale"]
                    ),
                    num_splits=splits,
                    intra_wg_overlap=overlap,
                )
                self.assertEqual(out.dtype, torch.bfloat16)
                _assert_fp8_kv_close(
                    out,
                    _fp8_kv_reference(inputs, q_len, window),
                    fp8_mma=dim == 512 and page_size == 64 and overlap,
                )

    def test_fp8_kv_cache_fp16_q(self):
        """FP16 Q keeps the cast path's accuracy for both TMA and cp.async pages."""
        for page_size in (64, 1):
            with self.subTest(page=page_size):
                inputs = _gemma4_fp8_kv_inputs((2100, 3000), 2048, page_size, seed=2)
                q = torch.randn_like(inputs["q"], dtype=torch.float16) * 0.3
                out, *_ = _flash_attn_fwd(
                    q,
                    inputs["k"],
                    inputs["v"],
                    cu_seqlens_q=inputs["cu_seqlens_q"],
                    seqused_k=inputs["cache_seqlens"],
                    max_seqlen_q=2048,
                    page_table=inputs["page_table"],
                    softmax_scale=1.0,
                    causal=True,
                    scales=TensorwiseScales(
                        k=inputs["k_descale"], v=inputs["v_descale"]
                    ),
                )
                self.assertEqual(out.dtype, torch.float16)
                _assert_fp8_kv_close(
                    out, _fp8_kv_reference(inputs, 2048, q=q), fp8_mma=False
                )

    def test_fp8_kv_cache_rejects_smem_pv(self):
        """The fp8 staging tile needs P in registers; an explicit SS PV is refused."""
        inputs = _gemma4_fp8_kv_inputs((65,), q_len=1, page_size=64, seed=0)
        with self.assertRaisesRegex(NotImplementedError, "mma_pv_is_rs=False"):
            _flash_attn_fwd(
                inputs["q"],
                inputs["k"],
                inputs["v"],
                cu_seqlens_q=inputs["cu_seqlens_q"],
                seqused_k=inputs["cache_seqlens"],
                max_seqlen_q=1,
                page_table=inputs["page_table"],
                causal=True,
                mma_pv_is_rs=False,
            )

    def test_fp8_kv_cache_image_mask(self):
        """An image-bearing prefill reads the fp8 cache on every Gemma-4 layer.

        With image tokens in the batch the backend runs the hd256 sliding
        layers on FA4 too (mask_mod needs it), so the FP8 cast must handle both
        head dims under the image mask. Mirrors test_image_mask on an fp8 cache.
        """
        for dim, window in ((256, 31), (512, -1)):
            for splits, pack in ((1, True), (3, False)):
                with self.subTest(dim=dim, splits=splits, pack=pack):
                    lengths, qlens = (1137, 19), (81, 19)
                    inputs = _gemma4_fp8_kv_inputs(lengths, 81, 64, seed=123, dim=dim)
                    q = inputs["q"][:100]
                    cu_q = torch.tensor([0, 81, 100], device="cuda", dtype=torch.int32)
                    ranges = torch.full((100, 2), -1, device="cuda", dtype=torch.int32)
                    prefix = lengths[0] - qlens[0]
                    images = ((prefix + 3, prefix + 47), (prefix + 55, prefix + 73))
                    for begin, end in images:
                        ranges[begin - prefix : end + 1 - prefix] = torch.tensor(
                            [begin, end], device="cuda"
                        )
                    out = flash_attn_with_kvcache(
                        q,
                        inputs["k"],
                        inputs["v"],
                        page_table=inputs["page_table"],
                        cache_seqlens=inputs["cache_seqlens"],
                        cu_seqlens_q=cu_q,
                        max_seqlen_q=81,
                        softmax_scale=1.0,
                        causal=False,
                        k_descale=inputs["k_descale"],
                        v_descale=inputs["v_descale"],
                        num_splits=splits,
                        pack_gqa=pack,
                        mask_mod=make_image_mask_mod(window),
                        aux_tensors=[ranges, cu_q],
                        ver=4,
                    )
                    ref = _fp8_kv_reference(
                        inputs,
                        qlens,
                        window=window if window >= 0 else None,
                        q=q,
                        images=images,
                    )
                    _assert_fp8_kv_close(out, ref, fp8_mma=dim == 512)

    def test_fp8_kv_cache_key_split(self):
        # Alternate which warpgroup owns the maximum. V selects the first
        # half's probability mass, including on partially masked pages.
        q_len, length = 65, 128
        inputs = _gemma4_fp8_kv_inputs((length,), q_len, 64, seed=0)
        q = inputs["q"].zero_()
        q[::2, :, 0] = 1
        q[1::2, :, 0] = -1
        k = torch.zeros_like(inputs["k"], dtype=torch.float32)
        k[:, :32, :, 0] = 2
        k[:, 32:, :, 0] = -2
        v = torch.zeros_like(k)
        v[:, :32] = 1
        out, lse, *_ = _flash_attn_fwd(
            q,
            k.to(torch.float8_e4m3fn),
            v.to(torch.float8_e4m3fn),
            cu_seqlens_q=inputs["cu_seqlens_q"],
            seqused_k=inputs["cache_seqlens"],
            max_seqlen_q=q_len,
            page_table=inputs["page_table"],
            softmax_scale=1.0,
            causal=True,
            scales=TensorwiseScales(
                k=torch.ones_like(inputs["k_descale"]),
                v=torch.ones_like(inputs["v_descale"]),
            ),
            num_splits=1,
            return_lse=True,
        )
        scores = q[:, :1, 0].float() * k[:, :, 0, 0].flatten()
        mask = torch.ones_like(scores, dtype=torch.bool).triu(length - q_len + 1)
        scores.masked_fill_(mask, -torch.inf)
        ref = scores.softmax(-1) @ v[:, :, 0, 0].flatten()
        ref_lse = scores.logsumexp(-1)
        torch.testing.assert_close(
            out.float(), ref[:, None, None].expand_as(out), atol=0.005, rtol=0
        )
        torch.testing.assert_close(lse, ref_lse.expand_as(lse), atol=1e-4, rtol=0)

    def test_fp8_kv_cache_long_tail(self):
        """FP8 MMA at 64k context: the newest key scores 13, the other 65,535
        score 0. Their probabilities (e^-13 of the max) are below e4m3's range
        after the P scale and must reach PV through the e5m2 residual term
        (V = 1 everywhere gives 1; dropped, it gives 0.87)."""
        length = 65536
        inputs = _gemma4_fp8_kv_inputs((length,), 1, 64, seed=0)
        one, thirteen = (
            torch.tensor(x, device="cuda").to(torch.float8_e4m3fn).view(torch.uint8)
            for x in (1.0, 13.0)
        )
        q = torch.zeros_like(inputs["q"])
        q[..., 0] = 1.0
        newest = (inputs["page_table"][0, -1].item(), (length - 1) % 64)
        k, v = (inputs[x].view(torch.uint8) for x in ("k", "v"))
        k.zero_()
        k[newest[0], newest[1], :, 0] = thirteen
        inputs.update(q=q, k_descale=torch.ones_like(inputs["k_descale"]))
        inputs["v_descale"] = torch.ones_like(inputs["v_descale"])
        for newest_v in (1.0, 0.0):
            with self.subTest(newest_v=newest_v):
                v.copy_(one.expand_as(v))
                if newest_v == 0.0:
                    v[newest[0], newest[1]] = 0
                out, *_ = _flash_attn_fwd(
                    q,
                    inputs["k"],
                    inputs["v"],
                    cu_seqlens_q=inputs["cu_seqlens_q"],
                    seqused_k=inputs["cache_seqlens"],
                    max_seqlen_q=1,
                    page_table=inputs["page_table"],
                    softmax_scale=1.0,
                    causal=True,
                    scales=TensorwiseScales(
                        k=inputs["k_descale"], v=inputs["v_descale"]
                    ),
                    num_splits=1,
                )
                ref = _fp8_kv_reference(inputs, 1)
                # newest_v=0: ref = 0.129, the tail's share of the mass.
                torch.testing.assert_close(out.float(), ref, atol=0.01, rtol=0.0)

    def test_fp8_kv_cache_q_range(self):
        """FP8 MMA with Q outside e4m3's range. Small: every component at
        +-2^-11 rounds to 0 in e4m3, so the scores must come from the e5m2
        residual (dropped, every score is 0 and attention goes uniform). Large:
        components of +-480 and +-512 saturate the high term at 448, and the
        residual must carry the rest exactly."""
        cases = (
            # name, |q| values, softmax_scale (scores of a few units)
            ("small", (2.0**-11,), 1024.0),
            ("large", (480.0, 512.0), 1.0 / 256),
        )
        for name, mags, softmax_scale in cases:
            for q_len, lengths in ((1, (7, 1103)), (64, (100, 1103))):
                with self.subTest(q=name, q_len=q_len):
                    inputs = _gemma4_fp8_kv_inputs(lengths, q_len, 64, seed=3)
                    q = inputs["q"].sign()
                    pick = torch.randint(len(mags), q.shape, device="cuda")
                    q = q * torch.tensor(mags, device="cuda", dtype=q.dtype)[pick]
                    out, *_ = _flash_attn_fwd(
                        q,
                        inputs["k"],
                        inputs["v"],
                        cu_seqlens_q=inputs["cu_seqlens_q"],
                        seqused_k=inputs["cache_seqlens"],
                        max_seqlen_q=q_len,
                        page_table=inputs["page_table"],
                        softmax_scale=softmax_scale,
                        causal=True,
                        scales=TensorwiseScales(
                            k=inputs["k_descale"], v=inputs["v_descale"]
                        ),
                        num_splits=1,
                    )
                    ref = _fp8_kv_reference(inputs, q_len, q=q.float() * softmax_scale)
                    _assert_fp8_kv_close(out, ref, fp8_mma=True)

    def _two_key_fp8_kv_inputs(self, batch, k0, dtype, page_size):
        """Two keys per request, k0 and -k0, with V rows of ones and zeros:
        every output element is the weight of key 0."""
        inputs = _gemma4_fp8_kv_inputs((2,) * batch, 1, page_size, seed=5)
        k = torch.zeros(inputs["k"].shape, device="cuda")
        # Pages hold consecutive tokens of one request: key 0 is its first slot.
        first = inputs["page_table"][:, 0].long()
        second = first if page_size > 1 else inputs["page_table"][:, 1].long()
        k[first, 0], k[second, 1 % page_size] = k0, -k0
        v = torch.zeros_like(k)
        v[first, 0] = 1.0
        inputs["k"], inputs["v"] = k.to(torch.float8_e4m3fn), v.to(torch.float8_e4m3fn)
        inputs["v_descale"] = torch.ones_like(inputs["v_descale"])
        inputs["q"] = torch.zeros_like(inputs["q"], dtype=dtype)
        return inputs

    def _two_key_weight(self, inputs):
        out, *_ = _flash_attn_fwd(
            inputs["q"],
            inputs["k"],
            inputs["v"],
            cu_seqlens_q=inputs["cu_seqlens_q"],
            seqused_k=inputs["cache_seqlens"],
            max_seqlen_q=1,
            page_table=inputs["page_table"],
            softmax_scale=1.0,
            causal=True,
            scales=TensorwiseScales(k=inputs["k_descale"], v=inputs["v_descale"]),
            num_splits=1,
        )
        return out.float()

    def test_fp8_kv_cache_adjacent_q_values(self):
        """Adjacent Q values must give scores of +1 and -1 instead of a tie.
        Cover bf16 FP8 MMA and both page sizes of the fp16 cast path."""
        k0 = torch.zeros(512, device="cuda")
        k0[0], k0[1] = 16.0, -16.0
        binades = torch.arange(-6, 9, device="cuda", dtype=torch.float32)
        heads = torch.arange(32, device="cuda", dtype=torch.float32)
        for dtype, bits, page_size in (
            (torch.bfloat16, 7, 64),
            (torch.float16, 10, 64),
            (torch.float16, 10, 1),
        ):
            with self.subTest(dtype=dtype, page=page_size):
                inputs = self._two_key_fp8_kv_inputs(len(binades), k0, dtype, page_size)
                ulp = torch.exp2(binades - bits)[:, None]
                # Odd mantissas below 1.5, so the top binade stays under 448.
                upper = torch.exp2(binades)[:, None] * (
                    1 + (2 * heads[None, :] + 1) * 2 ** (bits - 7) / 2**bits
                )
                sign = torch.where(heads % 2 == 0, 1.0, -1.0)[None, :]
                q = torch.zeros(len(binades), 32, 512, device="cuda")
                q[..., 0], q[..., 1] = sign * upper, sign * (upper - ulp)
                inputs["q"] = q.to(dtype)
                self.assertTrue(torch.equal(inputs["q"].float(), q))
                # score = +-16 * ulp * descale = +-1
                inputs["k_descale"] = (1 / (16 * ulp)).expand(-1, 4).contiguous()
                weight = self._two_key_weight(inputs)
                expected = torch.sigmoid(2 * sign).expand(len(binades), -1)
                torch.testing.assert_close(
                    weight, expected[..., None].expand_as(weight), atol=0.01, rtol=0
                )

    def test_fp8_kv_cache_mask_paths_bit_identical(self):
        """A text request gets the same bits whether it runs alone (causal) or
        batched with an image request (image mask_mod), as deterministic
        inference requires: both mask paths reduce QK in the same order."""
        lengths = (1137, 1100)
        inputs = _gemma4_fp8_kv_inputs(lengths, 81, 64, seed=7)
        q = inputs["q"][:100]
        cu_q = torch.tensor([0, 81, 100], device="cuda", dtype=torch.int32)
        ranges = torch.full((100, 2), -1, device="cuda", dtype=torch.int32)
        prefix = lengths[0] - 81
        ranges[3:48] = torch.tensor([prefix + 3, prefix + 47], device="cuda")
        common = dict(softmax_scale=1.0, num_splits=1, pack_gqa=False, ver=4)
        batched = flash_attn_with_kvcache(
            q,
            inputs["k"],
            inputs["v"],
            page_table=inputs["page_table"],
            cache_seqlens=inputs["cache_seqlens"],
            cu_seqlens_q=cu_q,
            max_seqlen_q=81,
            causal=False,
            k_descale=inputs["k_descale"],
            v_descale=inputs["v_descale"],
            mask_mod=make_image_mask_mod(-1),
            aux_tensors=[ranges, cu_q],
            **common,
        )
        alone = flash_attn_with_kvcache(
            q[81:],
            inputs["k"],
            inputs["v"],
            page_table=inputs["page_table"][1:],
            cache_seqlens=inputs["cache_seqlens"][1:],
            cu_seqlens_q=torch.tensor([0, 19], device="cuda", dtype=torch.int32),
            max_seqlen_q=19,
            causal=True,
            k_descale=inputs["k_descale"][1:],
            v_descale=inputs["v_descale"][1:],
            **common,
        )
        self.assertTrue(torch.equal(batched[81:], alone))

    def test_fp8_kv_cache_decode_replays_in_cuda_graph(self):
        """A captured FP8-KV decode reads the cache and descales afresh on replay."""
        inputs = _gemma4_fp8_kv_inputs((1103, 4100, 17), q_len=1, page_size=64, seed=0)

        def run():
            return flash_attn_with_kvcache(
                inputs["q"],
                inputs["k"],
                inputs["v"],
                page_table=inputs["page_table"],
                cache_seqlens=inputs["cache_seqlens"],
                cu_seqlens_q=inputs["cu_seqlens_q"],
                max_seqlen_q=1,
                softmax_scale=1.0,
                causal=True,
                k_descale=inputs["k_descale"],
                v_descale=inputs["v_descale"],
                num_splits=0,
                ver=4,
            )

        run()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = run()
        fresh = _gemma4_fp8_kv_inputs((1103, 4100, 17), q_len=1, page_size=64, seed=1)
        for name in ("q", "k", "v", "k_descale", "v_descale"):
            inputs[name].copy_(fresh[name])
        graph.replay()
        _assert_fp8_kv_close(out, _fp8_kv_reference(inputs, 1), fp8_mma=True)

    def test_paged_attention(self):
        cases = (
            (1, 1, 0, True),
            (64, 1, 1, True),
            (128, 17, 1, True),
            (128, 1, 3, True),
            (64, 3, 3, False),
        )
        for (dim, kv_heads, window), (
            page_size,
            q_len,
            splits,
            pack,
        ) in itertools.product(((256, 16, (1023, 0)), (512, 4, (-1, -1))), cases):
            with self.subTest(
                dim=dim, page=page_size, q_len=q_len, splits=splits, pack=pack
            ):
                torch.manual_seed(42)
                lengths = (max(q_len, 7), 1103)
                pages_per_seq = (max(lengths) + page_size - 1) // page_size
                table = (
                    torch.randperm(2 * pages_per_seq, device="cuda")
                    .reshape(2, -1)
                    .int()
                )
                q = (
                    torch.randn(2 * q_len, 32, dim, device="cuda", dtype=torch.bfloat16)
                    * 0.3
                )
                k = (
                    torch.randn(
                        2 * pages_per_seq,
                        page_size,
                        kv_heads,
                        dim,
                        device="cuda",
                        dtype=torch.bfloat16,
                    )
                    * 0.3
                )
                v = torch.randn_like(k)
                out = flash_attn_with_kvcache_v4(
                    q,
                    k,
                    v,
                    page_table=table,
                    cache_seqlens=torch.tensor(
                        lengths, device="cuda", dtype=torch.int32
                    ),
                    cu_seqlens_q=torch.tensor(
                        [0, q_len, 2 * q_len], device="cuda", dtype=torch.int32
                    ),
                    max_seqlen_q=q_len,
                    softmax_scale=1.0,
                    causal=True,
                    window_size=window,
                    num_splits=splits,
                    pack_gqa=pack,
                )
                refs = []
                for batch, length in enumerate(lengths):
                    kb = k[table[batch].long()].reshape(-1, kv_heads, dim)[:length]
                    vb = v[table[batch].long()].reshape(-1, kv_heads, dim)[:length]
                    kb = kb.repeat_interleave(32 // kv_heads, dim=1).float()
                    vb = vb.repeat_interleave(32 // kv_heads, dim=1).float()
                    qb = q[batch * q_len : (batch + 1) * q_len].float()
                    scores = torch.einsum("qhd,khd->hqk", qb, kb)
                    pos = torch.arange(q_len, device="cuda") + length - q_len
                    keys = torch.arange(length, device="cuda")
                    mask = keys[None, :] <= pos[:, None]
                    if window[0] >= 0:
                        mask &= keys[None, :] >= pos[:, None] - window[0]
                    scores.masked_fill_(~mask[None, :, :], -torch.inf)
                    refs.append(torch.einsum("hqk,khd->qhd", scores.softmax(-1), vb))
                torch.testing.assert_close(
                    out.float(), torch.cat(refs), atol=0.01, rtol=0.01
                )

    def test_fa3_matches_fa4_on_gemma4_swa_layer(self):
        """FA3 and FA4 agree on a Gemma-4 sliding-window layer (hd256, window 1023).

        The fa3 backend keeps these layers on FA3 while the hd512 full layers
        run FA4 (fa_utils-style upgrade), so both kernels
        must read the paged KV and the window edge identically, for decode and
        for an MTP verify step, with contexts shorter and longer than the window.
        """
        window = (1023, 0)
        lengths = (9, 700, 1024, 2900)
        for page_size, q_len in itertools.product((1, 64), (1, 5)):
            with self.subTest(page=page_size, q_len=q_len):
                torch.manual_seed(7)
                batch = len(lengths)
                pages_per_seq = (max(lengths) + page_size - 1) // page_size
                table = (
                    torch.randperm(batch * pages_per_seq, device="cuda")
                    .reshape(batch, -1)
                    .int()
                )
                q = (
                    torch.randn(
                        batch * q_len, 32, 256, device="cuda", dtype=torch.bfloat16
                    )
                    * 0.3
                )
                k = (
                    torch.randn(
                        batch * pages_per_seq,
                        page_size,
                        16,
                        256,
                        device="cuda",
                        dtype=torch.bfloat16,
                    )
                    * 0.3
                )
                v = torch.randn_like(k) * 0.3
                # Large +-V on the keys at each query's window edge, so a window
                # off by one key moves the output well past the tolerance.
                for b, length in enumerate(lengths):
                    for key in range(length - q_len - 1024, length - 1023):
                        if key >= 0:
                            page = table[b, key // page_size]
                            v[page, key % page_size] = 20.0 if key % 2 else -20.0
                outs = [
                    flash_attn_with_kvcache(
                        q,
                        k,
                        v,
                        page_table=table,
                        cache_seqlens=torch.tensor(
                            lengths, device="cuda", dtype=torch.int32
                        ),
                        cu_seqlens_q=torch.arange(
                            0, (batch + 1) * q_len, q_len, device="cuda"
                        ).int(),
                        max_seqlen_q=q_len,
                        softmax_scale=256**-0.5,
                        causal=True,
                        window_size=window,
                        num_splits=0,
                        ver=ver,
                    )
                    for ver in (3, 4)
                ]
                torch.testing.assert_close(outs[0], outs[1], atol=1e-2, rtol=1e-2)

    def test_hd256_strided_paged_kv_read_in_place(self):
        """An hd256 paged KV cache that is a strided view is read in place.

        In the unified-memory pool one token slot holds the K and V of several
        layers, so a layer's cache is a view whose token stride is the whole
        slot. The SM90 kernel reads the real strides: the output matches a
        dense copy bit for bit, and the call allocates no copy of the cache.
        """
        torch.manual_seed(0)
        pages, page_size, kv_heads, dim, layers = 512, 64, 8, 256, 4
        cell = kv_heads * dim
        slot = 2 * layers * cell
        band = torch.empty(
            pages * page_size * slot, dtype=torch.uint8, device="cuda"
        ).random_(0, 256)
        band &= 0xBF  # |x| < 2, never an e4m3 NaN encoding
        band = band.view(torch.float8_e4m3fn)
        shape, stride = (
            (pages, page_size, kv_heads, dim),
            (page_size * slot, slot, dim, 1),
        )
        k = band.as_strided(shape, stride, 2 * cell)
        v = band.as_strided(shape, stride, 3 * cell)
        self.assertFalse(k.is_contiguous())

        lengths, q_len, q_heads = (9, 1100, 3000), 8, 16
        batch = len(lengths)
        pages_per_seq = (max(lengths) + page_size - 1) // page_size
        table = (
            torch.randperm(pages, device="cuda")[: batch * pages_per_seq]
            .view(batch, pages_per_seq)
            .int()
        )
        q = torch.randn(
            batch * q_len, q_heads, dim, device="cuda", dtype=torch.bfloat16
        )
        descale = torch.ones(batch, kv_heads, device="cuda", dtype=torch.float32)

        def run(k_cache, v_cache):
            return flash_attn_with_kvcache_v4(
                q=q,
                k_cache=k_cache,
                v_cache=v_cache,
                cache_seqlens=torch.tensor(lengths, device="cuda", dtype=torch.int32),
                page_table=table,
                cu_seqlens_q=torch.arange(
                    0, (batch + 1) * q_len, q_len, device="cuda"
                ).int(),
                max_seqlen_q=q_len,
                softmax_scale=dim**-0.5,
                causal=True,
                window_size=(1023, 0),
                k_descale=descale,
                v_descale=descale,
            )

        dense = run(k.contiguous(), v.contiguous())
        run(k, v)  # compile outside the measured call
        torch.cuda.synchronize()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        out = run(k, v)
        torch.cuda.synchronize()
        extra = torch.cuda.max_memory_allocated() - base
        self.assertTrue(torch.equal(out, dense))
        # a dense copy of K alone takes k.numel() bytes (fp8)
        self.assertLess(extra, k.numel() // 4)

    def test_image_mask(self):
        """Future tokens are visible only within one image, also after a prefix.

        A second text-only request guards batch leakage. A long first image
        crosses the left-window boundary, and uneven query lengths exercise
        padded tiles and packed GQA. Dropping mask_mod must fail this test.
        """
        for dim, kv_heads, window in ((256, 16, 31), (512, 4, -1)):
            for splits, pack in ((1, True), (3, False)):
                with self.subTest(dim=dim, splits=splits, pack=pack):
                    torch.manual_seed(123)
                    lengths, qlens = (1137, 19), (81, 19)
                    page_size = 64
                    table = torch.randperm(36, device="cuda").reshape(2, 18).int()
                    q = (
                        torch.randn(100, 32, dim, device="cuda", dtype=torch.bfloat16)
                        * 0.3
                    )
                    k = (
                        torch.randn(
                            36,
                            page_size,
                            kv_heads,
                            dim,
                            device="cuda",
                            dtype=torch.bfloat16,
                        )
                        * 0.3
                    )
                    v = torch.randn_like(k)
                    cu_q = torch.tensor([0, 81, 100], device="cuda", dtype=torch.int32)
                    ranges = torch.full((100, 2), -1, device="cuda", dtype=torch.int32)
                    prefix = lengths[0] - qlens[0]
                    images = ((prefix + 3, prefix + 47), (prefix + 55, prefix + 73))
                    for begin, end in images:
                        ranges[begin - prefix : end + 1 - prefix] = torch.tensor(
                            [begin, end], device="cuda"
                        )
                    out = flash_attn_with_kvcache(
                        q,
                        k,
                        v,
                        page_table=table,
                        cache_seqlens=torch.tensor(
                            lengths, device="cuda", dtype=torch.int32
                        ),
                        cu_seqlens_q=cu_q,
                        max_seqlen_q=81,
                        softmax_scale=1.0,
                        causal=False,
                        num_splits=splits,
                        pack_gqa=pack,
                        mask_mod=make_image_mask_mod(window),
                        aux_tensors=[ranges, cu_q],
                        ver=4,
                    )
                    refs = []
                    offset = 0
                    for batch, (length, qlen) in enumerate(zip(lengths, qlens)):
                        kb = k[table[batch].long()].reshape(-1, kv_heads, dim)[:length]
                        vb = v[table[batch].long()].reshape(-1, kv_heads, dim)[:length]
                        kb = kb.repeat_interleave(32 // kv_heads, dim=1).float()
                        vb = vb.repeat_interleave(32 // kv_heads, dim=1).float()
                        scores = torch.einsum(
                            "qhd,khd->hqk", q[offset : offset + qlen].float(), kb
                        )
                        pos = torch.arange(qlen, device="cuda") + length - qlen
                        keys = torch.arange(length, device="cuda")
                        mask = keys[None, :] <= pos[:, None]
                        if batch == 0:
                            for begin, end in images:
                                mask[(pos >= begin) & (pos <= end), begin : end + 1] = (
                                    True
                                )
                        if window >= 0:
                            mask &= keys[None, :] >= pos[:, None] - window
                        scores.masked_fill_(~mask[None], -torch.inf)
                        refs.append(
                            torch.einsum("hqk,khd->qhd", scores.softmax(-1), vb)
                        )
                        offset += qlen
                    torch.testing.assert_close(
                        out.float(), torch.cat(refs), atol=0.01, rtol=0.01
                    )

    def test_small_packed_q_tile_m_64_matches_tile_m_128(self):
        """Short packed SM90 queries run tile_m=64 and match explicit tile_m=128.

        Covers decode (Q=1), speculative-decoding verify up to the 64-row boundary
        (GQA=8, Q=5 and Q=8), the Q=9 fallback to tile_m=128, non-TMA and TMA
        paged KV, single-split and Split-KV, and head_dim 64/96/128.
        """
        from sglang.kernels.ops.attention.flash_attn.cute.config import (
            FwdHeuristicInputs,
            select_fwd_config,
        )

        num_sms = torch.cuda.get_device_properties(0).multi_processor_count
        cases = (
            # (head_dim, q_len, page_size, num_splits, causal, expected_tile_m)
            (128, 1, 1, 1, True, 64),
            (128, 1, 1, 3, True, 64),
            (128, 5, 1, 1, True, 64),
            (128, 8, 1, 1, True, 64),
            (128, 8, 128, 3, True, 64),
            (128, 9, 1, 1, True, 128),
            (64, 8, 1, 1, True, 64),
            (96, 8, 1, 1, False, 64),
        )
        for dim, q_len, page_size, splits, causal, expected_tile_m in cases:
            with self.subTest(
                dim=dim,
                q_len=q_len,
                page_size=page_size,
                splits=splits,
                causal=causal,
            ):
                torch.manual_seed(17 + q_len + dim)
                lengths = (max(q_len, 19), 527)
                batch = len(lengths)
                q_heads, kv_heads = 32, 4
                pages_per_seq = (max(lengths) + page_size - 1) // page_size
                table = (
                    torch.randperm(batch * pages_per_seq, device="cuda")
                    .reshape(batch, -1)
                    .int()
                )
                q = (
                    torch.randn(
                        batch * q_len,
                        q_heads,
                        dim,
                        device="cuda",
                        dtype=torch.bfloat16,
                    )
                    * 0.3
                )
                k = (
                    torch.randn(
                        batch * pages_per_seq,
                        page_size,
                        kv_heads,
                        dim,
                        device="cuda",
                        dtype=torch.bfloat16,
                    )
                    * 0.3
                )
                v = torch.randn_like(k) * 0.3
                cu_q = torch.arange(
                    0, (batch + 1) * q_len, q_len, device="cuda", dtype=torch.int32
                )
                seqused_k = torch.tensor(lengths, device="cuda", dtype=torch.int32)

                cfg = select_fwd_config(
                    FwdHeuristicInputs(
                        device_arch=90,
                        num_sms=num_sms,
                        dtype=str(q.dtype),
                        head_dim=dim,
                        head_dim_v=dim,
                        num_heads=q_heads,
                        num_heads_kv=kv_heads,
                        batch_size=batch,
                        total_q=batch * q_len,
                        total_k=k.shape[0] * page_size,
                        max_seqlen_q=q_len,
                        max_seqlen_k=max(lengths),
                        causal=causal,
                        has_cu_seqlens_q=True,
                        has_seqused_k=True,
                        page_size=page_size,
                        requested_num_splits=splits,
                    )
                )
                self.assertEqual(cfg.tile_m, expected_tile_m)

                out_default, *_ = _flash_attn_fwd(
                    q,
                    k,
                    v,
                    cu_seqlens_q=cu_q,
                    seqused_k=seqused_k,
                    max_seqlen_q=q_len,
                    max_seqlen_k=max(lengths),
                    page_table=table,
                    causal=causal,
                    num_splits=splits,
                )
                out_128, *_ = _flash_attn_fwd(
                    q,
                    k,
                    v,
                    cu_seqlens_q=cu_q,
                    seqused_k=seqused_k,
                    max_seqlen_q=q_len,
                    max_seqlen_k=max(lengths),
                    page_table=table,
                    causal=causal,
                    num_splits=splits,
                    tile_mn=(128, 128),
                )
                self.assertTrue(torch.isfinite(out_default).all())
                torch.testing.assert_close(
                    out_default.float(), out_128.float(), atol=1e-2, rtol=1e-2
                )


def test_sm100_masked_block_uses_hardware_exp2():
    """Masked SM100 K-blocks (mask_fn is not None) must use hardware exp2, not ex2_emulation_2.

    For a single-block non-causal call (seqlen_k <= 128), n_block == n_block_max - 1 is always
    masked with mask_seqlen=True, so the default SM100 config (ex2_emu_freq > 0) must agree
    bit-for-bit with ex2_emu_freq=0.
    """
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (10, 0):
        pytest.skip("Requires an SM100 (B200) GPU with ex2 emulation enabled")

    from dataclasses import replace

    from sglang.kernels.ops.attention.flash_attn.cute.config import (
        FwdHeuristicInputs,
        select_fwd_config,
    )
    from sglang.kernels.ops.attention.flash_attn.cute.interface import _flash_attn_fwd

    torch.manual_seed(0)
    num_sms = torch.cuda.get_device_properties(0).multi_processor_count
    for seqlen_k in (77, 128):
        q = torch.randn(1, 512, 24, 128, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(1, seqlen_k, 24, 128, device="cuda", dtype=torch.bfloat16)
        v = torch.randn(1, seqlen_k, 24, 128, device="cuda", dtype=torch.bfloat16)
        inputs = FwdHeuristicInputs(
            device_arch=100,
            num_sms=num_sms,
            dtype="bfloat16",
            head_dim=128,
            head_dim_v=128,
            num_heads=24,
            num_heads_kv=24,
            batch_size=1,
            total_q=512,
            total_k=seqlen_k,
            max_seqlen_q=512,
            max_seqlen_k=seqlen_k,
        )
        cfg_default = select_fwd_config(inputs)
        assert cfg_default.ex2_emu_freq > 0
        cfg_hw = replace(cfg_default, ex2_emu_freq=0, ex2_emu_start_frg=0)
        out_default = _flash_attn_fwd(q, k, v, causal=False, config=cfg_default)[0]
        out_hw = _flash_attn_fwd(q, k, v, causal=False, config=cfg_hw)[0]
        assert torch.equal(out_default, out_hw), (
            f"seqlen_k={seqlen_k}: masked block diverged from hardware exp2 "
            f"(max_diff={(out_default.float() - out_hw.float()).abs().max().item():.6f})"
        )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
